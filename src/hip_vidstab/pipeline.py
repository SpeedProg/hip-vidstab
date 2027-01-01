"""Batched GPU motion measurement between frames.

Each call uploads every distinct frame once, blurs it, compares all fields of
all pairs at all search positions, and downloads only the best shift, its
error and the contrast per field (``hip_process`` in
``kernels/vidstab_sad.hip``). Field selection and medians run on the CPU.

The search follows vid.stab (``motiondetect.c``): integer SAD on box-blurred
frames, a coarse lattice with step 6 that starts at (0,0), then two refine
rounds around the best match. Matches at the search limit are discarded.
See README.md for the deliberate differences.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import threading
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "PIPELINE_VERSION",
    "__version__",
    "backend",
    "calculate_optimal_batch_size",
    "hip_available",
    "list_devices",
    "run",
]

# Bump when the pipeline's numerics or contract change (consumers mirror
# this in their metric-version discipline).
PIPELINE_VERSION = 2

__version__ = "0.1.2"

# --- Constants (vid.stab's names in brackets) ---
STEP_SIZE = 6  # coarse search step (stepsize)
ACCURACY = 12  # share of the fields that is used, in 15ths (accuracy)
MIN_CONTRAST = 0.20  # fields below this contrast are ignored (mincontrast)
MAX_MATCH = 8.0  # mean absolute difference above which a match is rejected
BLUR_RADIUS = 3  # box blur of 7x7

# Upper limit of pairs per GPU call; free memory usually sets a lower one
MAX_BATCH_SIZE = 50000
# HIP counts the threads of one launch in 32 bits
MAX_THREADS = 2**31 - 1
_OUT_OF_MEMORY = -2  # return code of hip_process

_KERNEL_DIR = Path(__file__).parent / "kernels"
_LIB_DIR = _KERNEL_DIR / "lib"

# Kernel libraries. The wheel contains only the one for ROCm.
_ROCM_LIB = _LIB_DIR / "rocm" / "libvidstab_sad_hip.so"
_CUDA_LIB = _LIB_DIR / "cuda" / "libvidstab_sad_hip.so"

# HIP_VIDSTAB_BACKEND=auto|rocm|cuda (default auto: AMD first)
# HIP_VIDSTAB_DEVICE=<index>|pci:<bus-id>|uuid:<id> (default: index 0)
# Indices count the visible devices, as in PyTorch: HIP_VISIBLE_DEVICES and
# CUDA_VISIBLE_DEVICES apply. A device that does not exist is an error.
_BACKEND_ENV = "HIP_VIDSTAB_BACKEND"
_DEVICE_ENV = "HIP_VIDSTAB_DEVICE"

_RT_LIB_NAMES = {
    # Runtime library and its functions. Only the version the kernel library is
    # linked to: another one would be a second, separate runtime.
    "rocm": (
        (
            "libamdhip64.so.7",
            "/opt/rocm/lib/libamdhip64.so.7",
        ),
        "hipMemGetInfo",
        "hipSetDevice",
        "hipGetDeviceCount",
    ),
    "cuda": (
        ("libcudart.so.12",),
        "cudaMemGetInfo",
        "cudaSetDevice",
        "cudaGetDeviceCount",
    ),
}

# Serializes all native calls and the memory sizing: the kernel library keeps
# its device buffers and stream process-wide. RLock, because run() calls
# _load_library() while holding it.
_RUN_LOCK = threading.RLock()


class _NoBackend(OSError):
    """No usable GPU backend (flavor lib missing, runtime absent, or no device)."""


class _BadDeviceSpec(ValueError):
    """Explicit HIP_VIDSTAB_DEVICE selects nothing. Carries the device list."""


# The device property structs change between runtime versions, so every field
# is queried through its own stable function instead.
_NAME_BUF_BYTES = 256


def _load_runtime_lib(backend: str):
    """CDLL handle for the backend runtime (hipMemGetInfo-class calls)."""
    candidates, meminfo, setdev, _count = _RT_LIB_NAMES[backend]
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            getattr(lib, meminfo)
            getattr(lib, setdev)
            return lib, meminfo, setdev
        except (OSError, AttributeError):
            continue
    return None, meminfo, setdev


def _flavor_lib(backend: str) -> Path:
    return _ROCM_LIB if backend == "rocm" else _CUDA_LIB


def _normalize_pci(bus_id: str) -> str:
    """Compare PCI bus ids ignoring domain width (0000: vs 00000000:)."""
    parts = bus_id.strip().lower().split(":")
    if len(parts) >= 3:
        domain = parts[-3].lstrip("0") or "0"
        return ":".join([domain, *parts[-2:]])
    return bus_id.strip().lower()


def _normalize_uuid(uuid: str) -> str:
    """Canonical UUID form: lowercase hex, no GPU- prefix/dashes/braces."""
    s = uuid.strip().lower()
    if s.startswith("gpu-"):
        s = s[4:]
    return "".join(c for c in s if c in "0123456789abcdef")


def _query_names(lib: Any, backend: str, count: int) -> list[str]:
    """Per-device names via hipDeviceGetName (unknown where absent)."""
    if backend != "rocm":
        return ["unknown"] * count
    try:
        # Constant name is intentional: probing for an API that may not
        # exist on older runtimes, with a fallback path below.
        name_fn = getattr(lib, "hipDeviceGetName")  # noqa: B009
    except AttributeError:
        return ["unknown"] * count
    name_fn.restype = ctypes.c_int
    names = []
    for i in range(count):
        try:
            buf = ctypes.create_string_buffer(_NAME_BUF_BYTES)
            if name_fn(buf, _NAME_BUF_BYTES, i) != 0:
                names.append("unknown")
                continue
            names.append(buf.value.decode(errors="replace"))
        except OSError:
            names.append("unknown")
    return names


def _query_vrams(lib: Any, backend: str, meminfo: str, count: int) -> list[float]:
    """Per-device total VRAM via memGetInfo (attribute getters return int
    and cannot carry >2GB). setDevice is per-host-thread: save + restore
    the calling thread's device so enumeration has no side effects."""
    getdev = getattr(lib, "hipGetDevice" if backend == "rocm" else "cudaGetDevice", None)
    setdev = getattr(lib, "hipSetDevice" if backend == "rocm" else "cudaSetDevice", None)
    mem_fn = getattr(lib, meminfo)
    mem_fn.restype = ctypes.c_int
    mem_fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    saved = ctypes.c_int(-1)
    if getdev is not None:
        try:
            getdev.restype = ctypes.c_int
            getdev.argtypes = [ctypes.POINTER(ctypes.c_int)]
            getdev(ctypes.byref(saved))
        except OSError:
            pass
    vrams: list[float] = []
    for i in range(count):
        try:
            if setdev is not None:
                setdev.restype = ctypes.c_int
                setdev.argtypes = [ctypes.c_int]
                if setdev(i) != 0:
                    vrams.append(0.0)
                    continue
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            if mem_fn(ctypes.byref(free), ctypes.byref(total)) != 0:
                vrams.append(0.0)
                continue
            vrams.append(total.value / (1024**3))
        except OSError:
            vrams.append(0.0)
    if saved.value >= 0 and setdev is not None:
        with contextlib.suppress(OSError):
            setdev(saved.value)
    return vrams


def _query_uuids(lib: Any, backend: str, count: int) -> list[str]:
    """Per-device UUIDs as canonical hex (hipDeviceGetUuid, 16 raw bytes).

    Absent symbol (older runtimes) or non-ROCm backend: "" entries.
    """
    if backend != "rocm":
        return [""] * count
    try:
        uuid_fn = getattr(lib, "hipDeviceGetUuid")  # noqa: B009
    except AttributeError:
        return [""] * count
    uuid_fn.restype = ctypes.c_int
    uuids = []
    for i in range(count):
        try:
            buf = ctypes.create_string_buffer(16)
            if uuid_fn(buf, i) != 0:
                uuids.append("")
                continue
            uuids.append(bytes(buf.raw).hex())
        except OSError:
            uuids.append("")
    return uuids


def _query_buses(lib: Any, backend: str, count: int) -> list[str]:
    bus_fn = getattr(lib, "hipDeviceGetPCIBusId" if backend == "rocm" else "cudaDeviceGetPCIBusId")
    bus_fn.restype = ctypes.c_int
    buses = []
    for i in range(count):
        try:
            buf = ctypes.create_string_buffer(32)
            if bus_fn(buf, 32, i) != 0:
                buses.append("")
                continue
            buses.append(buf.value.decode(errors="replace"))
        except OSError:
            buses.append("")
    return buses


def list_devices(backend: str | None = None) -> list[dict]:
    """Enumerate visible GPUs. Never raises (returns [] when unavailable).

    Each entry: backend, index, name, vram_gb, pci_bus, uuid (hex). Name and
    uuid are only known for AMD ("unknown" and "" otherwise).
    """
    backends = [backend] if backend else ["rocm", "cuda"]
    return [device for name in backends for device in _list_devices_runtime(name)]


def _list_devices_runtime(backend: str) -> list[dict]:
    out: list[dict] = []
    lib, meminfo, _setdev = _load_runtime_lib(backend)
    if lib is None:
        return out
    try:
        count_fn = getattr(lib, _RT_LIB_NAMES[backend][3])
        count_fn.restype = ctypes.c_int
        count_fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
        n = ctypes.c_int()
        if count_fn(ctypes.byref(n)) != 0 or n.value <= 0:
            return out
        names = _query_names(lib, backend, n.value)
        vrams = _query_vrams(lib, backend, meminfo, n.value)
        buses = _query_buses(lib, backend, n.value)
        uuids = _query_uuids(lib, backend, n.value)
        for i in range(n.value):
            out.append(
                {
                    "backend": backend,
                    "index": i,
                    "name": names[i],
                    "vram_gb": vrams[i],
                    "pci_bus": buses[i],
                    "uuid": uuids[i],
                }
            )
    except (OSError, AttributeError):
        pass
    return out


def _find_device(devices: list[dict], spec: str | None) -> int | None:
    """Map a device spec to the index within its backend, None if nothing matches."""
    if not spec:
        return devices[0]["index"] if devices else None
    kind, _, value = spec.lower().partition(":")
    for d in devices:
        if kind == "pci" and _normalize_pci(d["pci_bus"]) == _normalize_pci(value):
            return d["index"]
        if kind == "uuid" and d["uuid"] and _normalize_uuid(d["uuid"]) == _normalize_uuid(value):
            return d["index"]
        if spec == str(d["index"]):
            return d["index"]
    return None


def _bad_device(spec: str, devices: list[dict]) -> _BadDeviceSpec:
    lines = "\n".join(
        f"  {d['backend']} [{d['index']}] {d['name']} {d['vram_gb']:.1f}GB pci:{d['pci_bus'] or '?'}"
        f" uuid:{d['uuid'] or '?'}"
        for d in devices
    )
    return _BadDeviceSpec(f"{_DEVICE_ENV}={spec!r} matches no usable device.\nAvailable:\n{lines}")


def _select_backend() -> tuple[str, Path, Any, int]:
    """Pick (backend, kernel library, runtime library, device index).

    Raises _BadDeviceSpec if there are devices but none is the requested one,
    _NoBackend if there are none.
    """
    want = os.environ.get(_BACKEND_ENV, "").strip().lower() or "auto"
    if want not in ("auto", "rocm", "cuda"):
        raise _NoBackend(f"{_BACKEND_ENV}={want!r} invalid (auto|rocm|cuda)")
    spec = os.environ.get(_DEVICE_ENV, "").strip() or None
    errors: list[str] = []
    seen: list[dict] = []
    for be in ("rocm", "cuda") if want == "auto" else (want,):
        lib_path = _flavor_lib(be)
        if not lib_path.is_file():
            errors.append(f"{be}: {lib_path.name} not shipped")
            continue
        rt, _meminfo, _setdev = _load_runtime_lib(be)
        if rt is None:
            errors.append(f"{be}: no runtime library")
            continue
        devices = list_devices(be)
        index = _find_device(devices, spec)
        if index is not None:
            return be, lib_path, rt, index
        seen += devices
        errors.append(f"{be}: no device")
    if spec and seen:
        raise _bad_device(spec, seen)
    raise _NoBackend("no usable GPU backend (" + "; ".join(errors) + ")")


_LIB_CACHE: dict[str, Any] = {}


def _load_library() -> tuple[Any, str, int]:
    """Load the kernel library (once per backend) and pick the device.

    Returns (library, backend, device index). Raises OSError when unusable.
    """
    with _RUN_LOCK:  # one thread loads, the others wait
        backend, lib_path, _rt, dev_idx = _select_backend()
        lib = _LIB_CACHE.get(backend)
        if lib is None:
            lib = _declare(ctypes.CDLL(str(lib_path)))
            _LIB_CACHE[backend] = lib
        return lib, backend, dev_idx


def _declare(lib: Any) -> Any:
    """Declare the functions of a kernel library."""
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.hip_process.restype = integer
    lib.hip_process.argtypes = [pointer, integer] + [pointer] * 10 + [integer] * 7 + [ctypes.c_double]
    lib.hip_cached_bytes.restype = ctypes.c_size_t
    lib.hip_cached_bytes.argtypes = []
    lib.hip_release.restype = None
    lib.hip_release.argtypes = []
    return lib


@contextlib.contextmanager
def _on_device(backend: str, dev_idx: int) -> Iterator[None]:
    """Select the device for this thread, then the previous one again: other
    libraries such as PyTorch use the same setting."""
    rt, _meminfo, setdev = _load_runtime_lib(backend)
    previous = ctypes.c_int()
    if rt is None or getattr(rt, setdev.replace("Set", "Get"))(ctypes.byref(previous)) != 0:
        raise _NoBackend(f"{backend} runtime vanished")
    if getattr(rt, setdev)(dev_idx) != 0:
        raise OSError(f"failed to select {backend} device {dev_idx}")
    try:
        yield
    finally:
        getattr(rt, setdev)(previous.value)


def backend() -> str | None:
    """Selected GPU backend name ('rocm'|'cuda') or None when unusable."""
    try:
        be, _lib, _rt, _dev = _select_backend()
        return be
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def hip_available() -> bool:
    """Cached probe: True when a usable GPU backend exists.

    False means: use something else. The reason is logged once. The answer is
    kept for the life of the process.
    """
    try:
        _load_library()
        return True
    except (OSError, ValueError) as exc:
        logger.warning("hip-vidstab is not usable: %s", exc)
        return False


def _bytes_per_pair(shape: tuple[int, int]) -> int:
    """Device memory for one pair with two frames of its own."""
    h, w = shape
    geo = compute_geometry(w, h)
    per_field = _coarse_positions(geo) * 4 + 8 + 3 * 4  # error matrix, contrast, shift and error
    return 2 * 2 * w * h + geo["field_num"] * per_field


def calculate_optimal_batch_size(
    frames_shape: tuple[int, int],
    max_pairs: int | None = None,
    vram_safety_factor: float = 0.85,
    reusable_bytes: int = 0,
) -> int:
    """Pairs per GPU call for frames of (height, width), at least 1.

    Uses ``vram_safety_factor`` of the free device memory plus
    ``reusable_bytes`` (what the kernel library holds already).
    """
    h, w = frames_shape
    geo = compute_geometry(w, h)
    limit = min(
        max_pairs or MAX_BATCH_SIZE,
        MAX_BATCH_SIZE,
        MAX_THREADS // (2 * w * h),
        MAX_THREADS // (geo["field_num"] * _coarse_positions(geo)),
    )
    try:
        be, _lib, rt, _dev = _select_backend()
        meminfo = getattr(rt, _RT_LIB_NAMES[be][1])
        meminfo.restype = ctypes.c_int
        meminfo.argtypes = [ctypes.POINTER(ctypes.c_size_t)] * 2
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        if meminfo(ctypes.byref(free), ctypes.byref(total)) == 0:
            usable = vram_safety_factor * (free.value + reusable_bytes)
            limit = min(limit, int(usable / _bytes_per_pair(frames_shape)))
    except (OSError, ValueError):
        logger.warning("free GPU memory is unknown")
    return max(1, limit)


# --- Geometry (vid.stab initFields replica) ---------------------------------


def _align16(n: int) -> int:
    """Force multiples of 16 like vsMotionDetectInit (SIMD block stepping)."""
    return (n // 16 + 1) * 16


def compute_geometry(w: int, h: int) -> dict:
    """Replicate vid.stab ``initFields`` for the coarse pass."""
    min_dim = min(w, h)
    max_shift = max(16, min_dim // 7)
    field_size = _align16(max(16, min_dim // 10))
    rows = max(3, (h - max_shift * 2) // field_size - 1)
    cols = max(3, (w - max_shift * 2) // field_size - 1)
    border = field_size // 2 + max_shift + STEP_SIZE
    step_x = (w - 2 * border) // max(cols - 1, 1)
    step_y = (h - 2 * border) // max(rows - 1, 1)
    fields = [(border + i * step_x, border + j * step_y, field_size) for j in range(rows) for i in range(cols)]
    return {
        "max_shift": max_shift,
        "field_size": field_size,
        "rows": rows,
        "cols": cols,
        "fields": fields,
        "field_num": rows * cols,
        "max_fields": ACCURACY * (rows * cols) // 15,
    }


def _coarse_positions(geo: dict) -> int:
    """Search positions of the coarse round: the lattice and the center."""
    return (2 * geo["max_shift"] // STEP_SIZE + 1) ** 2 + 1


def _check_frames(pairs: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Reject input that the kernels would misread."""
    shape = getattr(pairs[0][0], "shape", None)
    for pair in pairs:
        for frame in pair:
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 2:
                raise ValueError("frames must be 2D uint8 arrays (grayscale)")
            if frame.shape != shape:
                raise ValueError(f"all frames must have the same size, got {shape} and {frame.shape}")
    h, w = shape
    geo = compute_geometry(w, h)
    margin = geo["field_size"] // 2 + geo["max_shift"]
    if any(x < margin or y < margin or x + margin > w or y + margin > h for x, y, _size in geo["fields"]):
        raise ValueError(f"frames of {w}x{h} are too small to measure motion, use at least 70x70")


def select_fields(contrast: np.ndarray, rows: int, max_fields: int) -> np.ndarray:
    """Choose the fields of each pair (vid.stab ``selectfields`` replica).

    Takes contrasts of shape (pairs, fields) and returns a mask of that shape.
    Splits the fields into rows+1 contiguous segments, takes the best
    max_fields//(rows+1) of each, then the best of the rest. Fields below
    MIN_CONTRAST are never used, ties go to the earlier field.
    """
    score = np.where(contrast >= MIN_CONTRAST, contrast, 0.0)
    used = np.zeros(score.shape, dtype=bool)
    segments = rows + 1
    length = score.shape[1] // segments + 1
    for start in range(0, score.shape[1], length):
        best = np.argsort(-score[:, start : start + length], axis=1, kind="stable")
        np.put_along_axis(used, start + best[:, : max_fields // segments], True, axis=1)
    used &= score > 0
    rest = np.where(used, 0.0, score)
    order = np.argsort(-rest, axis=1, kind="stable")
    missing = max_fields - used.sum(axis=1, keepdims=True)
    fill = np.zeros(score.shape, dtype=bool)
    np.put_along_axis(fill, order, np.arange(score.shape[1]) < missing, axis=1)
    return used | (fill & (rest > 0))


# --- Pipeline ------------------------------------------------------------------


class _OutOfMemory(RuntimeError):
    """The batch does not fit into device memory."""


def _distinct_frames(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the distinct frames and, for both sides of each pair, their index.

    Consecutive pairs share frames: each one is uploaded and blurred only once.
    Compares memory, not objects: video[i] is a new object every time.
    """
    slots: dict[tuple, int] = {}
    frames: list[np.ndarray] = []
    index = np.empty((2, len(pairs)), dtype=np.int32)
    for p, pair in enumerate(pairs):
        for side, frame in enumerate(pair):
            slot = slots.setdefault((frame.ctypes.data, frame.strides), len(frames))
            if slot == len(frames):
                frames.append(np.ascontiguousarray(frame))
            index[side, p] = slot
    return frames, index


def _process_chunk(pairs: list[tuple[np.ndarray, np.ndarray]], lib: Any) -> dict:
    """Measure one batch of pairs."""
    h, w = pairs[0][0].shape
    geo = compute_geometry(w, h)
    F = geo["field_num"]
    P = len(pairs)
    fields = np.asarray(geo["fields"], dtype=np.int32)

    # These names must outlive the call: ctypes only sees their addresses.
    frames, index = _distinct_frames(pairs)
    pointers = np.array([frame.ctypes.data for frame in frames], dtype=np.uintp)
    fx, fy, fs = (np.ascontiguousarray(fields[:, i]) for i in range(3))
    tx = np.zeros((P, F), dtype=np.int32)
    ty = np.zeros((P, F), dtype=np.int32)
    best = np.zeros((P, F), dtype=np.uint32)
    contrast = np.zeros((P, F), dtype=np.float64)
    stats = np.zeros(2, dtype=np.float64)
    rc = lib.hip_process(
        pointers.ctypes.data,
        len(frames),
        index[0].ctypes.data,
        index[1].ctypes.data,
        fx.ctypes.data,
        fy.ctypes.data,
        fs.ctypes.data,
        tx.ctypes.data,
        ty.ctypes.data,
        best.ctypes.data,
        contrast.ctypes.data,
        stats.ctypes.data,
        w,
        h,
        geo["max_shift"],
        STEP_SIZE,
        BLUR_RADIUS,
        P,
        F,
        MIN_CONTRAST,
    )
    if rc == _OUT_OF_MEMORY:
        raise _OutOfMemory("not enough GPU memory")
    if rc != 0:
        raise RuntimeError(f"hip_process failed (rc={rc})")

    # Like vid.stab, drop matches at the search limit: the real motion may be larger.
    limit = geo["max_shift"]
    good = (best < MAX_MATCH * fs.astype(np.int64) ** 2) & (np.abs(tx) < limit) & (np.abs(ty) < limit)
    used = select_fields(contrast, geo["rows"], geo["max_fields"]) & good
    counts = used.sum(axis=1)
    found = np.flatnonzero(counts)
    vectors: list[tuple[float, float, float, int] | None] = [None] * P
    if len(found):
        dx, dy = (np.nanmedian(np.where(used, t, np.nan)[found], axis=1).tolist() for t in (tx, ty))
        for p, x, y in zip(found.tolist(), dx, dy, strict=True):
            vectors[p] = (x, y, 0.0, int(counts[p]))
    return {"vectors": vectors, "stats": stats.tolist()}


def run(pairs: list[tuple[np.ndarray, np.ndarray]], verbose: bool = False) -> dict:
    """Measure the motion between the two frames of each pair.

    Args:
        pairs: (current, previous) grayscale uint8 frames, all of one size.
            A frame that several pairs share is uploaded only once, if it is
            the same memory (no copy).
        verbose: log the timing of each batch

    Returns:
        dict with ``vectors``, one (dx, dy, 0.0, number of fields) or None per
        pair, and ``stats`` (GPU milliseconds: upload + compute, download).

    Raises ValueError for unusable frames or a device that does not exist,
    OSError without a usable GPU, RuntimeError if the GPU fails.
    """
    if not pairs:
        return {"vectors": [], "stats": [0.0, 0.0]}
    _check_frames(pairs)

    with _RUN_LOCK:
        lib, backend, dev_idx = _load_library()
        with _on_device(backend, dev_idx):
            return _run_batches(pairs, lib, verbose)


def _run_batches(pairs: list[tuple[np.ndarray, np.ndarray]], lib: Any, verbose: bool) -> dict:
    batch = calculate_optimal_batch_size(pairs[0][0].shape, max_pairs=len(pairs), reusable_bytes=lib.hip_cached_bytes())
    vectors: list = []
    stats = [0.0, 0.0]
    emptied = False
    while len(vectors) < len(pairs):
        chunk = pairs[len(vectors) : len(vectors) + batch]
        try:
            result = _process_chunk(chunk, lib)
        except _OutOfMemory:
            # Buffers of earlier calls may be in the way: free them first. After
            # that, other programs are using the GPU: try less.
            lib.hip_release()
            if emptied:
                if len(chunk) == 1:
                    raise
                batch = (len(chunk) + 1) // 2
            emptied = True
            continue
        if verbose:
            logger.info("%d pairs: compute %.0f ms, download %.0f ms", len(chunk), *result["stats"])
        vectors += result["vectors"]
        stats = [a + b for a, b in zip(stats, result["stats"], strict=True)]
    return {"vectors": vectors, "stats": stats}
