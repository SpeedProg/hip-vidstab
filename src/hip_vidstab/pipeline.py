"""Batched HIP SAD pipeline for camera-jitter measurement (production).

How it works:

- device blur -> SAD on ALL fields -> fused Michelson contrast ->
  per-row winners, one host call per chunk (``hip_process`` in
  ``kernels/vidstab_sad.hip``);
- cross-pair batching: all (pair x field x candidate) SADs of a chunk run in
  ~5 launches; the full SAD matrix never leaves the device (winners D2H are
  15KB for 2000 pairs);
- persistent grow-on-demand device buffers, pinned/async host transfers,
  kernel library loaded once per process (cached ``_load_library``);
- VRAM-derived chunk size: 85% of free VRAM, 1024-pair floor, 50k ceiling
  (auto-only — no user-facing knobs).

Search semantics mirror the vid.stab reference (``motiondetect.c``): integer
SAD, step-6 coarse lattice with the (0,0) seed prepended explicitly, strict-<
winner scan, step-halving refine around the winner. Aggregation is left to
the engine so scores stay comparable with the ffmpeg ``vidstab`` engine.

Known deviations vs vid.stab (measured, user-approved tolerance ±0.5px /
±2 stability): no early-exit (SPMD), refine-around-winner instead of a
separate small-field set, no mean-match gating, no transform fitting.

Loader-order constraint: ``libvidstab_sad_hip.so`` binds against the first
``libhsa-runtime64.so.1`` in the process. Torch bundles an HSA without the
``hsa_amd_vmem_export_fabric_handle@ROCR_1`` symbol the SDK HIP runtime
needs, so a torch-first process cannot load the .so — in the grading path the
face backend (onnxruntime-rocm) loads the correct SDK runtime before the
engine constructs, so this only bites torch-first processes without ORT in
between. ``hip_available`` reports the failure; callers fall back to
vidstab/cv2.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import threading
import time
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
PIPELINE_VERSION = 1

__version__ = "0.1.1"

# --- Constants (mirror the engine contract / vid.stab reference) ---
STEP_SIZE = 6  # coarse search step (vid.stab stepsize)
ACCURACY = 12  # field-selection budget param (VidStabJitterEngine.ACCURACY)
MIN_CONTRAST = 0.20  # field selection threshold (VidStabJitterEngine.MIN_CONTRAST)
MAX_MATCH = 8.0  # mean-abs-diff acceptance bound (VidStabJitterEngine.MAX_MATCH)
BLUR_RADIUS = 3  # box-blur radius; ksize 7 == vid.stab stepSize 6 odd-ified

# VRAM-based batch sizing (empirically measured at 480x276)
VRAM_PER_PAIR_MB = 0.55
MIN_BATCH_SIZE = 1024
MAX_BATCH_SIZE = 50000

_KERNEL_DIR = Path(__file__).parent / "kernels"
_LIB_DIR = _KERNEL_DIR / "lib"

# Prebuilt flavor libraries (universal wheel ships both; the probe below
# picks AMD first, then NVIDIA — never both, never ffmpeg: absence of a
# usable GPU backend is reported so the caller can fall back).
_ROCM_LIB = _LIB_DIR / "rocm" / "libvidstab_sad_hip.so"
_CUDA_LIB = _LIB_DIR / "cuda" / "libvidstab_sad_hip.so"

# Backend selection: HIP_VIDSTAB_BACKEND=auto|rocm|cuda (default auto).
# Device selection: HIP_VIDSTAB_DEVICE=<index>|pci:<bus-id>|uuid:<id>
# (default: index 0 of the selected backend). Indices are post-mask
# ordinals, exactly like
# PyTorch/ORT (HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES are honored
# automatically — enumeration only ever sees visible devices). pci: bus ids
# are stable across reboots/driver updates where indices can shuffle;
# both 4-hex and 8-hex domain forms match. UUID users: mask to one device
# via CUDA_VISIBLE_DEVICES=<uuid> and use index 0 (documented recipe).
# Env always wins (containers/ops override); a UI picker stores these same
# keys. Explicit bad specs fail loudly with the device list; auto mode
# falls through silently to the next flavor, then to caller fallback.
_BACKEND_ENV = "HIP_VIDSTAB_BACKEND"
_DEVICE_ENV = "HIP_VIDSTAB_DEVICE"

# Windows-compatible: same ctypes code, OS-aware lib filenames only.
# No POSIX paths, no CLI tools, no fork/dlopen specifics in this layer.
_RT_LIB_NAMES = {
    # (runtime lib candidates, meminfo fn, set-device fn)
    "rocm": (
        (
            "libamdhip64.so",
            "libamdhip64.so.7",
            "/opt/rocm/lib/libamdhip64.so",
        ),
        "hipMemGetInfo",
        "hipSetDevice",
        "hipGetDeviceCount",
    ),
    "cuda": (
        ("libcudart.so.12", "libcudart.so"),
        "cudaMemGetInfo",
        "cudaSetDevice",
        "cudaGetDeviceCount",
    ),
}

# Serializes all native calls AND VRAM sizing in this process. The kernel
# library keeps process-global device buffers on one shared stream
# (HipState in vidstab_sad.hip — single-threaded by design), so concurrent
# hip_process calls silently corrupt each other; concurrent VRAM queries
# would also overcommit the same free pool. RLock: run() calls into
# _load_library() while holding it. Held across whole run() calls (sizing +
# all chunks): the CPU-side selection inside is ms-scale at grading sizes,
# so finer-grained locking would save nothing. Everything else in the
# grading pipeline (decode, face, flow, OCR, assembly) still overlaps
# across threads; only the physically-unshareable GPU section serializes.
_RUN_LOCK = threading.RLock()


class _NoBackend(OSError):
    """No usable GPU backend (flavor lib missing, runtime absent, or no device)."""


class _BadDeviceSpec(ValueError):
    """Explicit HIP_VIDSTAB_DEVICE selects nothing. Carries the device list."""


# Device enumeration without version-fragile struct declarations.
# hipDeviceProp_t / cudaDeviceProp_t change size and field offsets across
# runtime versions (totalGlobalMem moved 256 -> 288 when uuid/luid were
# inserted; measured 1472 bytes total on HIP 7.14), so declaring them in
# ctypes is a heap-overflow / silent-misread hazard for a prebuilt wheel
# running against arbitrary user runtimes. Query every field through its
# own stable API instead:
#   name: hipDeviceGetName (ROCm; falls back to "unknown" where absent),
#         NVML nvmlDeviceGetName (CUDA; driver-bundled, struct-free)
#   vram: per-device memGetInfo total — attribute getters return int and
#         cannot carry >2GB. setDevice is per-host-thread, so the scan
#         saves + restores the calling thread's device.
#   bus:  hipDeviceGetPCIBusId / cudaDeviceGetPCIBusId (or NVML pci info)
# All of these exist on Linux and Windows HIP/CUDA runtimes. Deeper fields
# (arch names) differ per version, so arch matching stays out of scope v1.
_NAME_BUF_BYTES = 256


def _nvml_lib():
    """NVML handle for NVIDIA enumeration (driver-bundled, Linux + Windows)."""
    for candidate in ("libnvidia-ml.so.1", "nvml.dll"):
        try:
            lib = ctypes.CDLL(candidate)
            lib.nvmlInit.restype = ctypes.c_int
            lib.nvmlInit.argtypes = []
            if lib.nvmlInit() == 0:
                return lib
        except OSError:
            continue
    return None


def _load_runtime_lib(backend: str):
    """CDLL handle for the backend runtime (hipMemGetInfo-class calls)."""
    candidates, meminfo, setdev, _count = _RT_LIB_NAMES[backend]
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            getattr(lib, meminfo)
            getattr(lib, setdev)
            return lib, meminfo, setdev
        except OSError:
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


def _query_nvml_devices() -> list[dict] | None:
    """Full CUDA enumeration via NVML (driver-bundled, Linux + Windows).

    Handle-based: no device switching, no structs with versioned layouts
    (name/uuid/busId are string outputs; memory is a fixed 3xuint64).
    Returns None when NVML is absent (caller falls back to cudart).
    """
    lib = _nvml_lib()
    if lib is None:
        return None
    try:
        lib.nvmlDeviceGetCount.restype = ctypes.c_int
        lib.nvmlDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        n = ctypes.c_uint()
        if lib.nvmlDeviceGetCount(ctypes.byref(n)) != 0:
            return []
        lib.nvmlDeviceGetHandleByIndex.restype = ctypes.c_int
        lib.nvmlDeviceGetHandleByIndex.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        out = []
        for i in range(n.value):
            try:
                h = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex(i, ctypes.byref(h)) != 0:
                    continue
                lib.nvmlDeviceGetName.restype = ctypes.c_int
                nbuf = ctypes.create_string_buffer(128)
                name = ""
                if lib.nvmlDeviceGetName(h, nbuf, 128) == 0:
                    name = nbuf.value.decode(errors="replace")
                lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
                mem = (ctypes.c_ulonglong * 3)()
                vram = 0.0
                if lib.nvmlDeviceGetMemoryInfo(h, mem) == 0:
                    vram = mem[0] / (1024**3)
                lib.nvmlDeviceGetPciInfo.restype = ctypes.c_int
                pcibuf = ctypes.create_string_buffer(256)
                bus_id = ""
                if lib.nvmlDeviceGetPciInfo(h, pcibuf) == 0:
                    bus_id = bytes(pcibuf.raw[:16]).split(b"\0", 1)[0].decode(errors="replace")
                lib.nvmlDeviceGetUUID.restype = ctypes.c_int
                ubuf = ctypes.create_string_buffer(96)
                uuid = ""
                if lib.nvmlDeviceGetUUID(h, ubuf, 96) == 0:
                    uuid = _normalize_uuid(ubuf.value.decode(errors="replace"))
                out.append(
                    {"backend": "cuda", "index": i, "name": name, "vram_gb": vram, "pci_bus": bus_id, "uuid": uuid}
                )
            except OSError:
                continue
        return out
    except OSError:
        return None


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
    """Enumerate usable GPUs. Never raises (returns [] when unavailable).

    Each entry: backend, index (post-mask ordinal), name, vram_gb, pci_bus,
    uuid (canonical hex, "" when the runtime cannot provide one).
    Also used for the device list in error messages.
    """
    out: list[dict] = []
    if backend is None or backend == "cuda":
        nvml_devs: list[dict] | None = None
        try:
            nvml_devs = _query_nvml_devices()
        except OSError:
            nvml_devs = None
        if nvml_devs:
            out.extend(nvml_devs)
        else:
            # No NVML (or no NVIDIA devices): cudart path gives unknown
            # names and no uuids, but real VRAM/bus ids.
            out.extend(_list_devices_runtime("cuda"))
    if backend is None or backend == "rocm":
        out.extend(_list_devices_runtime("rocm"))
    return out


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
    except OSError:
        pass
    return out


def _resolve_device(devices: list[dict], spec: str | None, backend: str) -> int:
    """Map a device spec to a backend-local index. Raises _BadDeviceSpec."""
    if not spec:
        if not devices:
            raise _BadDeviceSpec(f"no {backend} devices visible")
        return devices[0]["index"]
    if spec.lower().startswith("pci:"):
        want = _normalize_pci(spec[4:])
        for d in devices:
            if _normalize_pci(d["pci_bus"]) == want:
                return d["index"]
    elif spec.lower().startswith("uuid:"):
        want = _normalize_uuid(spec[5:])
        for d in devices:
            if d.get("uuid") and _normalize_uuid(d["uuid"]) == want:
                return d["index"]
    else:
        try:
            want_idx = int(spec)
        except ValueError:
            want_idx = None
        if want_idx is not None:
            for d in devices:
                if d["index"] == want_idx:
                    return want_idx
    lines = "\n".join(
        f"  [{d['index']}] {d['name']} {d['vram_gb']:.1f}GB bus {d['pci_bus'] or '?'}"
        f" uuid {d.get('uuid') or '?'} ({d['backend']})"
        for d in devices
    )
    raise _BadDeviceSpec(f"HIP_VIDSTAB_DEVICE={spec!r} matches no {backend} device.\nAvailable:\n{lines or '  (none)'}")


def _select_backend() -> tuple[str, Path, Any, int]:
    """Pick (backend, flavor lib, runtime lib, device index).

    Order: HIP_VIDSTAB_BACKEND (auto|rocm|cuda, default auto, AMD first);
    flavor .so must exist; runtime must load; at least the selected device
    must enumerate. Raises _NoBackend / _BadDeviceSpec (both OSErrors/
    ValueErrors the callers funnel to fallback or loud errors).
    """
    import os

    want = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    if want not in ("auto", "rocm", "cuda"):
        raise OSError(f"{_BACKEND_ENV}={want!r} invalid (auto|rocm|cuda)")
    flavors = [want] if want in ("rocm", "cuda") else ("rocm", "cuda")
    asked_device = os.environ.get(_DEVICE_ENV, "").strip() or None
    errors: list[str] = []
    for be in flavors:
        lib_path = _flavor_lib(be)
        if not lib_path.is_file():
            errors.append(f"{be}: {lib_path.name} not shipped")
            continue
        rt, _meminfo, _setdev = _load_runtime_lib(be)
        if rt is None:
            errors.append(f"{be}: no runtime library")
            continue
        try:
            devices = [d for d in list_devices(be)]
        except OSError as exc:
            errors.append(f"{be}: {exc}")
            continue
        try:
            dev_idx = _resolve_device(devices, asked_device, be)
        except _BadDeviceSpec:
            if want in ("rocm", "cuda"):
                raise  # explicit backend + bad spec: loud, no fall-through
            errors.append(f"{be}: device spec unmatched")
            continue
        return be, lib_path, rt, dev_idx
    raise _NoBackend("no usable GPU backend (" + "; ".join(errors) + ")")


_FN_CACHE: dict[str, Any] = {}


def _load_library():
    """Load the selected flavor library (cached per backend) + select device.

    Returns (fn, backend, device_index). Raises OSError when unusable —
    the engine funnels that to ffmpeg fallback; explicit bad device specs
    raise _BadDeviceSpec (loud valid=False downstream).
    """
    with _RUN_LOCK:  # one thread loads, the others wait
        backend, lib_path, _rt, dev_idx = _select_backend()
        fn = _FN_CACHE.get(backend)
        if fn is None:
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.hip_process
            fn.restype = ctypes.c_int
            fn.argtypes = (
                [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
                + [ctypes.c_void_p] * 3
                + [ctypes.c_void_p] * 4
                + [ctypes.c_void_p]
                + [ctypes.c_int] * 8  # W,H,ms,step,blur,P,F,host_registered
            )
            _FN_CACHE[backend] = fn
        return fn, backend, dev_idx


def _set_device(backend: str, dev_idx: int) -> None:
    """Select the device on the calling thread (HIP/CUDA device state is
    per-host-thread; called under _RUN_LOCK so concurrent callers agree)."""
    rt, _meminfo, setdev = _load_runtime_lib(backend)
    if rt is None:
        raise _NoBackend(f"{backend} runtime vanished")
    if getattr(rt, setdev)(dev_idx) != 0:
        raise OSError(f"failed to select {backend} device {dev_idx}")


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

    A False here is the graceful-fallback signal for the engine (no wheel
    backend usable, no GPU, or an unloadable stack). Failures log once.
    NOTE: lru_cache freezes the first answer per process by design.
    """
    try:
        _load_library()
        return True
    except (OSError, ValueError) as exc:
        logger.warning("hip jitter pipeline unavailable (%s); callers fall back", exc)
        return False


def calculate_optimal_batch_size(frames_shape, max_pairs=None, vram_safety_factor=0.85, verbose: bool = False):
    """Calculate the VRAM-derived batch size (pairs per chunk).

    85% of free VRAM by default, 1024-pair floor, 50k ceiling. Scales with
    frame size from the measured ~0.55 MB/pair at 480x276. Auto-only: no
    user-facing knobs.

    Args:
        frames_shape: (H, W) of frames at working resolution
        max_pairs: Optional cap on the returned batch size
        vram_safety_factor: Fraction of free VRAM to use (default 85%)
        verbose: Log the VRAM breakdown (off by default: grading calls this
            per measurement and would spam the task log)

    Returns:
        Optimal batch size (number of pairs)
    """
    try:
        _be, _lib, rt, _dev = _select_backend()
        _, meminfo, _, _ = _RT_LIB_NAMES[_be]
        meminfo_fn = getattr(rt, meminfo)
    except (OSError, ValueError):
        logger.warning("no GPU runtime; using fallback batch size")
        return min(max_pairs or MAX_BATCH_SIZE, MAX_BATCH_SIZE)

    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    meminfo_fn.restype = ctypes.c_int
    meminfo_fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    rc = meminfo_fn(ctypes.byref(free), ctypes.byref(total))
    if rc != 0:
        logger.warning("memGetInfo failed (rc=%s); using fallback batch size", rc)
        return min(max_pairs or MAX_BATCH_SIZE, MAX_BATCH_SIZE)

    free_gb = free.value / (1024**3)

    # VRAM per pair = frame_size * 2 (curr+prev) + SAD matrix + buffers
    vram_per_pair_mb = VRAM_PER_PAIR_MB * (frames_shape[0] * frames_shape[1]) / (480 * 276)
    vram_per_pair_bytes = vram_per_pair_mb * 1024 * 1024

    max_pairs_by_vram = int((vram_safety_factor * free.value) / vram_per_pair_bytes)

    optimal = max(MIN_BATCH_SIZE, min(max_pairs_by_vram, max_pairs or MAX_BATCH_SIZE, MAX_BATCH_SIZE))

    if verbose:
        logger.info(
            "VRAM: free=%.2fGB, usable=%.2fGB, per_pair=%.2fMB, optimal_batch=%d pairs",
            free_gb,
            free_gb * vram_safety_factor,
            vram_per_pair_mb,
            optimal,
        )

    return optimal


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


def select_from_scores(
    scores: list[float] | np.ndarray,
    rows: int,
    max_fields: int,
    thresh: float = MIN_CONTRAST,
) -> list[int]:
    """Segmented contrast selection (vid.stab ``selectfields`` replica).

    Splits fields into rows+1 contiguous segments, takes the best
    max_fields//numsegms per segment above threshold, then fills the
    remainder globally. Deterministic (no RNG); ties keep the earlier field.
    """
    scored = [(c if c >= thresh else 0.0, idx) for idx, c in enumerate(scores)]
    numsegms = rows + 1
    segmlen = len(scored) // numsegms + 1
    picked: list[int] = []
    picked_set: set[int] = set()
    per_seg = max_fields // numsegms
    for s in range(numsegms):
        seg_sorted = sorted(scored[s * segmlen : (s + 1) * segmlen], key=lambda t: t[0], reverse=True)
        for c, idx in seg_sorted[:per_seg]:
            if c > 0 and idx not in picked_set:
                picked.append(idx)
                picked_set.add(idx)
    if len(picked) < max_fields:
        for c, idx in sorted(scored, key=lambda t: t[0], reverse=True):
            if len(picked) >= max_fields:
                break
            if c > 0 and idx not in picked_set:
                picked.append(idx)
                picked_set.add(idx)
    return sorted(picked)  # first-seen / index order: deterministic


# --- Pipeline ------------------------------------------------------------------


def _process_chunk(pairs: list[tuple[np.ndarray, np.ndarray]], verbose: bool = False, fn=None) -> dict:
    """Process a single chunk of pairs through the HIP pipeline."""
    h, w = pairs[0][0].shape[:2]
    geo = compute_geometry(w, h)
    F = geo["field_num"]
    P = len(pairs)
    ftable = np.asarray(geo["fields"], dtype=np.int32)

    # Named bindings MUST outlive the call (ctypes footgun: inline temporaries
    # die after .ctypes.data is extracted and same-size temps reuse one address,
    # so all pointers would alias the last temp).
    curr_all = np.ascontiguousarray(np.stack([c for c, _ in pairs]))
    prev_all = np.ascontiguousarray(np.stack([p for _, p in pairs]))
    fx_c = np.ascontiguousarray(ftable[:, 0])
    fy_c = np.ascontiguousarray(ftable[:, 1])
    fs_c = np.ascontiguousarray(ftable[:, 2])
    tx = np.zeros(P * F, dtype=np.int32)
    ty = np.zeros(P * F, dtype=np.int32)
    best = np.zeros(P * F, dtype=np.uint32)
    contrast = np.zeros(P * F, dtype=np.float64)
    stats = np.zeros(3, dtype=np.float64)

    if fn is None:
        fn, backend, dev_idx = _load_library()
        _set_device(backend, dev_idx)
    t0 = time.perf_counter()
    rc = fn(
        curr_all.ctypes.data,
        prev_all.ctypes.data,
        ctypes.c_size_t(curr_all.nbytes),
        fx_c.ctypes.data,
        fy_c.ctypes.data,
        fs_c.ctypes.data,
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
        1,
    )
    wall = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"hip_process rc={rc}")

    # Host: segmented selection on device contrasts + vectorized medians.
    t1 = time.perf_counter()
    txm = tx.reshape(P, F)
    tym = ty.reshape(P, F)
    bestm = best.astype(np.int64).reshape(P, F)
    cm = contrast.reshape(P, F)
    fsize = ftable[:, 2].astype(np.int64)
    maxf = geo["max_fields"]
    pad_x = np.full((P, maxf), np.nan)
    pad_y = np.full((P, maxf), np.nan)
    counts = np.zeros(P, dtype=np.int64)
    for p in range(P):
        picked = select_from_scores(cm[p].tolist(), geo["rows"], maxf, MIN_CONTRAST)
        cand = [
            (int(txm[p, i]), int(tym[p, i]))
            for i in picked
            if 0 <= float(bestm[p, i]) / float(fsize[i] * fsize[i]) < MAX_MATCH
        ]
        counts[p] = len(cand)
        if cand:
            pad_x[p, : len(cand)] = [v[0] for v in cand]
            pad_y[p, : len(cand)] = [v[1] for v in cand]
    with np.errstate(invalid="ignore"):
        med_x = np.nanmedian(pad_x, axis=1)
        med_y = np.nanmedian(pad_y, axis=1)
    vectors: list = [None] * P
    for p in range(P):
        if counts[p]:
            vectors[p] = (float(med_x[p]), float(med_y[p]), 0.0, int(counts[p]))
    cpu_sec = time.perf_counter() - t1
    if verbose:
        logger.info(
            "hip chunk pairs=%d fields=%d wall=%.2fs (up+comp=%.0fms down=%.0fms async=%s) select=%.2fs",
            P,
            F,
            wall,
            stats[0],
            stats[1],
            bool(stats[2]),
            cpu_sec,
        )
    return {"vectors": vectors, "wall": wall, "stats": stats.tolist(), "cpu_sec": cpu_sec}


def run(pairs: list[tuple[np.ndarray, np.ndarray]], verbose: bool = False) -> dict:
    """Run the batched HIP pipeline over frame pairs with VRAM-derived chunking.

    The kernel library is loaded once and reused across chunks (streaming
    pattern); chunks are processed when pairs exceed the VRAM-derived batch
    size.

    Args:
        pairs: list of (curr_frame, prev_frame) grayscale uint8 tuples at
            working resolution (all frames must share the geometry)
        verbose: log per-chunk timing (off by default)

    Returns:
        dict with ``vectors`` (per-pair median translations or None),
        ``wall``, ``stats`` (upload+compute ms, download ms, async flag),
        ``cpu_sec``.
    """
    if not pairs:
        return {"vectors": [], "wall": 0.0, "stats": [0.0, 0.0, 0.0], "cpu_sec": 0.0}

    with _RUN_LOCK:
        fn, backend, dev_idx = _load_library()
        _set_device(backend, dev_idx)
        optimal_batch = calculate_optimal_batch_size(pairs[0][0].shape, max_pairs=len(pairs))

        if len(pairs) <= optimal_batch:
            return _process_chunk(pairs, verbose, fn)

        if verbose:
            logger.info("processing %d pairs in chunks of %d", len(pairs), optimal_batch)

        all_vectors: list = []
        all_wall = 0.0
        all_gpu = 0.0
        all_cpu = 0.0
        for i in range(0, len(pairs), optimal_batch):
            chunk = pairs[i : i + optimal_batch]
            result = _process_chunk(chunk, verbose, fn)
            all_vectors.extend(result["vectors"])
            all_wall += result["wall"]
            all_gpu += result["stats"][0]
            all_cpu += result["cpu_sec"]

        return {
            "vectors": all_vectors,
            "wall": all_wall,
            "stats": [all_gpu, 0.0, 1.0],
            "cpu_sec": all_cpu,
        }
