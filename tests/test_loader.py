"""Loader/backend/device selection tests (no GPU required — all HIP libs mocked)."""

import ctypes

import pytest

from hip_vidstab import pipeline as P


class _FakeRT:
    """Fake backend runtime lib: 2 devices, bus ids in both domain widths."""

    def __init__(self, tag, devices=2):
        self.tag = tag
        self._num_devices = devices
        prefix = "hip" if tag == "rocm" else "cuda"
        self._mem = f"{prefix}MemGetInfo"
        self._set = f"{prefix}SetDevice"
        self._count = f"{prefix}GetDeviceCount"
        self.calls = []

    def __getattr__(self, name):
        if name in (self._mem,):
            per_dev_total = {0: 20 * 1024**3, 1: 8 * 1024**3}

            def meminfo(free_p, total_p):
                import ctypes as _c

                dev = self.calls[-1][1] if self.calls and self.calls[-1][0] == "set" else 0
                _c.cast(free_p, _c.POINTER(_c.c_size_t)).contents.value = 8 * 1024**3
                _c.cast(total_p, _c.POINTER(_c.c_size_t)).contents.value = per_dev_total.get(dev, 0)
                return 0

            return meminfo
        if name in (self._set,):

            def setdev(i):
                self.calls.append(("set", i))
                return 0

            return setdev
        if name in ("hipGetDevice", "cudaGetDevice"):

            def getdev(n_p):
                import ctypes as _c

                _c.cast(n_p, _c.POINTER(_c.c_int)).contents.value = 0
                return 0

            return getdev
        if name == self._count:

            def count(n_p, _n=self._num_devices):
                import ctypes as _c

                _c.cast(n_p, _c.POINTER(_c.c_int)).contents.value = _n
                return 0

            return count
        if name == "hipDeviceGetName":

            def getname(buf, _n, i):
                import ctypes as _c

                nm = f"{self.tag}-gpu-{i}".encode()
                _c.memmove(buf, nm + b"\0" * (256 - len(nm)), 256)
                return 0

            return getname
        if name == "hipDeviceGetUuid":

            def getuuid(buf, i):
                import ctypes as _c

                raw = bytes([i + 1]) * 16
                _c.memmove(buf, raw, 16)
                return 0

            return getuuid
        if name.endswith("GetPCIBusId"):

            def bus(buf, _n, i):
                import ctypes as _c

                bid = b"0000:03:00.0" if i == 0 else b"00000000:04:00.0"
                _c.memmove(buf, bid, len(bid) + 1)
                return 0

            return bus
        raise AttributeError(name)


class _FakeKernelLib:
    def __init__(self):
        self.hip_process = lambda *args: 0
        self.hip_cached_bytes = lambda: 0
        self.hip_release = lambda: None


def _patch_cdll(monkeypatch, present=(), devices=2):
    """Route ctypes.CDLL: flavor .so per `present`, runtime libs faked."""
    import ctypes as _c

    real = _c.CDLL

    def fake(path, *a, **k):
        s = str(path)
        if s.endswith(".so") and ("rocm" in s or "cuda" in s):
            flavor = "rocm" if "rocm" in s else "cuda"
            if flavor in present:
                return _FakeKernelLib()
            raise OSError(f"no {s}")
        if "amdhip" in s or "cudart" in s or "hip" in s.lower() or "cuda" in s.lower():
            tag = "cuda" if "cudart" in s or "cuda" in s.lower() else "rocm"
            return _FakeRT(tag, devices=devices)
        return real(path, *a, **k)

    monkeypatch.setattr(ctypes, "CDLL", fake)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("HIP_VIDSTAB_BACKEND", raising=False)
    monkeypatch.delenv("HIP_VIDSTAB_DEVICE", raising=False)
    P.hip_available.cache_clear()
    P._LIB_CACHE.clear()
    yield
    P.hip_available.cache_clear()
    P._LIB_CACHE.clear()


def test_amd_first_when_both_present(monkeypatch, tmp_path):
    (tmp_path / "rocm").mkdir()
    (tmp_path / "cuda").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    (tmp_path / "cuda" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    _patch_cdll(monkeypatch, present=("rocm", "cuda"))
    be, _lib, _rt, _dev = P._select_backend()
    assert (be, _dev) == ("rocm", 0)


def test_cuda_fallback_when_rocm_lib_missing(monkeypatch, tmp_path):
    (tmp_path / "cuda").mkdir()
    (tmp_path / "cuda" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    _patch_cdll(monkeypatch, present=("cuda",))
    be, _lib, _rt, _dev = P._select_backend()
    assert (be, _dev) == ("cuda", 0)


def test_backend_override_wins(monkeypatch, tmp_path):
    (tmp_path / "rocm").mkdir()
    (tmp_path / "cuda").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    (tmp_path / "cuda" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    monkeypatch.setenv("HIP_VIDSTAB_BACKEND", "cuda")
    _patch_cdll(monkeypatch, present=("rocm", "cuda"))
    be, _lib, _rt, _dev = P._select_backend()
    assert be == "cuda"
    assert _dev == 0


def test_no_devices_means_unavailable(monkeypatch, tmp_path):
    (tmp_path / "rocm").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    _patch_cdll(monkeypatch, present=("rocm",), devices=False)
    assert P.hip_available() is False
    assert P.backend() is None


def test_device_index_and_pci_specs(monkeypatch, tmp_path):
    (tmp_path / "rocm").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    _patch_cdll(monkeypatch, present=("rocm",))
    devs = P.list_devices("rocm")
    assert [(d["index"], d["pci_bus"]) for d in devs] == [(0, "0000:03:00.0"), (1, "00000000:04:00.0")]
    assert P._find_device(devs, "1") == 1
    assert P._find_device(devs, "pci:0000:04:00.0") == 1  # 8-hex domain matches 4-hex
    assert P._find_device(devs, None) == 0
    assert P._find_device(devs, "7") is None


def test_device_fields_come_from_stable_apis(monkeypatch, tmp_path):
    """Name via GetName, VRAM per device via memGetInfo, bus via PCIBusId."""
    (tmp_path / "rocm").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    _patch_cdll(monkeypatch, present=("rocm",))
    devs = P.list_devices("rocm")
    assert [(d["index"], d["name"], d["vram_gb"]) for d in devs] == [
        (0, "rocm-gpu-0", 20.0),
        (1, "rocm-gpu-1", 8.0),
    ]


class _FakeRTNoName(_FakeRT):
    """Runtime predating hipDeviceGetName: names degrade to unknown."""

    def __getattr__(self, name):
        if name == "hipDeviceGetName":
            raise AttributeError(name)
        return super().__getattr__(name)


def test_unknown_name_fallback(monkeypatch, tmp_path):
    """Runtimes without hipDeviceGetName still enumerate (name unknown)."""
    import ctypes as _c

    (tmp_path / "rocm").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    real_cdll = _c.CDLL

    def fake(path, *a, **k):
        s = str(path)
        if "amdhip" in s:
            return _FakeRTNoName("rocm")
        return real_cdll(path, *a, **k)

    monkeypatch.setattr(ctypes, "CDLL", fake)
    devs = P.list_devices("rocm")
    assert [d["name"] for d in devs] == ["unknown", "unknown"]
    assert [d["vram_gb"] for d in devs] == [20.0, 8.0]


def test_uuid_spec_matching_and_normalization(monkeypatch, tmp_path):
    (tmp_path / "rocm").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    _patch_cdll(monkeypatch, present=("rocm",))
    devs = P.list_devices("rocm")
    assert [d["uuid"] for d in devs] == ["01010101010101010101010101010101", "02020202020202020202020202020202"]
    assert P._find_device(devs, "uuid:02020202020202020202020202020202") == 1
    # GPU- prefix, dashes, case-insensitive
    assert P._find_device(devs, "uuid:GPU-02020202-0202-0202-0202-020202020202") == 1
    assert P._find_device(devs, "uuid:deadbeef") is None


@pytest.mark.parametrize("backend", ["rocm", "auto", None])
def test_a_device_that_does_not_exist_is_an_error(monkeypatch, tmp_path, backend):
    (tmp_path / "rocm").mkdir()
    (tmp_path / "rocm" / "libvidstab_sad_hip.so").touch()
    monkeypatch.setattr(P, "_ROCM_LIB", tmp_path / "rocm" / "libvidstab_sad_hip.so")
    monkeypatch.setattr(P, "_CUDA_LIB", tmp_path / "cuda" / "libvidstab_sad_hip.so")
    if backend:
        monkeypatch.setenv("HIP_VIDSTAB_BACKEND", backend)
    monkeypatch.setenv("HIP_VIDSTAB_DEVICE", "9")
    _patch_cdll(monkeypatch, present=("rocm",))
    with pytest.raises(P._BadDeviceSpec, match="rocm-gpu-0"):
        P._select_backend()
    assert P.hip_available() is False


def test_missing_runtime_functions_do_not_raise(monkeypatch):
    class Empty:
        pass

    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: Empty())
    assert P.list_devices() == []
