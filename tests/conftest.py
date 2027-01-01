"""The kernels compiled for the CPU, so that they can be tested without a GPU."""

import contextlib
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hip_vidstab import pipeline as P  # noqa: E402


@pytest.fixture(scope="session")
def _cpu_build(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler")
    target = tmp_path_factory.mktemp("kernels") / "cpu.so"
    source = ROOT / "src" / "hip_vidstab" / "kernels" / "vidstab_sad.hip"
    shim = ROOT / "tests" / "hip_shim"
    subprocess.run([compiler, "-O3", "-fPIC", "-shared", f"-I{shim}", "-x", "c++", source, "-o", target], check=True)
    return P._declare(ctypes.CDLL(str(target)))


@pytest.fixture
def cpu_lib(_cpu_build):
    ctypes.c_size_t.in_dll(_cpu_build, "shim_memory_limit").value = 2**63
    yield _cpu_build
    _cpu_build.hip_release()


@pytest.fixture
def on_cpu(cpu_lib, monkeypatch):
    """run() with the CPU build and no limit from the free memory."""
    monkeypatch.setattr(P, "_load_library", lambda: (cpu_lib, "cpu", 0))
    monkeypatch.setattr(P, "_on_device", lambda *_: contextlib.nullcontext())

    def no_gpu():
        raise P._NoBackend("test")

    monkeypatch.setattr(P, "_select_backend", no_gpu)
    return cpu_lib
