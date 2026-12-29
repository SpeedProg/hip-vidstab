"""hip-vidstab: GPU (HIP/CUDA) camera-jitter measurement backend.

Batched SAD motion measurement with ffmpeg-vidstab-compatible search
semantics for AMD (ROCm) and, untested, NVIDIA (CUDA). The probe picks AMD first, then NVIDIA, and reports unavailable
so callers can fall back (e.g. to ffmpeg) when no GPU backend works.

Device selection: HIP_VIDSTAB_BACKEND=auto|rocm|cuda,
HIP_VIDSTAB_DEVICE=<index>|pci:<bus-id>. See README.md.
"""

from hip_vidstab.pipeline import (
    PIPELINE_VERSION,
    __version__,
    backend,
    calculate_optimal_batch_size,
    hip_available,
    list_devices,
    run,
)

__all__ = [
    "PIPELINE_VERSION",
    "__version__",
    "backend",
    "calculate_optimal_batch_size",
    "hip_available",
    "list_devices",
    "run",
]
