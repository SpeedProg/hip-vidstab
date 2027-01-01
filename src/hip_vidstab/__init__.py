"""hip-vidstab: camera motion between video frames, measured on the GPU.

Follows the search of ffmpeg's vidstabdetect. For AMD (ROCm); the code for
NVIDIA (CUDA) is untested. See README.md.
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
