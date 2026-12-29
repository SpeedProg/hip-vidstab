#!/usr/bin/env bash
# Build the ROCm flavor kernel library (hip_process entry point).
# Builder needs ROCm hipcc (host with the TheRock SDK, or docker/Dockerfile.rocm).
# The .so lands in lib/rocm/; pipeline.py resolves it relative to its own file.
# CUDA flavor: docker/Dockerfile.cuda (HIP_PLATFORM=nvidia) -> lib/cuda/.
set -euo pipefail
HERE="$(dirname "$0")"
OUT="$HERE/lib/rocm/libvidstab_sad_hip.so"
mkdir -p "$HERE/lib/rocm"
hipcc -O3 -fPIC --shared -o "$OUT" "$HERE/vidstab_sad.hip" \
  --offload-arch=gfx1100 --offload-arch=gfx1101 --offload-arch=gfx1102 \
  --offload-arch=gfx1200 --offload-arch=gfx1201
echo "built $OUT"
