#!/usr/bin/env bash
# Builds the kernel library for AMD with hipcc. The Python code finds it in lib/rocm/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p lib/rocm
hipcc -O3 -fPIC --shared -o lib/rocm/libvidstab_sad_hip.so vidstab_sad.hip \
  --offload-arch=gfx1100 --offload-arch=gfx1101 --offload-arch=gfx1102 \
  --offload-arch=gfx1200 --offload-arch=gfx1201
echo "built lib/rocm/libvidstab_sad_hip.so"
