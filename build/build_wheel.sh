#!/usr/bin/env bash
# Build hip-vidstab wheels (Linux). No publishing happens here — artifacts
# land in dist/ for inspection; uploads are a manual, explicitly-approved step.
#
#   build/build_wheel.sh            # ROCm flavor wheel + sdist (needs hipcc)
#   ROCM wheel only: the CUDA flavor .so must be cross-built first, e.g.:
#     docker build -f docker/Dockerfile.cuda -t hip-vidstab-cuda-build .
#     docker create --name cwv hip-vidstab-cuda-build
#     docker cp cwv:/src/libvidstab_sad_hip.so src/hip_vidstab/kernels/lib/cuda/
#     docker rm cwv
#   then re-run this script to pack the wheel with both flavors.
set -euo pipefail
HERE="$(dirname "$0")"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

# Fresh staging every build: setuptools reuses build/lib blindly and will
# otherwise pack a stale (or missing) .so without warning. (Targeted:
# never the whole build/ dir — this script lives in it.)
rm -rf build/lib build/bdist.* build/temp.* dist

echo "==> building ROCm kernel library"
./src/hip_vidstab/kernels/build.sh

echo "==> building wheel (from tree: includes prebuilt .so) + sdist (sources only)"
# NOTE: plain `python -m build` builds the wheel FROM the sdist, and
# MANIFEST.in excludes *.so from the sdist — so build them separately.
python3 -m build --wheel --outdir dist/ 2>&1 | tail -1
python3 -m build --sdist --outdir dist/ 2>&1 | tail -1

echo "==> wheel contents"
python3 -m zipfile -l dist/hip_vidstab-*.whl | grep -E "dist-info|\.so|pipeline" || true

echo "==> sdist must NOT contain .so files"
if python3 -c "import tarfile,glob,sys; t=tarfile.open(glob.glob('dist/*.tar.gz')[0]); sys.exit(1 if any(n.endswith('.so') for n in t.getnames()) else 0)"; then
  echo "sdist clean (no .so)"
else
  echo "ERROR: sdist contains .so files" >&2
  exit 1
fi
echo "done: dist/"
