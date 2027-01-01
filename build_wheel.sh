#!/usr/bin/env bash
# Builds the wheel and the source archive into dist/. Needs `pip install build` and, unless SKIP_KERNELS=1, hipcc.
# SKIP_KERNELS=1 packs the kernel libraries that are in src/hip_vidstab/kernels/lib (see docker/).
set -euo pipefail
cd "$(dirname "$0")"

[ "${SKIP_KERNELS:-0}" = 1 ] || ./src/hip_vidstab/kernels/build.sh
compgen -G "src/hip_vidstab/kernels/lib/*/libvidstab_sad_hip.so" > /dev/null || { echo "ERROR: no kernel library" >&2; exit 1; }

# setuptools reuses files of earlier builds and would pack an old library, so build in a fresh copy.
stage="$(mktemp -d)"
cp -r LICENSE MANIFEST.in README.md pyproject.toml setup.py build_wheel.sh src tests docker "$stage"
mkdir "$stage/out"

# Separately: the source archive has no libraries, so a wheel built from it would have none either.
python3 -m build --wheel --outdir "$stage/out" "$stage" > /dev/null
python3 -m build --sdist --outdir "$stage/out" "$stage" > /dev/null

python3 -m zipfile -l "$stage"/out/*.whl
if tar -tzf "$stage"/out/*.tar.gz | grep '\.so$'; then
  echo "ERROR: the source archive contains libraries" >&2
  exit 1
fi
mkdir -p dist
cp "$stage"/out/* dist/
ls -l dist
