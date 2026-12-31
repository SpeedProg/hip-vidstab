# hip-vidstab

GPU (HIP/CUDA) camera-jitter measurement backend with
ffmpeg-vidstab-compatible search semantics (`±0.5px` / `±2` stability
tolerance, validated against `vidstabdetect`).

On very shaky clips the results can differ more: in a comparison of 30 clips, 28 were within ±0.5 px of
`vidstabdetect`, and two strongly shaking clips differed by 1.4 and 2.6 px.

Measures per-frame-pair translation vectors on the GPU; callers aggregate
them into whatever score they need. The released wheel contains the kernel
library for **AMD (ROCm)**. The code also supports NVIDIA (CUDA), but nobody has
tested it and you must build that library yourself (see below). The probe picks
**AMD first**, then NVIDIA, and reports unavailable so the caller can fall back (e.g. to
ffmpeg) when no GPU backend works. **This package contains no ffmpeg code
and no fallback logic** — absence handling belongs to the consumer.

- License: **LGPL-2.1-or-later** (see LICENSE). No code is copied from
  vid.stab; algorithms are reimplemented (provenance below).
- Status: alpha. ROCm/gfx1100 fully verified; everything else is
  compile-verified only (see support table).

## Installation

Download the wheel from the [releases](https://github.com/speedprog/hip-vidstab/releases) and install it:

```sh
pip install hip_vidstab-0.1.1-py3-none-linux_x86_64.whl
```

It is not on PyPI, because PyPI does not accept wheels that need an installed GPU runtime.

## Usage

```python
from hip_vidstab import run, hip_available, backend, list_devices

if not hip_available():
    ...  # caller fallback, e.g. ffmpeg vidstab
result = run([(curr, prev), ...])  # grayscale uint8 pairs, same geometry
vectors = result["vectors"]  # per-pair (dx, dy, 0.0, nfields) or None
```

Device selection (env wins over any stored setting):

```sh
HIP_VIDSTAB_BACKEND=auto|rocm|cuda   # default auto (AMD first)
HIP_VIDSTAB_DEVICE=<index>|pci:<bus> # default: index 0 of selected backend
```

Indices are post-mask ordinals (PyTorch/ORT convention):
`HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` are honored automatically.
`pci:` bus ids are stable across reboots/driver updates (`nvidia-smi` /
`rocminfo` show them; 4- and 8-hex domains both match). UUID users: mask
to one device via `CUDA_VISIBLE_DEVICES=<uuid>` and use index 0.
Explicit bad specs fail loudly with the device list; `auto` mode falls
through silently. `list_devices()` returns the enumerable table for UIs.

## Support matrix

| Flavor | Archs (fatbin) | Parity vs vidstab | Notes |
|---|---|---|---|
| ROCm gfx1100 | ✅ verified here | 20/20 verdicts | RX 7900 XT host |
| ROCm gfx1101/1102/1200/1201 | compile only | **experimental, unverified** | same fatbin |
| CUDA sm_80/86/87/89/90/100/120 | not in the wheel | **experimental, unverified** | build it yourself |

Testing policy: only hardware on hand is ever used. No self-hosted GPU
runners, no deferred-hardware verification. Unverified archs ship
compile-checked and clearly labeled; labels promote only on measured
parity. Windows is absent (unbuildable without a Windows machine).

Runtime prereqs: ROCm 7.x or 10.x userspace *or* CUDA 12.x
(`nvidia-cuda-runtime-cu12` on PyPI covers the CUDA side).

## Building wheels

Requires: Python 3.10+, `pip install build`, and (ROCm flavor) `hipcc`.
No publishing happens in these steps — artifacts land in `dist/` only;
uploads are manual and explicitly approved.

```sh
build/build_wheel.sh            # ROCm .so + wheel + sdist
```

What it does: builds `kernels/lib/rocm/*.so` via `kernels/build.sh`
(gfx1100/1101/1102/1200/1201 fatbin), packs the platform wheel
(`py3-none-linux_x86_64`: one wheel for all Python versions), packs the sdist (sources only — the script
fails the build if a `.so` slips in), and lists wheel contents.

CUDA flavor (needs no GPU, needs Docker):

```sh
docker build -f docker/Dockerfile.cuda -t hip-vidstab-cuda-build .
docker create --name cwv hip-vidstab-cuda-build
docker cp cwv:/src/libvidstab_sad_hip.so src/hip_vidstab/kernels/lib/cuda/
docker rm cwv
build/build_wheel.sh            # now packs both flavors (AMD-first probe)
```

Tag notes: the wheel is `linux_x86_64`, not `manylinux_*` — honest,
because the `.so` links external ROCm/CUDA runtimes by design (same
convention as AMD's own wheels, which also skip auditwheel repair).
The `.so` itself needs only glibc 2.2.5; the binding constraint is the
GPU runtime, probed at import time. The sdist carries full sources
(LGPL requirement) and never binaries.

Release checklist (manual): bump `__version__` (+ `PIPELINE_VERSION`
iff numerics/contract changed) → rebuild → parity battery per support
table → upload wheel+sdist (maintainer only).

## Algorithm provenance

Search semantics mirror ffmpeg's vidstab (`motiondetect.c`, Georg
Martius et al., LGPL-2.1-or-later — no code copied; formulas and field
geometry reimplemented for comparability):

- Block matching + SAD: Jain & Jain, *IEEE Trans. Communications*, 1981.
- Coarse-to-fine step halving: Bergen, Anandan, Hanna & Hingorani,
  *ECCV 1992*.
- Michelson contrast field selection: Michelson, *Studies in Optics*,
  Univ. of Chicago Press, 1927 (vid.stab adds the +0.1 term).
- Center-biased search rationale: Li–Zeng–Liou 1994; Zhu–Ma 2000
  (diamond search).
- L1-optimal paths (Grundmann et al., CVPR 2011) belong to vid.stab's
  *transform* side, which this package does not implement.

Deliberate divergences (same tolerance gate): no early-exit (SPMD),
refine-around-winner on the reference halving schedule, no fine field
set / mean-match gating / transform fit (scoring, not stabilization),
absolute `MAX_MATCH` plausibility bound, cross-pair batched launches,
persistent grow-on-demand device buffers (hence single-stream,
process-serialized calls), VRAM-derived auto-chunking.
