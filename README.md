# hip-vidstab

Measures how the camera moves between video frames, on the GPU. It follows the search of ffmpeg's
[vidstabdetect](https://ffmpeg.org/ffmpeg-filters.html#vidstabdetect-1) (the vid.stab library) and returns one motion
vector per pair of frames. Use it to find shaky clips. It does not stabilize video.

- Runs on **AMD GPUs** with ROCm on Linux. The code can also be built for NVIDIA, but nobody has tested that.
- Takes frames as NumPy arrays. It does not read video files and contains no ffmpeg code.
- Alpha: the interface can still change.

## Installation

You need Python 3.10 or newer and the ROCm runtime (`libamdhip64.so.7`). Download the wheel from the
[releases](https://github.com/SpeedProg/hip-vidstab/releases), then:

```sh
pip install hip_vidstab-0.1.2-py3-none-linux_x86_64.whl
```

It is not on PyPI, which does not accept Linux wheels that need a separately installed library like the GPU runtime.

## Usage

```python
from hip_vidstab import hip_available, run

if not hip_available():
    ...  # no usable GPU: use something else, for example ffmpeg

# frames: 2D uint8 NumPy arrays (grayscale), all of one size, at least 70x70
pairs = [(frames[i], frames[i - 1]) for i in range(1, len(frames))]
for vector in run(pairs)["vectors"]:
    if vector is None:
        ...  # nothing to measure, for example a black frame
    else:
        dx, dy, _, fields = vector  # motion in pixels, and how many fields it is based on
```

- **Range:** motion up to about 1/7 of the shorter side can be measured (38 px at 480x276). Scale frames down to measure
  faster: the work grows quickly with the size.
- **Speed:** pairs that share a frame should use the same array (or `video[i]` of one 3D array), not copies. It is then
  uploaded only once.
- **Precision:** each field gives whole pixels. The vector is the median of the fields.
- **Memory:** long lists are split to fit the free GPU memory, and batches get smaller if it runs out. The buffers stay
  allocated until the process ends.
- **Threads:** `run` can be called from several threads, one call is processed at a time.
- **Errors:** `run` raises `ValueError` for unusable frames or a device that does not exist, `OSError` without a usable
  GPU and `RuntimeError` if the GPU fails.

### Choosing a GPU

```sh
HIP_VIDSTAB_BACKEND=auto|rocm|cuda                   # default auto: AMD first
HIP_VIDSTAB_DEVICE=<index>|pci:<bus id>|uuid:<uuid>  # default: the first GPU
```

`list_devices()` shows index, name, memory, bus id and UUID (name and UUID only for AMD). The index counts visible GPUs, so
`HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` apply. If the chosen GPU does not exist, `run` raises an error that lists
the available ones, and `hip_available()` logs it and returns `False`.

## How close is it to ffmpeg?

Measured with version 0.1.2 on 30 real clips scaled to a height of 276 px. Both got identical frames, and `vidstabdetect`
(vid.stab 1.1.0) ran with `shakiness=8:accuracy=12:mincontrast=0.2`. For ffmpeg, the vector is the median of its fields.

| 5,207 pairs of frames | |
|---|---|
| Difference of at most 0.5 px | 98.6 % |
| Largest difference | 8.5 px |

With known motion (a window moved over still pictures, 480 pairs, up to 38 px), both found the exact shift every time.
Beyond the search range, both are unreliable.

## Speed

Median time in ms for a list of pairs, version 0.1.2 on an RX 7900 XT, ffmpeg on a Ryzen 9 5950X (16 cores):

| Frames | Pairs | Camera | hip-vidstab | vidstabdetect | |
|---|---|---|---|---|---|
| 480x276 | 60 | calm | 3.7 | 77 | 21x |
| 480x276 | 60 | shaky | 3.7 | 74 | 20x |
| 480x276 | 4000 | calm | 121 | 2711 | 22x |
| 480x276 | 4000 | shaky | 126 | 2555 | 20x |
| 1920x1080 | 240 | calm | 110 | 2676 | 24x |
| 1920x1080 | 240 | shaky | 168 | 2783 | 17x |

The frames were generated and already decoded. The ffmpeg times include starting the program and reading the raw frames from
a file. The first call in a process takes longer, because it starts the GPU.

## Tested hardware

| GPU | State |
|---|---|
| gfx1100 (RX 7900 XT) | tested, with ROCm 7.2 and 10.1 |
| gfx1101, gfx1102, gfx1200, gfx1201 | in the wheel, compiled but never run |
| NVIDIA | not in the wheel, compiles with CUDA 12.8 but never run |

## Building

For AMD, with `hipcc` and `pip install build`:

```sh
./build_wheel.sh
```

This puts the wheel and the source archive in `dist/`. Without `hipcc`, or for NVIDIA, build the kernel library with Docker:

```sh
docker build -f docker/Dockerfile.rocm -o src/hip_vidstab/kernels/lib/rocm .
docker build -f docker/Dockerfile.cuda -o src/hip_vidstab/kernels/lib/cuda .
SKIP_KERNELS=1 ./build_wheel.sh   # packs the libraries that are there
```

Tests: `pip install pytest && pytest`. They compile the kernels for the CPU with `g++` and compare them with a plain NumPy
version. With a GPU, they also check that it gives exactly the same results.

## How it works

Every frame is box-blurred (7x7). Each field of the current frame is compared with the previous frame (sum of absolute
differences), first on a grid with 6 px steps, then around the best match with 3 px and 1 px steps. The fields with the most
contrast are used, spread over the picture, and the result is the median of their shifts. A position is given up as soon as
it is worse than one that was already measured, which does not change the result.

Differences to vid.stab:

- no second pass with small fields, and no fit of rotation and zoom
- matches with a mean difference of 8 or more are dropped
- a fixed setting: accuracy 12, contrast 0.2, step 6

## License

LGPL-2.1-or-later, see [LICENSE](LICENSE). The search, field layout and field selection are reimplemented after
`motiondetect.c` of [vid.stab](https://github.com/georgmartius/vid.stab) by Georg Martius and others. vid.stab is under the
same license since 2026, releases up to 1.1.2 were under the GPL.
