"""Results of run(): against a plain NumPy version, known motion and the GPU."""

import ctypes

import numpy as np
import pytest

from hip_vidstab import pipeline as P


def _scene(rng, h, w):
    """Smooth random texture."""
    small = rng.random((h // 6 + 2, w // 6 + 2)) * 255
    y, x = np.arange(h) / 6, np.arange(w) / 6
    yi, xi = y.astype(int), x.astype(int)
    fy, fx = (y - yi)[:, None], (x - xi)[None]
    top = small[yi][:, xi] * (1 - fx) + small[yi][:, xi + 1] * fx
    low = small[yi + 1][:, xi] * (1 - fx) + small[yi + 1][:, xi + 1] * fx
    return (top * (1 - fy) + low * fy).astype(np.uint8)


def _pan(rng, h, w, shifts):
    """Frames of a window that moves over a scene by the given (dx, dy)."""
    path = np.cumsum([(0, 0), *shifts], axis=0)
    path -= path.min(axis=0)
    scene = _scene(rng, h + path[:, 1].max(), w + path[:, 0].max())
    return [scene[y : y + h, x : x + w].copy() for x, y in path]


def _pairs(frames):
    return [(frames[i], frames[i - 1]) for i in range(1, len(frames))]


def _plain_selection(contrasts, rows, max_fields):
    scored = [(c if c >= P.MIN_CONTRAST else 0.0, i) for i, c in enumerate(contrasts)]
    length = len(scored) // (rows + 1) + 1
    picked = []
    for s in range(rows + 1):
        segment = sorted(scored[s * length : (s + 1) * length], key=lambda t: -t[0])
        picked += [i for c, i in segment[: max_fields // (rows + 1)] if c > 0]
    rest = [i for c, i in sorted(scored, key=lambda t: -t[0]) if c > 0 and i not in picked]
    return sorted(picked + rest[: max_fields - len(picked)])


def _plain(curr, prev):
    """The same measurement written directly in NumPy."""
    h, w = curr.shape
    geo = P.compute_geometry(w, h)

    def blur(img):
        pad = np.pad(img.astype(int), 3, mode="reflect")
        return (sum(pad[y : y + h, x : x + w] for y in range(7) for x in range(7)) + 24) // 49

    c, p = blur(curr), blur(prev)
    ms, size = geo["max_shift"], geo["field_size"]
    shifts, contrasts, matches = [], [], []
    for fx, fy, _ in geo["fields"]:
        y0, x0 = fy - size // 2, fx - size // 2
        patch = c[y0 : y0 + size, x0 : x0 + size]

        def error(dx, dy, patch=patch, y0=y0, x0=x0):
            return int(abs(patch - p[y0 + dy : y0 + dy + size, x0 + dx : x0 + dx + size]).sum())

        best, bx, by = error(0, 0), 0, 0
        for radius, step in ((ms, 6), (3, 3), (2, 1)):
            cx, cy = bx, by
            for dy in range(-radius, radius + 1, step):
                for dx in range(-radius, radius + 1, step):
                    x, y = np.clip(cx + dx, -ms, ms), np.clip(cy + dy, -ms, ms)
                    e = error(x, y)
                    if e < best:
                        best, bx, by = e, x, y
        shifts.append((bx, by))
        matches.append(best / size**2)
        contrasts.append((patch.max() - patch.min()) / (patch.max() + patch.min() + 0.1))
    picked = _plain_selection(contrasts, geo["rows"], geo["max_fields"])
    used = [shifts[i] for i in picked if matches[i] < P.MAX_MATCH and max(map(abs, shifts[i])) < ms]
    return (*np.median(used, axis=0).tolist(), 0.0, len(used)) if used else None


@pytest.mark.parametrize(("h", "w"), [(70, 70), (120, 161), (150, 97), (71, 203), (276, 480)])
def test_matches_a_plain_numpy_version(on_cpu, h, w):
    rng = np.random.default_rng(3)
    frames = _pan(rng, h, w, rng.integers(-18, 19, (5, 2)))
    frames = [np.clip(f + rng.normal(0, 6, f.shape), 0, 255).astype(np.uint8) for f in frames]
    assert P.run(_pairs(frames))["vectors"] == [_plain(c, p) for c, p in _pairs(frames)]


def test_finds_known_motion_up_to_the_limit(on_cpu):
    limit = P.compute_geometry(240, 160)["max_shift"]
    shifts = [(0, 0), (1, 0), (-3, 7), (limit - 1, 0), (0, 1 - limit), (limit - 1, limit - 1)]
    found = P.run(_pairs(_pan(np.random.default_rng(1), 160, 240, shifts)))["vectors"]
    assert [v[:2] for v in found] == [tuple(map(float, s)) for s in shifts]


def test_motion_beyond_the_limit_is_not_reported_as_the_limit(on_cpu):
    limit = P.compute_geometry(240, 160)["max_shift"]
    for vector in P.run(_pairs(_pan(np.random.default_rng(1), 160, 240, [(limit + 1, 0), (0, -limit - 2)])))["vectors"]:
        assert vector is None or max(abs(vector[0]), abs(vector[1])) < limit


def test_flat_frames_have_no_result(on_cpu):
    assert P.run(_pairs([np.full((120, 160), 90, np.uint8)] * 3))["vectors"] == [None, None]


def test_pairs_do_not_need_to_share_frames(on_cpu):
    frames = _pan(np.random.default_rng(5), 120, 160, [(2, 1), (-4, 3), (0, 5)])
    shared = P.run(_pairs(frames))["vectors"]
    assert P.run([(c.copy(), p.copy()) for c, p in _pairs(frames)])["vectors"] == shared


def test_batches_give_the_same_result(on_cpu, monkeypatch):
    frames = _pan(np.random.default_rng(5), 120, 160, [(2, 1), (-4, 3), (0, 5), (1, 1), (7, 0)])
    whole = P.run(_pairs(frames))["vectors"]
    monkeypatch.setattr(P, "MAX_BATCH_SIZE", 2)
    assert P.run(_pairs(frames))["vectors"] == whole


def test_a_full_gpu_gets_smaller_batches(on_cpu):
    frames = _pan(np.random.default_rng(5), 120, 160, [(2, 1), (-4, 3), (0, 5), (1, 1), (7, 0)])
    whole = P.run(_pairs(frames))["vectors"]
    on_cpu.hip_release()
    limit = ctypes.c_size_t.in_dll(on_cpu, "shim_memory_limit")
    limit.value = 300_000  # not enough for all five pairs
    assert P.run(_pairs(frames))["vectors"] == whole
    limit.value = 100
    on_cpu.hip_release()
    with pytest.raises(RuntimeError, match="memory"):
        P.run(_pairs(frames))


def test_old_buffers_are_freed_before_giving_up(on_cpu):
    pairs = _pairs(_pan(np.random.default_rng(5), 120, 160, [(2, 1)]))
    whole = P.run(pairs)["vectors"]
    on_cpu.hip_release()
    small = _pairs(_pan(np.random.default_rng(5), 70, 70, [(1, 0)] * 30))
    P.run(small)
    limit = ctypes.c_size_t.in_dll(on_cpu, "shim_memory_limit")
    limit.value = on_cpu.hip_cached_bytes() + 10
    assert P.run(pairs)["vectors"] == whole


def test_no_memory_for_a_launch_gets_smaller_batches(on_cpu):
    pairs = _pairs(_pan(np.random.default_rng(5), 120, 160, [(2, 1), (-4, 3)]))
    whole = P.run(pairs)["vectors"]
    ctypes.c_int.in_dll(on_cpu, "shim_fail_launch").value = 2
    assert P.run(pairs)["vectors"] == whole


def test_rows_of_one_array_are_uploaded_once(on_cpu):
    video = np.stack(_pan(np.random.default_rng(5), 120, 160, [(2, 1), (-4, 3), (0, 5)]))
    pairs = [(video[i], video[i - 1]) for i in range(1, 4)]
    assert len(P._distinct_frames(pairs)[0]) == 4
    assert [v[:2] for v in P.run(pairs)["vectors"]] == [(2.0, 1.0), (-4.0, 3.0), (0.0, 5.0)]


def test_more_frames_than_fit_the_upload_buffers(on_cpu):
    rng = np.random.default_rng(5)
    scene = _scene(rng, 90, 90)
    at = rng.integers(0, 11, (7500, 2))  # 37 MB, the two buffers hold 32 MB
    frames = [scene[y : y + 70, x : x + 70] for x, y in at]
    frames = [f.copy() if i % 2 else f for i, f in enumerate(frames)]  # with and without gaps in memory
    vectors = P.run(_pairs(frames))["vectors"]
    assert [v[:2] for v in vectors] == [tuple(map(float, d)) for d in np.diff(at, axis=0)]


def test_views_with_the_same_start_are_different_frames(on_cpu):
    picture = _pan(np.random.default_rng(5), 120, 120, [])[0]
    pair = (picture, picture.T)
    assert P.run([pair])["vectors"] == P.run([(picture.copy(), picture.T.copy())])["vectors"]


def test_selection_matches_a_plain_version():
    rng = np.random.default_rng(2)
    for rows, cols in [(3, 3), (5, 11), (11, 5), (4, 7)]:
        fields = rows * cols
        contrast = np.round(rng.random((200, fields)) * rng.random((200, 1)), 1)  # many ties and weak fields
        mask = P.select_fields(contrast, rows, P.ACCURACY * fields // 15)
        for row, used in zip(contrast, mask, strict=True):
            assert np.flatnonzero(used).tolist() == _plain_selection(row, rows, P.ACCURACY * fields // 15)


def test_a_failed_launch_is_an_error(on_cpu):
    pairs = _pairs(_pan(np.random.default_rng(5), 120, 160, [(2, 1)]))
    P.run(pairs)  # buffers hold results of an earlier call
    ctypes.c_int.in_dll(on_cpu, "shim_fail_launch").value = 1
    with pytest.raises(RuntimeError, match="rc=-220"):
        P.run(pairs)
    assert P.run(pairs)["vectors"][0][:2] == (2.0, 1.0)


def test_buffers_move_with_the_device(on_cpu):
    pairs = _pairs(_pan(np.random.default_rng(5), 120, 160, [(2, 1)]))
    first = P.run(pairs)["vectors"]
    device = ctypes.c_int.in_dll(on_cpu, "shim_device")
    device.value = 1
    assert P.run(pairs)["vectors"] == first
    assert device.value == 1
    device.value = 0


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((120, 160, 3), np.uint8),
        np.zeros((120, 160), np.float32),
        np.zeros((60, 160), np.uint8),
        [[0] * 160] * 120,
    ],
)
def test_unusable_frames_are_rejected(frame):
    with pytest.raises(ValueError):
        P.run([(frame, frame)])


def test_frames_of_different_sizes_are_rejected():
    with pytest.raises(ValueError, match="same size"):
        P.run([(np.zeros((120, 160), np.uint8), np.zeros((160, 120), np.uint8))])


def test_no_pairs():
    assert P.run([])["vectors"] == []


@pytest.mark.parametrize("shape", [(276, 480), (1080, 1920), (2160, 3840)])
def test_batches_stay_within_what_one_launch_can_count(monkeypatch, shape):
    def huge_gpu():
        raise P._NoBackend("unknown memory: only the launch limit applies")

    monkeypatch.setattr(P, "_select_backend", huge_gpu)
    batch = P.calculate_optimal_batch_size(shape)
    geo = P.compute_geometry(shape[1], shape[0])
    assert batch >= 1
    assert batch * 2 * shape[0] * shape[1] < 2**31
    assert batch * geo["field_num"] * P._coarse_positions(geo) < 2**31


@pytest.mark.parametrize(("h", "w"), [(276, 480), (121, 163)])
def test_the_gpu_gives_exactly_the_cpu_result(cpu_lib, h, w):
    if not P.hip_available():
        pytest.skip("no usable GPU backend")
    rng = np.random.default_rng(11)
    frames = _pan(rng, h, w, rng.integers(-20, 21, (24, 2)))
    frames = [np.clip(f + rng.normal(0, 8, f.shape), 0, 255).astype(np.uint8) for f in frames]
    assert P.run(_pairs(frames))["vectors"] == P._process_chunk(_pairs(frames), cpu_lib)["vectors"]


def test_run_keeps_the_callers_device(monkeypatch):
    calls = []

    class Runtime:
        def hipGetDevice(self, out):
            out._obj.value = 3
            return 0

        def hipSetDevice(self, index):
            calls.append(index)
            return 0

    monkeypatch.setattr(P, "_load_runtime_lib", lambda _: (Runtime(), "hipMemGetInfo", "hipSetDevice"))
    with pytest.raises(RuntimeError), P._on_device("rocm", 1):
        raise RuntimeError
    assert calls == [1, 3]
