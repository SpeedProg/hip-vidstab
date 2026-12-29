"""Thread-safety regression test (needs a real GPU backend; skipped otherwise)."""

import concurrent.futures
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import hip_vidstab.pipeline as hij


def test_concurrent_runs_match_serial() -> None:
    """Concurrent run() calls must not corrupt each other.

    The kernel library keeps process-global device buffers on one shared
    stream; overlapping native calls used to silently exchange results.
    The pipeline serializes native calls under a process-wide lock, so
    concurrent runs must be bit-identical to serial runs.
    """
    if not hij.hip_available():
        pytest.skip("no usable GPU backend")
    rng = np.random.default_rng(7)
    base = (rng.random((120, 160)) * 255).astype(np.uint8)
    shifts = [(0, 0), (2, 0), (2, 1), (0, 1), (-1, 1), (-1, 0), (1, -1), (3, 0), (3, 2), (0, 0), (1, 1), (2, 2)]
    frames = [np.roll(np.roll(base, dx, axis=1), dy, axis=0) for dx, dy in shifts]
    pairs = [(frames[i], frames[i - 1]) for i in range(1, len(frames))]
    serial = hij.run(pairs)["vectors"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        parallel = list(executor.map(lambda _: hij.run(pairs)["vectors"], range(8)))
    for vectors in parallel:
        assert vectors == serial
