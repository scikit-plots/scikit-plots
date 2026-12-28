# scikitplot/levenshtein/tests/test__dtw.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the distances for rows of numbers (dynamic time warping)."""

from __future__ import annotations

import functools
import math
import subprocess
import sys
import textwrap
import tracemalloc

import numpy as np
import pytest

from .. import _dtw, distance, dtw_distance, dtw_pairwise, dtw_path


def reference(a, b, window=None) -> float:
    """The definition, written down as a recursion: slow and obvious."""
    a = np.asarray(a, dtype=float).reshape(len(a), -1)
    b = np.asarray(b, dtype=float).reshape(len(b), -1)

    @functools.lru_cache(maxsize=None)
    def cost(i, j):
        if i < 0 or j < 0 or (window is not None and abs(i - j) > window):
            return math.inf
        here = float(sum((x - y) ** 2 for x, y in zip(a[i], b[j])))
        if i == j == 0:
            return here
        return here + min(cost(i - 1, j - 1), cost(i - 1, j), cost(i, j - 1))

    return math.sqrt(cost(len(a) - 1, len(b) - 1))


def random_cases(count: int, channels: int | None = None):
    """Pairs with up to 8 points; whole numbers, so that many paths tie."""
    rng = np.random.default_rng(20261228)
    for index in range(count):
        n, m = (int(size) for size in rng.integers(1, 9, 2))
        shapes = [(n,), (m,)] if channels is None else [(n, channels), (m, channels)]
        a, b = (rng.integers(-3, 4, shape).astype(float) for shape in shapes)
        if index % 2:
            a, b = a + rng.normal(size=a.shape), b + rng.normal(size=b.shape)
        window = None if index % 3 == 0 else int(rng.integers(abs(n - m), 9))
        yield a, b, window


CASES = [*random_cases(500), *random_cases(100, channels=3)]


def curves():
    """A sine, the same sine a little later, and another curve."""
    t = np.linspace(0, 6.28, 60)
    return np.sin(t), np.sin(t - 0.6), np.cos(2 * t)


# -- the distance ------------------------------------------------------------


def test_equal_to_the_recursion_on_random_pairs() -> None:
    for a, b, window in CASES:
        expected = reference(a, b, window)
        assert dtw_distance(a, b, window=window) == pytest.approx(expected, abs=1e-12)


def test_a_shifted_curve_is_closer_than_another_curve() -> None:
    curve, shifted, other = curves()
    assert round(dtw_distance(curve, shifted), 2) == 1.26
    assert round(dtw_distance(curve, other), 2) == 3.98


def test_window_zero_is_the_euclidean_distance() -> None:
    curve, shifted, _ = curves()
    expected = np.linalg.norm(curve - shifted)
    assert dtw_distance(curve, shifted, window=0) == pytest.approx(expected)


def test_a_window_as_long_as_the_row_changes_nothing() -> None:
    for a, b, _ in CASES[:100]:
        longest = max(len(a), len(b))
        assert dtw_distance(a, b, window=longest) == dtw_distance(a, b)


def test_a_larger_window_is_never_farther() -> None:
    a, b = np.random.default_rng(3).normal(size=(2, 30))
    values = [dtw_distance(a, b, window=window) for window in range(31)]
    assert values == sorted(values, reverse=True)
    assert values[0] > values[-1]


def test_the_order_of_the_two_rows_does_not_matter() -> None:
    for a, b, window in CASES:
        assert dtw_distance(a, b, window=window) == dtw_distance(b, a, window=window)


def test_it_is_no_metric() -> None:
    a, b, c = [0], [1, 2], [2, 3, 3]
    assert dtw_distance(a, c) > dtw_distance(a, b) + dtw_distance(b, c)
    assert dtw_distance([1, 2], [1, 1, 2]) == 0.0


def test_one_channel_is_the_same_with_and_without_its_axis() -> None:
    curve, shifted, _ = curves()
    assert dtw_distance(curve[:, None], shifted) == dtw_distance(curve, shifted)


@pytest.mark.parametrize("dtype", ["bool", "int8", "uint8", "float16", "float32"])
def test_small_number_types_do_not_wrap_around(dtype) -> None:
    a = np.array([0, 1, 1, 0]).astype(dtype)
    b = np.array([1, 1, 0, 1]).astype(dtype)
    assert dtw_distance(a, b) == reference(a.astype(float), b.astype(float))
    if dtype != "bool":
        assert dtw_distance(a * 0, a * 0 + 100) == 200.0


def test_the_rows_of_the_caller_stay_as_they_are() -> None:
    a, b = np.arange(5.0), np.arange(7.0)
    a.flags.writeable = b.flags.writeable = False
    dtw_path(a, b)
    dtw_pairwise([a, b])


# -- the path ----------------------------------------------------------------


def test_the_path_is_a_path_and_costs_the_distance() -> None:
    for a, b, window in CASES:
        value, path = dtw_path(a, b, window=window)
        assert value == dtw_distance(a, b, window=window)
        assert path[0].tolist() == [0, 0]
        assert path[-1].tolist() == [len(a) - 1, len(b) - 1]
        steps = {tuple(step) for step in np.diff(path, axis=0).tolist()}
        assert steps <= {(1, 1), (1, 0), (0, 1)}
        if window is not None:
            assert np.abs(path[:, 0] - path[:, 1]).max() <= window
        cost = ((a[path[:, 0]] - b[path[:, 1]]) ** 2).sum()
        assert math.sqrt(cost) == pytest.approx(value, abs=1e-12)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        # All ways cost 0: both together first, seen from the end.
        ([0, 0], [0, 0], [[0, 0], [1, 1]]),
        ([0, 0, 0], [0, 0], [[0, 0], [1, 0], [2, 1]]),
        ([0, 0], [0, 0, 0], [[0, 0], [0, 1], [1, 2]]),
        # From the last points, one back in both costs 2, and one back in a
        # alone or in b alone costs 1: a goes first, to (1, 2).
        ([0, 1, 0], [1, 0, 1], [[0, 0], [0, 1], [1, 2], [2, 2]]),
    ],
)
def test_equal_costs_have_a_fixed_order(a, b, expected) -> None:
    assert dtw_path(a, b)[1].tolist() == expected


def test_the_path_can_be_used_as_an_index() -> None:
    _, path = dtw_path([5.0], [5.0, 6.0])
    assert path.dtype == np.intp
    assert path.shape == (2, 2)


# -- the table ---------------------------------------------------------------


def test_the_table_holds_the_distance_of_each_pair() -> None:
    rng = np.random.default_rng(5)
    rows = [rng.normal(size=size) for size in (4, 6, 5, 6)]
    others = [rng.normal(size=size) for size in (5, 7)]
    square = dtw_pairwise(rows, window=2)
    assert square.shape == (4, 4)
    assert (square == square.T).all()
    assert (np.diag(square) == 0).all()
    for i in range(4):
        for j in range(i):
            assert square[i, j] == dtw_distance(rows[i], rows[j], window=2)
    table = dtw_pairwise(rows, others, window=3)
    assert table.tolist() == [
        [dtw_distance(row, other, window=3) for other in others] for row in rows
    ]


def test_the_table_uses_the_window() -> None:
    curve, shifted, _ = curves()
    narrow = dtw_distance(curve, shifted, window=1)
    assert narrow > dtw_distance(curve, shifted)
    assert dtw_pairwise([curve, shifted], window=1)[0, 1] == narrow
    assert dtw_pairwise([curve], [shifted], window=1)[0, 0] == narrow


def test_the_table_takes_arrays_and_iterators() -> None:
    block = np.random.default_rng(6).normal(size=(3, 5, 2))
    expected = dtw_distance(block[0], block[2])
    assert dtw_pairwise(block)[0, 2] == expected
    assert dtw_pairwise(iter(block), iter(block))[2, 0] == expected


def test_a_table_without_rows_is_empty() -> None:
    assert dtw_pairwise([]).shape == (0, 0)
    assert dtw_pairwise([[1, 2]], []).shape == (1, 0)
    assert dtw_pairwise([], [[1, 2]]).shape == (0, 1)


# -- what is refused ---------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "error", "message"),
    [
        ([1.0, float("nan")], ValueError, r"\[1\] is nan"),
        ([1.0, 2.0, float("-inf")], ValueError, r"\[2\] is -inf"),
        ([[1.0, 2.0], [3.0, float("nan")]], ValueError, r"\[1, 1\] is nan"),
        ([], ValueError, "is empty"),
        (np.empty((3, 0)), ValueError, "is empty"),
        (3.0, ValueError, "must have the shape"),
        (np.zeros((2, 2, 2)), ValueError, "must have the shape"),
        ("abc", TypeError, r"distance\(\) compares text"),
        ([1, None], TypeError, "must hold real numbers"),
        ([1 + 2j], TypeError, "must hold real numbers"),
        (np.array(["2026-12-28"], dtype="M8[D]"), TypeError, "must hold real numbers"),
        (np.ma.array([1, 2], mask=[False, True]), ValueError, r"\[1\] is masked"),
    ],
)
def test_a_bad_row_is_named(bad, error, message) -> None:
    good = [1.0, 2.0]
    with pytest.raises(error, match="^a.*" + message):
        dtw_distance(bad, good)
    with pytest.raises(error, match="^b.*" + message):
        dtw_path(good, bad)
    with pytest.raises(error, match=r"^series\[1\].*" + message):
        dtw_pairwise([good, bad])
    with pytest.raises(error, match=r"^other\[0\].*" + message):
        dtw_pairwise([good], [bad])


def test_a_ragged_row_is_refused() -> None:
    with pytest.raises((TypeError, ValueError), match="^a "):
        dtw_distance([[1, 2], [3]], [1, 2])


def test_two_empty_rows_are_an_error_too() -> None:
    with pytest.raises(ValueError, match="a is empty"):
        dtw_distance([], [])


def test_different_channels_are_refused() -> None:
    two, three = np.zeros((4, 2)), np.zeros((4, 3))
    with pytest.raises(ValueError, match=r"a has 2 channel\(s\) and b has 3"):
        dtw_distance(two, three)
    with pytest.raises(ValueError, match=r"series\[1\] has 3"):
        dtw_pairwise([two, three])
    with pytest.raises(ValueError, match=r"other\[0\] has 3"):
        dtw_pairwise([two], [three])


def test_a_window_that_is_too_small_names_the_smallest_that_works() -> None:
    a, b = np.arange(3.0), np.arange(8.0)
    with pytest.raises(ValueError, match="smallest window that works is 5"):
        dtw_distance(a, b, window=4)
    assert dtw_distance(a, b, window=5) == pytest.approx(reference(a, b, 5))
    for rows in (([a, b],), ([a, a], [a, b]), ([b], [a])):
        with pytest.raises(ValueError, match="smallest window that works is 5"):
            dtw_pairwise(*rows, window=4)
        dtw_pairwise(*rows, window=5)


@pytest.mark.parametrize("name", ["window", "max_cells"])
@pytest.mark.parametrize("bad", [1.5, "2", True, float("nan")])
def test_options_must_be_whole_numbers(name, bad) -> None:
    with pytest.raises(TypeError, match=f"{name} must be a whole number or None"):
        dtw_distance([1, 2], [1, 2], **{name: bad})


def test_options_have_a_smallest_value() -> None:
    with pytest.raises(ValueError, match="window must be at least 0"):
        dtw_distance([1], [1], window=-1)
    with pytest.raises(ValueError, match="max_cells must be at least 1"):
        dtw_distance([1], [1], max_cells=0)
    assert dtw_distance([1, 2], [1, 2], window=np.int64(1)) == 0.0


def test_a_sum_that_is_too_large_is_an_error_and_no_infinity() -> None:
    for call in (dtw_distance, dtw_path):
        with pytest.raises(OverflowError, match="too large for float64"):
            call([1e200, 0.0], [-1e200, 0.0])
    assert dtw_distance([1e150], [0.0]) == pytest.approx(1e150)


def test_very_small_differences_count_as_zero_as_the_docs_say() -> None:
    assert dtw_distance([1e-154], [3e-154]) == pytest.approx(2e-154, rel=1e-12, abs=0.0)
    small = np.array([1e-170, 2e-170])
    assert dtw_distance(small[:1], small[1:]) == 0.0
    assert dtw_distance(small[:1] * 1e170, small[1:] * 1e170) == pytest.approx(1.0)
    assert "1e-162" in dtw_distance.__doc__


# -- the limit ---------------------------------------------------------------


def test_the_limit_counts_the_cells_of_the_window() -> None:
    for n in range(1, 9):
        for m in range(1, 9):
            for window in [None, *range(abs(n - m), 10)]:
                wide = 99 if window is None else window
                cells = sum(abs(i - j) <= wide for i in range(n) for j in range(m))
                a, b = np.zeros(n), np.zeros(m)
                dtw_distance(a, b, window=window, max_cells=cells)
                if cells > 1:
                    with pytest.raises(ValueError, match=f"this needs {cells} "):
                        dtw_distance(a, b, window=window, max_cells=cells - 1)


def test_the_limit_of_a_table_counts_each_pair_once() -> None:
    rows = [np.zeros(size) for size in (2, 3, 3)]
    dtw_pairwise(rows, max_cells=6 + 6 + 9)
    with pytest.raises(ValueError, match="this needs 21 "):
        dtw_pairwise(rows, max_cells=20)
    dtw_pairwise(rows, rows, max_cells=8 * 8)
    with pytest.raises(ValueError, match="this needs 64 "):
        dtw_pairwise(rows, rows, max_cells=63)


def test_a_long_pair_stops_at_once_and_a_window_helps() -> None:
    a = np.zeros(20_000)
    for call in (dtw_distance, dtw_path):
        with pytest.raises(ValueError, match="400,000,000 table cells"):
            call(a, a)
    assert dtw_distance(a, a + 1, window=1) == pytest.approx(math.sqrt(20_000))


def test_none_is_no_limit(monkeypatch) -> None:
    monkeypatch.setattr(_dtw, "_warp", lambda *args: 7.0)
    a = np.zeros(20_000)
    assert dtw_distance(a, a, max_cells=None) == 7.0


def test_the_distance_does_not_keep_the_table() -> None:
    a, b = np.random.default_rng(8).normal(size=(2, 1500))
    dtw_distance(a[:5], b[:5])
    tracemalloc.start()
    try:
        dtw_distance(a, b)
        _, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert most < 1500 * 1500 / 4  # bytes: a quarter of one byte for each cell


# -- beside the text functions -----------------------------------------------


def test_distance_still_compares_numbers_as_symbols() -> None:
    assert distance([1.0, 2.0], [1.0, 2.1]) == 1
    assert dtw_distance([1.0, 2.0], [1.0, 2.1]) == pytest.approx(0.1)


def test_the_import_does_not_load_numpy() -> None:
    source = textwrap.dedent(
        """
        import sys
        import scikitplot
        before = "numpy" in sys.modules
        import scikitplot.levenshtein
        assert ("numpy" in sys.modules) == before
        """
    )
    path = [entry for entry in sys.path if entry]
    done = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path[:0] = {path!r}\n{source}"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
