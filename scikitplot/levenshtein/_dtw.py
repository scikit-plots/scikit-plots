# scikitplot/levenshtein/_dtw.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Distances for rows of numbers that may stretch time (dynamic time warping).

``distance`` in :mod:`scikitplot.levenshtein` compares elements as symbols:
2.0 and 2.1 are as different as 2 and 9. The functions here compare by how far
the numbers are apart, and let one row run slower or faster than the other.

NumPy is imported at the first call, so that ``import scikitplot.levenshtein``
costs the same as without this module.
"""

from __future__ import annotations

import collections
import math
import operator
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "dtw_distance",
    "dtw_pairwise",
    "dtw_path",
]

#: Table cells that one call may compute: one pair of 10,000 points each.
_MAX_CELLS = 100_000_000

#: The step that led to a cell, in the order in which equal costs are decided.
_BOTH, _ONLY_A, _ONLY_B = 0, 1, 2


def _whole_number(value: Any, name: str, smallest: int) -> int | None:
    """Return ``value`` as an ``int`` of at least ``smallest``, or ``None``."""
    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise TypeError
        number = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be a whole number or None, not {value!r}",
        ) from None
    if number < smallest:
        raise ValueError(f"{name} must be at least {smallest}, not {number}")
    return number


def _as_row(value: Any, name: str) -> np.ndarray:
    """
    Check one row of numbers and return it as ``float64``, channels first.

    ``name`` is what an error calls the row, such as ``"series[3]"``. A row
    with one value at each moment has one channel.
    """
    import numpy as np  # noqa: PLC0415

    if np.ma.is_masked(value):
        where = np.argwhere(np.ma.getmaskarray(value))[0]
        raise ValueError(f"{name}{where.tolist()} is masked; fill or drop it first")
    try:
        row = np.asarray(value)
    except ValueError as exc:
        raise ValueError(f"{name} is not a row of numbers: {exc}") from exc
    if row.dtype.kind not in "biuf":
        raise TypeError(
            f"{name} must hold real numbers, not {row.dtype}. "
            "distance() compares text and other symbols.",
        )
    if row.ndim not in (1, 2):
        raise ValueError(
            f"{name} must have the shape (length,) or (length, channels), "
            f"not {row.shape}",
        )
    if row.size == 0:
        raise ValueError(f"{name} is empty: its shape is {row.shape}")
    with np.errstate(over="ignore"):  # a longdouble can be too large; see below
        row = row.astype(np.float64)
    finite = np.isfinite(row)
    if not finite.all():
        where = np.argwhere(~finite)[0]
        raise ValueError(
            f"{name}{where.tolist()} is {row[tuple(where)]}; fill or drop it first",
        )
    return np.ascontiguousarray(row.reshape(len(row), -1).T)


def _check_channels(
    left: np.ndarray, right: np.ndarray, names: tuple[str, str]
) -> None:
    """Raise unless both rows have the same number of values at each moment."""
    if len(left) != len(right):
        raise ValueError(
            f"{names[0]} has {len(left)} channel(s) and {names[1]} has {len(right)}; "
            "both need the same number",
        )


def _check_window(window: Any, difference: int) -> int | None:
    """Return the checked window; ``difference`` is the smallest that works."""
    window = _whole_number(window, "window", 0)
    if window is not None and window < difference:
        raise ValueError(
            f"window={window} is too small: the lengths differ by {difference}, "
            f"so the last points cannot meet. The smallest window that works is "
            f"{difference}",
        )
    return window


def _cells(n: int, m: int, window: int | None) -> int:
    """Return how many cells of an ``n`` x ``m`` table the window leaves."""
    if window is None:
        return n * m
    # The window cuts off a triangle of cells in two corners.
    cut = (max(0, side - window - 1) for side in (n, m))
    return n * m - sum(side * (side + 1) // 2 for side in cut)


def _check_cells(cells: int, max_cells: Any) -> None:
    """Raise when a call would compute more than ``max_cells`` cells."""
    limit = _whole_number(max_cells, "max_cells", 1)
    if limit is not None and cells > limit:
        raise ValueError(
            f"this needs {cells:,} table cells, more than max_cells={limit:,}. "
            "Use a smaller window or shorter rows, or raise max_cells "
            "(None: no limit)",
        )


def _warp(
    a: np.ndarray,
    b: np.ndarray,
    window: int | None,
    steps: list[tuple[int, np.ndarray]] | None = None,
) -> float:
    """
    Return the distance of two rows from :func:`_as_row`.

    ``steps`` gets one ``(first, step)`` for each diagonal of the table: the
    step that led to each of its cells, beginning with row ``first``.

    Notes
    -----
    **Developer note.** Cells with the same ``i + j`` do not need each other,
    so NumPy computes such a diagonal in one go, and only the last two are
    kept. They are indexed by ``i``, whose range moves by one cell at most from
    one diagonal to the next: infinity on both sides is enough, and nothing has
    to be cleared.
    """
    import numpy as np  # noqa: PLC0415

    n, m = a.shape[1], b.shape[1]
    if window is None:
        window = max(n, m)
    b = b[:, ::-1]  # along a diagonal, j falls while i grows
    before, last, now = (np.full(n + 2, np.inf) for _ in range(3))
    before[0] = 0.0
    with np.errstate(over="ignore"):
        for total in range(2, n + m + 1):
            low = max(1, total - m, (total - window + 1) // 2)
            high = min(n, total - 1, (total + window) // 2)
            both = before[low - 1 : high]
            only_a = last[low - 1 : high]
            only_b = last[low : high + 1]
            best = np.minimum(np.minimum(both, only_a), only_b)
            if steps is not None:
                step = np.where(only_a == best, _ONLY_A, _ONLY_B)
                step[both == best] = _BOTH
                steps.append((low, step.astype(np.uint8)))
            shift = m - total
            gap = a[:, low - 1 : high] - b[:, shift + low : shift + high + 1]
            now[low : high + 1] = best + (gap * gap).sum(axis=0)
            now[low - 1] = now[high + 1] = np.inf
            before, last, now = last, now, before
    squares = float(last[n])
    if math.isinf(squares):
        raise OverflowError(
            "the squared differences are too large for float64; divide the "
            "rows by a common number first",
        )
    return math.sqrt(squares)


def _pair(
    a: Any,
    b: Any,
    window: Any,
    max_cells: Any,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Check the arguments of a function that compares two rows."""
    left, right = _as_row(a, "a"), _as_row(b, "b")
    _check_channels(left, right, ("a", "b"))
    n, m = left.shape[1], right.shape[1]
    window = _check_window(window, abs(n - m))
    _check_cells(_cells(n, m, window), max_cells)
    return left, right, window


def dtw_distance(
    a: Any,
    b: Any,
    *,
    window: int | None = None,
    max_cells: int | None = _MAX_CELLS,
) -> float:
    r"""
    Return the dynamic time warping distance of two rows of numbers.

    Each point of one row is compared with one or more points of the other, in
    order, so that a curve and the same curve a little later are close.

    Parameters
    ----------
    a, b : array-like of shape (length,) or (length, channels)
        Two rows of real numbers. The lengths may differ. With several values
        at each moment, both need the same number of channels.
    window : int, optional
        How many positions a point may be away from the one it is compared
        with. ``None`` (default) sets no bound. ``0`` compares point by point.
        It has to be at least the difference of the two lengths.
    max_cells : int or None, optional
        The most table cells to compute, 100 million by default, which is one
        pair of 10,000 points each. ``None`` sets no limit.

    Returns
    -------
    float
        The distance, in the unit of the rows.

    Raises
    ------
    TypeError
        If a row does not hold real numbers, or an option no whole number.
    ValueError
        If a row is empty or holds NaN, infinity or a masked value, if the
        channels differ, ``window`` is too small or ``max_cells`` is exceeded.
    OverflowError
        If the squared differences are too large for ``float64``.

    See Also
    --------
    dtw_path : Also say which point was compared with which.
    dtw_pairwise : All distances of a list of rows.
    distance : Compare text, or numbers as symbols.

    Notes
    -----
    The distance is the smallest value, over all paths :math:`P`, of

    .. math::

        \sqrt{\sum_{(i, j) \in P} \sum_c (a_{i,c} - b_{j,c})^2}

    A path begins at the first points, ends at the last ones, and goes on by
    one point in ``a``, in ``b`` or in both [1]_. Other programs leave out the
    root, add up absolute differences, or divide by the length of the path;
    their numbers are different ones.

    **User notes**

    - With ``window=0`` and equal lengths this is the Euclidean distance.
    - A window is not only faster. Without one, a single point can be compared
      with half of the other row.
    - The result depends on the unit and the level of the rows. To compare
      shapes, bring each row to mean 0 and standard deviation 1 first. That is
      never done silently.
    - It is **not a metric**. The direct way can be longer than the way through
      a third row, and different rows can have distance 0, such as ``[1, 2]``
      and ``[1, 1, 2]``. Do not use it with a search tree that needs a metric,
      such as a ball tree.
    - Differences below about 1e-154 lose digits, and below about 1e-162 they
      count as 0, because their squares are too small for ``float64``. Multiply
      such rows by a common number first.

    **Developer note.** Time grows with the number of cells, memory only with
    the length of ``a``.

    References
    ----------
    .. [1] H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization
       for spoken word recognition", IEEE Transactions on Acoustics, Speech,
       and Signal Processing, 26(1), 1978, :doi:`10.1109/TASSP.1978.1163055`.

    Examples
    --------
    >>> from scikitplot.levenshtein import dtw_distance
    >>> dtw_distance([0, 0, 1, 2, 1, 0], [0, 1, 2, 1, 0, 0])
    0.0
    >>> dtw_distance([0, 0, 1, 2, 1, 0], [0, 1, 2, 1, 0, 0], window=0)
    2.0
    >>> dtw_distance([1, 2, 3], [1, 2, 3, 5])
    2.0
    """
    return _warp(*_pair(a, b, window, max_cells))


def dtw_path(
    a: Any,
    b: Any,
    *,
    window: int | None = None,
    max_cells: int | None = _MAX_CELLS,
) -> tuple[float, np.ndarray]:
    """
    Return the time warping distance and which point was compared with which.

    Parameters
    ----------
    a, b, window, max_cells
        As in :func:`dtw_distance`.

    Returns
    -------
    distance : float
        The same number as from :func:`dtw_distance`.
    path : numpy.ndarray of shape (steps, 2)
        Pairs of positions ``(i, j)``: ``a[i]`` was compared with ``b[j]``.
        The first is ``(0, 0)``, the last one is that of the two last points.

    Raises
    ------
    TypeError, ValueError, OverflowError
        As in :func:`dtw_distance`.

    See Also
    --------
    dtw_distance : The distance alone, with much less memory.

    Notes
    -----
    **User note.** Several paths can cost the same. Seen from the end, the
    choice is then always: one point back in both rows, else in ``a``, else in
    ``b``. So the same input gives the same path. Because of this order, the
    path of ``(b, a)`` is not always the mirrored path of ``(a, b)``.

    **Developer note.** One byte is kept for each table cell, so ``max_cells``
    is also the bound of the memory, in bytes.

    Examples
    --------
    >>> from scikitplot.levenshtein import dtw_path
    >>> distance, path = dtw_path([1, 2, 3], [1, 1, 2, 3])
    >>> distance
    0.0
    >>> path.tolist()
    [[0, 0], [0, 1], [1, 2], [2, 3]]
    """
    import numpy as np  # noqa: PLC0415

    left, right, window = _pair(a, b, window, max_cells)
    steps: list[tuple[int, np.ndarray]] = []
    value = _warp(left, right, window, steps)
    i, j = left.shape[1], right.shape[1]
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        first, step = steps[i + j - 2]
        taken = int(step[i - first])
        i -= taken != _ONLY_B
        j -= taken != _ONLY_A
    return value, np.array(path[::-1], dtype=np.intp)


def dtw_pairwise(
    series: Iterable[Any],
    other: Iterable[Any] | None = None,
    *,
    window: int | None = None,
    max_cells: int | None = _MAX_CELLS,
) -> np.ndarray:
    """
    Return the table of all time warping distances between rows of numbers.

    Parameters
    ----------
    series : iterable of array-like
        The rows, each as in :func:`dtw_distance`. Their lengths may differ. A
        two-dimensional array is a list of rows with one channel.
    other : iterable of array-like, optional
        A second list. Without it, ``series`` is compared with itself.
    window : int, optional
        As in :func:`dtw_distance`, for every pair.
    max_cells : int or None, optional
        The most table cells to compute **for all pairs together**, 100 million
        by default, which is about 140 rows of 100 points against each other.
        ``None`` sets no limit.

    Returns
    -------
    numpy.ndarray of shape (len(series), len(other))
        The distance of ``series[i]`` and ``other[j]`` at ``[i, j]``. Without
        ``other`` the table is symmetric, with zeros on its diagonal.

    Raises
    ------
    TypeError, ValueError, OverflowError
        As in :func:`dtw_distance`. The message names the row, such as
        ``series[3]``. All rows are checked before the first distance.

    See Also
    --------
    dtw_distance : The distance of one pair, and what it means.

    Notes
    -----
    **User note.** Methods that take a table of distances can use this one, if
    they do not need a metric, such as ``metric="precomputed"`` of a brute
    force nearest neighbours search.

    Examples
    --------
    >>> from scikitplot.levenshtein import dtw_pairwise
    >>> dtw_pairwise([[0, 1, 2], [0, 0, 1, 2], [0, 1, 5]]).tolist()
    [[0.0, 0.0, 3.0], [0.0, 0.0, 3.0], [3.0, 3.0, 0.0]]
    >>> dtw_pairwise([[0, 1, 2]], [[0, 1, 5], [0, 1, 2]]).tolist()
    [[3.0, 0.0]]
    """
    import numpy as np  # noqa: PLC0415

    rows = [_as_row(row, f"series[{i}]") for i, row in enumerate(series)]
    alone = other is None
    columns = (
        rows if alone else [_as_row(row, f"other[{j}]") for j, row in enumerate(other)]
    )
    table = np.zeros((len(rows), len(columns)))
    if table.size == 0:
        return table
    for i, row in enumerate(rows):
        _check_channels(rows[0], row, ("series[0]", f"series[{i}]"))
    if not alone:
        for j, row in enumerate(columns):
            _check_channels(rows[0], row, ("series[0]", f"other[{j}]"))

    # Rows of the same length cost the same, so the price of the whole table is
    # known before the first pair, also for very many rows.
    down = collections.Counter(row.shape[1] for row in rows)
    across = collections.Counter(row.shape[1] for row in columns)
    window = _check_window(
        window,
        max(max(down) - min(across), max(across) - min(down)),
    )
    cells = sum(
        down[n] * across[m] * _cells(n, m, window) for n in down for m in across
    )
    if alone:  # each pair once, and no row with itself
        cells -= sum(down[n] * _cells(n, n, window) for n in down)
        cells //= 2
    _check_cells(cells, max_cells)

    for i, row in enumerate(rows):
        for j in range(i + 1 if alone else 0, len(columns)):
            table[i, j] = _warp(row, columns[j], window)
            if alone:
                table[j, i] = table[i, j]
    return table
