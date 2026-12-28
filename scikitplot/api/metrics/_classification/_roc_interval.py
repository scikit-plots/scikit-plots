# scikitplot/api/metrics/_classification/_roc_interval.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The interval of a ROC AUC and the band of its curve, for ``plot_roc(ci=...)``.

Notes
-----
**Developer notes.** The draws come from
:func:`~scikitplot.stats.bootstrap_interval`. ``scikitplot.stats`` is imported
on the first call, so ``import scikitplot.api`` takes as long as before.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..._utils.validation import _line_of_the_user

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    import matplotlib as mpl

#: The places on the x axis where a band is calculated. They are about a pixel
#: apart, so where the curve goes up in a step, its band does too.
BAND_X = np.arange(1001) / 1000

#: With fewer rows or groups than this in a class the ends are called rough.
FEW = 10

#: How many curves a warning names.
NAMED = 5


@dataclass(frozen=True, eq=False)
class RocInterval:
    """
    What the draws say about one curve.

    Attributes
    ----------
    low, high : numpy.ndarray of shape (1002,)
        The ends for the area, and then those for the curve at :data:`BAND_X`.
    n_left_out : int
        Number of draws in which a class was missing.
    smallest : int
        Number of rows, or of groups, in the smallest class of the curve.
    """

    low: np.ndarray
    high: np.ndarray
    n_left_out: int
    smallest: int


def _curve_of_draw(
    is_it: np.ndarray, score: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return the function that makes the area and the curve of a draw.

    Parameters
    ----------
    is_it : numpy.ndarray of shape (n_rows,) or (n_rows, n_columns)
        Zeros and ones: whether a row is of the class. A table is taken as one
        long column, as the micro-average does.
    score : numpy.ndarray of the same shape
        The score of each entry.

    Returns
    -------
    callable
        Gets how often each row is in the draw. Returns the area, and then the
        curve at :data:`BAND_X`. NaN if one of the two classes is missing.

    Notes
    -----
    **Developer notes.** The scores are sorted here, once, and not for each
    draw. Entries with the same score are one step of the curve: it goes up and
    to the right at once there, as in :func:`sklearn.metrics.roc_curve`. The area
    is a sum of whole numbers, which is rounded once.
    """
    is_it, columns = np.asarray(is_it, dtype=bool), score.size // len(score)
    order = np.argsort(score, axis=None, kind="stable")[::-1]
    row, positive = order // columns, is_it.ravel()[order]
    ends = np.append(np.flatnonzero(np.diff(score.ravel()[order])), order.size - 1)

    def curve(times: np.ndarray) -> np.ndarray:
        weight = times[row]
        true = np.append(0, np.cumsum(weight * positive)[ends])
        false = np.append(0, np.cumsum(weight * ~positive)[ends])
        if not true[-1] or not false[-1]:
            return np.full(BAND_X.size + 1, np.nan)
        doubled = np.sum(np.diff(false) * (true[1:] + true[:-1]))
        area = doubled / (2 * int(true[-1]) * int(false[-1]))
        return np.append(area, np.interp(BAND_X, false / false[-1], true / true[-1]))

    return curve


def _smallest_class(is_it: np.ndarray, groups: np.ndarray | None) -> int:
    """
    Count the rows with and without a class, and return the smaller number.

    Parameters
    ----------
    is_it : numpy.ndarray of shape (n_rows,) or (n_rows, n_columns)
        Zeros and ones: whether a row is of the class.
    groups : numpy.ndarray of shape (n_rows,) or None
        What each row belongs to. Groups are counted then, and not rows.

    Returns
    -------
    int
    """
    sides = (is_it.reshape(len(is_it), -1) == side for side in (1, 0))
    counts = []
    for side in sides:
        rows = np.flatnonzero(side.any(axis=1))
        counts.append(rows.size if groups is None else len(set(groups[rows])))
    return min(counts)


def roc_interval(
    y_true: np.ndarray,
    y_probas: np.ndarray,
    columns: Sequence[Any],
    *,
    ci: float,
    n_boot: int,
    seed: int,
    groups: Any,
) -> RocInterval:
    """
    Return the interval of the area and the band of one curve of ``plot_roc``.

    Parameters
    ----------
    y_true : numpy.ndarray of shape (n_rows, n_classes)
        Zeros and ones, a column for each class.
    y_probas : numpy.ndarray of shape (n_rows, n_classes)
        The scores.
    columns : sequence
        What belongs to the curve: ``[2]`` for class 2, ``[slice(None)]`` for the
        micro-average, ``[0, 1, 2]`` for the mean of three classes.
    ci, n_boot, seed, groups
        As in :func:`~scikitplot.stats.bootstrap_interval`.

    Returns
    -------
    RocInterval

    Raises
    ------
    TypeError, ValueError
        If an option is wrong, or a class is missing in every draw.

    Notes
    -----
    **Developer notes.** Rows are drawn inside of each class when every row has
    exactly one. A table with several ones in a row has no such classes.
    """
    from ....stats import bootstrap_interval  # noqa: PLC0415

    curves = [_curve_of_draw(y_true[:, c], y_probas[:, c]) for c in columns]
    one_each = bool(np.all(np.count_nonzero(y_true, axis=1) == 1))
    found = bootstrap_interval(
        lambda times: np.mean([curve(times) for curve in curves], axis=0),
        len(y_true),
        strata=np.argmax(y_true, axis=1) if one_each else None,
        groups=groups,
        ci=ci,
        n_boot=n_boot,
        seed=seed,
    )
    names = None if groups is None else np.asarray(groups)
    return RocInterval(
        low=found.low,
        high=found.high,
        n_left_out=found.n_left_out,
        smallest=min(_smallest_class(y_true[:, c], names) for c in columns),
    )


def area_text(area: float, digits: int, interval: RocInterval | None) -> str:
    """
    Return what the legend says after the name of a curve.

    Parameters
    ----------
    area : float
        The area under the curve.
    digits : int
        Number of digits.
    interval : RocInterval or None
        ``None`` without an interval.

    Returns
    -------
    str
        ``" (area = 0.84)"`` or ``": area 0.84 (0.71 to 0.95)"``.
    """
    if interval is None:
        return f" (area = {area:0>{digits}.{digits}f})"
    low, high = interval.low[0], interval.high[0]
    return f": area {area:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


def draw_band(ax: mpl.axes.Axes, interval: RocInterval | None, color: Any) -> None:
    """
    Draw the band of a curve, very pale: the bands of several curves overlap.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Where the curve is.
    interval : RocInterval or None
        ``None`` draws nothing.
    color : color
        The color of the curve.
    """
    if interval is not None:
        ax.fill_between(
            BAND_X,
            interval.low[1:],
            interval.high[1:],
            color=color,
            alpha=0.15,
            linewidth=0,
        )


def warn_about(
    intervals: Sequence[tuple[str, RocInterval]], *, n_boot: int, grouped: bool
) -> None:
    """
    Say where an interval looks better than it is.

    Parameters
    ----------
    intervals : sequence of (str, RocInterval)
        Each curve: its name in the legend, and its interval.
    n_boot : int
        Number of draws.
    grouped : bool
        Whether groups were drawn, and not rows.

    Warns
    -----
    UserWarning
        Once for each reason: a class has few rows, the interval has no width,
        or draws without a class were left out. It names the curves.
    """
    unit = "groups" if grouped else "rows"
    few, flat, lost = [], [], []
    for name, interval in intervals:
        if interval.smallest < FEW:
            few.append(f"{name} ({interval.smallest})")
        if interval.low[0] == interval.high[0]:
            flat.append(f"{name} ({interval.low[0]:.4g})")
        if interval.n_left_out:
            lost.append(f"{name} ({interval.n_left_out})")
    rough = (
        f"with fewer than {FEW} {unit} in a class the ends of the interval are rough. "
        f"{unit.capitalize()} in the smallest class:"
    )
    no_width = (
        "every draw gives the same area, so the interval has no width. That is a "
        "limit of drawing the same rows again, and the area is not certain:"
    )
    left_out = f"a class was missing in some of the {n_boot} draws. They are left out:"
    stacklevel = _line_of_the_user()
    for curves, reason in ((few, rough), (flat, no_width), (lost, left_out)):
        if curves:
            more = f" and {len(curves) - NAMED} more" if len(curves) > NAMED else ""
            warnings.warn(
                f"plot_roc: {reason} {', '.join(curves[:NAMED])}{more}.",
                UserWarning,
                stacklevel=stacklevel,
            )
