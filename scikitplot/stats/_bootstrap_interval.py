# scikitplot/stats/_bootstrap_interval.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
How far a number, or a curve, moves when the rows are drawn again.

A score from 40 rows is one of many that such rows can give. Drawing the rows
again, with some of them twice and some not at all, shows how far it moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from ._model_comparison import _column

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import ArrayLike

__all__ = [
    "bootstrap_interval",
]


# Compared by identity, as the results in _model_comparison.py.
@dataclass(frozen=True, eq=False)
class BootstrapIntervalResult:
    """Result of :py:func:`~.bootstrap_interval`, which describes the fields."""

    low: float | np.ndarray
    high: float | np.ndarray
    n_left_out: int


def _check_whole(value: int, name: str, least: int) -> None:
    """
    Raise when an option is not a whole number that is large enough.

    Parameters
    ----------
    value : int
        The option as the caller gave it.
    name : str
        Its name, for the message.
    least : int
        The smallest number that is allowed.

    Raises
    ------
    TypeError
        If it is not a whole number (``bool`` included).
    ValueError
        If it is too small.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < least:
        raise ValueError(f"{name} must be at least {least}, got {value}.")


def _codes(values: ArrayLike | None, name: str, n_rows: int) -> np.ndarray:
    """
    Return a number from 0 for each row: the same for rows with the same value.

    Parameters
    ----------
    values : array-like of shape (n_rows,) or None
        Names or numbers. ``None`` gives every row a number of its own.
    name : str
        Name of the argument, for the messages.
    n_rows : int
        Number of rows.

    Returns
    -------
    numpy.ndarray of shape (n_rows,)
        Whole numbers in the order in which the values appear.

    Raises
    ------
    ValueError
        If there is not one value for each row, or one is missing.
    """
    if values is None:
        return np.arange(n_rows)
    # Not at the top: importing pandas costs more than importing this package.
    from pandas import factorize  # noqa: PLC0415

    column = _column(values, name, "Pass one value per row.")
    if column.size != n_rows:
        raise ValueError(f"{name} has {column.size} values for {n_rows} rows.")
    return factorize(column)[0]


def _draws(
    unit: np.ndarray, stratum: np.ndarray, n_boot: int, seed: int
) -> Iterator[np.ndarray]:
    """
    Yield how often each row is in each draw.

    Parameters
    ----------
    unit : numpy.ndarray of shape (n_rows,)
        The unit that each row belongs to, counted from 0. All rows of a unit
        are drawn together.
    stratum : numpy.ndarray of shape (n_rows,)
        The stratum of each row. The rows of a unit have the same one.
    n_boot : int
        Number of draws.
    seed : int
        Seed of the draws.

    Yields
    ------
    numpy.ndarray of int of shape (n_rows,)
        0 for a row that is not in the draw, 2 for one that is in it twice.
    """
    generator = np.random.default_rng(seed)
    stratum_of_unit = np.empty(unit.max() + 1, dtype=np.intp)
    stratum_of_unit[unit] = stratum
    # In this order the units of a stratum stand side by side. So a place is the
    # start of its stratum and a random step that stays inside of it.
    order = np.argsort(stratum_of_unit, kind="stable")
    _, start, size = np.unique(
        stratum_of_unit[order], return_index=True, return_counts=True
    )
    start, size = np.repeat(start, size), np.repeat(size, size)
    for _ in range(n_boot):
        drawn = order[start + generator.integers(size)]
        yield np.bincount(drawn, minlength=order.size)[unit]


def bootstrap_interval(
    statistic: Callable[[np.ndarray], ArrayLike],
    n_rows: int,
    *,
    strata: ArrayLike | None = None,
    groups: ArrayLike | None = None,
    ci: float = 0.95,
    n_boot: int = 1000,
    seed: int = 0,
) -> BootstrapIntervalResult:
    """
    Return the interval of a number, or the band of a curve, from drawn rows.

    The rows are drawn again `n_boot` times, each time as many as there are.
    `statistic` is calculated for each draw, and the interval holds the middle
    part of its values. A row is drawn as a whole, so its label and its score
    stay together.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    statistic : callable
        Gets an array of shape ``(n_rows,)`` that says how often each row is in
        the draw, and returns a number or an array that always has the same
        shape. A metric of scikit-learn takes the array as ``sample_weight``.
        NaN means that there is no value for this draw, such as when a class is
        missing in it.
    n_rows : int
        Number of rows.
    strata : array-like of shape (n_rows,), optional, default=None
        Mostly the class of each row. The rows are then drawn inside of each
        class, so that each one keeps its size and none is ever missing.
    groups : array-like of shape (n_rows,), optional, default=None
        What each row belongs to, such as the patient of a photo or the document
        of a question. Whole groups are drawn then. They are drawn inside of
        the `strata` if no group has rows of two of them, else from all groups.
    ci : float, optional, default=0.95
        Level of the interval, between 0 and 1.
    n_boot : int, optional, default=1000
        Number of draws.
    seed : int, optional, default=0
        Seed of the draws. The same seed gives the same interval.

    Returns
    -------
    BootstrapIntervalResult
        With these attributes:

        low, high : float or numpy.ndarray
            The ends of the interval, in the shape that `statistic` returns.
        n_left_out : int
            Number of draws without a value. They are left out, and nothing is
            put in their place.

    Raises
    ------
    TypeError
        If `n_rows`, `n_boot` or `seed` is not an int, or `ci` not a number.
    ValueError
        If one of them is out of range, if `strata` or `groups` has not one value
        for each row, or if no draw has a value.

    See Also
    --------
    delong_test : Whether two models differ in ROC AUC. Two intervals that
        overlap do not answer that.
    :py:func:`scipy.stats.bootstrap` : More kinds of intervals, without groups.

    Notes
    -----
    **User notes.** The interval knows chance only. Rows that do not look like
    the real world give a narrow interval around a wrong number.

    Rows that belong together make the interval too narrow when they are drawn
    one by one: ten photos of a patient are not ten patients. Use `groups`.

    For a curve, the band holds at each point for itself. The whole curve lies
    inside of it less often.

    With few rows the ends are rough. If every draw gives the same value, as with
    a model that makes no mistake, the interval has no width. That is a limit of
    the method and no proof.

    **Developer notes.** This is the percentile bootstrap [1]_. A draw is an array
    of counts, not of rows: scores are sorted once and not once for each draw,
    and every metric that knows weights can be used as it is. The draws depend on
    `seed`, `n_rows`, `strata` and `groups` alone, so two curves of the same rows
    get the same ones.

    References
    ----------
    .. [1] Efron, B. and Tibshirani, R. J. (1993). An Introduction to the
       Bootstrap. Chapman & Hall, New York.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.metrics import roc_auc_score
    >>> from scikitplot.stats import bootstrap_interval
    >>> rng = np.random.default_rng(0)
    >>> y_true = np.repeat([0, 1], 20)
    >>> y_score = y_true + rng.normal(size=40)
    >>> def area(times):
    ...     return roc_auc_score(y_true, y_score, sample_weight=times)
    >>> result = bootstrap_interval(area, 40, strata=y_true)
    >>> bool(result.low < roc_auc_score(y_true, y_score) < result.high)
    True
    """
    _check_whole(n_rows, "n_rows", 1)
    _check_whole(n_boot, "n_boot", 1)
    _check_whole(seed, "seed", 0)
    if isinstance(ci, bool) or not isinstance(ci, Real):
        raise TypeError(f"ci must be a number, got {type(ci).__name__}.")
    if not 0 < ci < 1:
        raise ValueError(f"ci must be between 0 and 1, such as 0.95, got {ci}.")
    unit = _codes(groups, "groups", n_rows)
    stratum = np.zeros(n_rows, dtype=np.intp)
    if strata is not None:
        found = _codes(strata, "strata", n_rows)
        pairs = np.unique(np.column_stack([unit, found]), axis=0)
        if len(pairs) == unit.max() + 1:
            stratum = found

    values = np.stack(
        [
            np.asarray(statistic(times), dtype=float)
            for times in _draws(unit, stratum, n_boot, seed)
        ]
    )
    without = np.isnan(values.reshape(n_boot, -1)).any(axis=1)
    n_left_out = int(np.count_nonzero(without))
    if n_left_out == n_boot:
        raise ValueError(
            f"statistic is NaN in all {n_boot} draws, so there is no interval."
        )
    low, high = np.quantile(values[~without], [(1 - ci) / 2, (1 + ci) / 2], axis=0)
    if values.ndim == 1:
        low, high = float(low), float(high)
    return BootstrapIntervalResult(low, high, n_left_out)
