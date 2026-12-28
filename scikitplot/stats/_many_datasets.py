# scikitplot/stats/_many_datasets.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Test for whether models differ over many data sets.

The input is a table of scores with a row for each data set and a column for each
model. The tests of :py:mod:`~scikitplot.stats._model_comparison` compare models
on the samples of one data set.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats as _stats

from ._model_comparison import _value_kind

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "friedman_posthoc_test",
]

_POSTHOC = ("wilcoxon", "nemenyi")
_MISSING = ("raise", "drop")

#: Up to so many differences the Wilcoxon p-value is exact. Each count is then a
#: whole number below 2**53, which a float holds without rounding.
_LARGEST_EXACT = 50


# Compared by identity (eq=False), as the results of _model_comparison.
@dataclass(frozen=True, eq=False)
class FriedmanPosthocResult:
    """Result of :py:func:`~.friedman_posthoc_test`; its docstring has the fields."""

    statistic: float
    pvalue: float
    df: int
    mean_ranks: np.ndarray
    pvalues: np.ndarray
    raw_pvalues: np.ndarray
    different: np.ndarray
    groups: tuple[tuple[int, ...], ...]
    critical_difference: float | None
    n_datasets: int
    n_dropped: int
    posthoc: str
    alpha: float


def _table(scores: ArrayLike, missing: str) -> tuple[np.ndarray, int]:
    """
    Return the scores as numbers, and how many data sets were left out.

    Parameters
    ----------
    scores : array-like of shape (n_datasets, n_models)
        The table given by the caller.
    missing : {"raise", "drop"}
        What to do with a data set that has a missing score.

    Returns
    -------
    table : numpy.ndarray of float of shape (n_complete, n_models)
        The data sets that have a score for each model.
    n_dropped : int
        The number of the others.

    Raises
    ------
    TypeError
        If the scores are not real numbers.
    ValueError
        If the table is not 2-D, has fewer than three models, or has infinite
        scores; or if scores are missing and ``missing="raise"``.
    """
    # Not at the top: importing pandas costs more than importing this package.
    from pandas import isna  # noqa: PLC0415

    table = np.asarray(scores)
    if table.ndim != 2:  # noqa: PLR2004
        raise ValueError(
            "scores must be a table with a row for each data set and a column for "
            f"each model, got shape {table.shape}."
        )
    n_models = table.shape[1]
    if n_models < 3:  # noqa: PLR2004
        raise ValueError(
            f"At least three models are needed, got {n_models} (one column each). "
            "Compare two with scipy.stats.wilcoxon(scores[:, 0], scores[:, 1])."
        )
    absent = np.asarray(isna(table), dtype=bool)
    if table.dtype.kind not in "biuf" and _value_kind(table[~absent]) != "number":
        raise TypeError(
            f"scores must be real numbers, got dtype {table.dtype}. A column with "
            "the names of the data sets does not belong to the table."
        )
    incomplete = absent.any(axis=1)
    n_dropped = int(np.count_nonzero(incomplete))
    if n_dropped and missing == "raise":
        raise ValueError(
            f"{n_dropped} of {len(table)} data sets have no score for some model. "
            'missing="drop" leaves these data sets out.'
        )
    numbers = table[~incomplete].astype(np.float64)
    if not np.isfinite(numbers).all():
        raise ValueError("scores must be finite, got an infinite score.")
    return numbers, n_dropped


def _friedman(doubled: np.ndarray) -> float:
    """
    Return the statistic of Friedman's test, corrected for ties.

    Parameters
    ----------
    doubled : numpy.ndarray of int of shape (n_datasets, n_models)
        Twice the rank of each model on each data set.

    Returns
    -------
    float
        The chi-square value; 0 when all models are equal on every data set.
    """
    n, k = doubled.shape
    centre = n * (k + 1)
    spread = sum((int(total) - centre) ** 2 for total in doubled.sum(axis=0))
    variation = int((doubled**2).sum()) - centre * k * (k + 1)
    # No variation is no evidence of a difference: 0 / 0 is read as 0.
    return (k - 1) * spread / variation if variation else 0.0


def _signed_rank_pvalue(first: np.ndarray, second: np.ndarray) -> float:
    """
    Return the two-sided p-value of Wilcoxon's signed-rank test.

    Parameters
    ----------
    first, second : numpy.ndarray of float of shape (n_datasets,)
        Scores of two models.

    Returns
    -------
    float
        1 when the models are equal on every data set.

    Notes
    -----
    **Developer notes.** ``scipy.stats.wilcoxon`` is not used, for two reasons.
    With a tie, SciPy 1.7 takes the normal distribution however few data sets
    there are: five differences of one sign and a zero give 0.043, where the
    smallest value that is possible is 0.0625. And 0.971 - 0.954 is not 0.963 -
    0.946 in floating point: of 500 tables with three digits, 249 had another
    p-value than the same table in whole numbers.

    So two differences count as equal when rounding can explain what lies
    between them. A score is off by at most ``eps / 2`` of its size and a
    difference by the sum of three such errors, which ``slack`` bounds.
    """
    unequal = first != second
    first, second = first[unequal], second[unequal]
    n = first.size
    if n == 0:
        return 1.0
    difference = first - second
    size = np.abs(difference)
    slack = 2 * np.finfo(np.float64).eps * np.maximum(np.abs(first), np.abs(second))
    order = np.argsort(size, kind="stable")
    larger = np.diff(size[order]) > slack[order][1:] + slack[order][:-1]
    place = np.concatenate([[0], np.cumsum(larger)])
    # Twice the ranks: a tie of two gives a half, and these stay whole numbers.
    doubled = np.rint(2 * _stats.rankdata(place)).astype(np.int64)
    total = int(doubled.sum())
    won = int(doubled[difference[order] > 0].sum())
    smaller = min(won, total - won)
    if n <= _LARGEST_EXACT:
        # counts[s]: in how many of the 2**n choices of signs the winners sum to s.
        counts = np.zeros(total + 1)
        counts[0] = 1
        for rank in doubled:
            counts[rank:] += counts[:-rank].copy()
        return min(1.0, 2 * float(counts[: smaller + 1].sum()) / 2.0**n)
    deviation = np.sqrt(float((doubled**2).sum()))
    return min(1.0, 2 * float(_stats.norm.sf((total - 2 * smaller) / deviation)))


def _holm(pvalues: np.ndarray) -> np.ndarray:
    """
    Correct p-values for their number, with Holm's method.

    Parameters
    ----------
    pvalues : numpy.ndarray of float of shape (n_pairs,)
        One p-value for each pair.

    Returns
    -------
    numpy.ndarray of float of shape (n_pairs,)
        The corrected p-values, in the same order.
    """
    order = np.argsort(pvalues, kind="stable")
    factors = np.arange(pvalues.size, 0, -1)
    corrected = np.empty_like(pvalues)
    corrected[order] = np.maximum.accumulate(factors * pvalues[order])
    return np.minimum(corrected, 1.0)


def _nemenyi_pvalue(gap: ArrayLike, n: int, k: int) -> np.ndarray:
    """
    Return Nemenyi's p-value of a difference between two mean ranks.

    Parameters
    ----------
    gap : array-like of float
        Differences between two mean ranks, 0 or larger.
    n, k : int
        Number of data sets and of models.

    Returns
    -------
    numpy.ndarray of float
        One p-value for each difference.
    """
    scaled = np.asarray(gap) * np.sqrt(12 * n / (k * (k + 1)))
    return np.clip(_stats.studentized_range.sf(scaled, k, np.inf), 0.0, 1.0)


def _smallest_pvalue(n: int, k: int, posthoc: str) -> float:
    """
    Return the smallest p-value that a pair can have.

    Parameters
    ----------
    n, k : int
        Number of data sets and of models.
    posthoc : {"wilcoxon", "nemenyi"}
        The test for the pairs.

    Returns
    -------
    float
        That of the pair or of the Friedman test before it, whichever is larger.
    """
    if posthoc == "wilcoxon":
        pair = k * (k - 1) / 2 * 2.0 ** (1 - n)
    else:
        pair = float(_nemenyi_pvalue(k - 1, n, k))
    return max(min(1.0, pair), float(_stats.chi2.sf(n * (k - 1), k - 1)))


def _check_enough(n: int, k: int, posthoc: str, alpha: float) -> None:
    """
    Raise when no result could show a difference.

    Parameters
    ----------
    n, k : int
        Number of data sets and of models.
    posthoc : {"wilcoxon", "nemenyi"}
        The test for the pairs.
    alpha : float
        The level of the test.

    Raises
    ------
    ValueError
        If even the clearest result has a p-value above ``alpha``.
    """
    smallest = _smallest_pvalue(n, k, posthoc) if n else 1.0
    if smallest <= alpha:
        return
    enough = n + 1
    while _smallest_pvalue(enough, k, posthoc) > alpha:
        enough += 1
    raise ValueError(
        f"{n} data sets (rows) are too few for {k} models (columns): the smallest "
        f"p-value that posthoc={posthoc!r} can give is {smallest:.3g}, above "
        f"alpha={alpha:g}, so no difference could be found. At least {enough} data "
        "sets are needed."
    )


def _groups(different: np.ndarray, order: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """
    Return the largest groups in which no pair is different.

    Parameters
    ----------
    different : numpy.ndarray of bool of shape (n_models, n_models)
        Which pairs are different.
    order : numpy.ndarray of int of shape (n_models,)
        The models, best first.

    Returns
    -------
    tuple of tuple of int
        Each group from its best model to its worst, and the groups in the order
        of their best models. Two models share a group exactly when they are not
        different; no group is a part of another.

    Notes
    -----
    **Developer notes.** The method of Bron and Kerbosch with a pivot. With
    Wilcoxon's test, the third model can be different from the first while the
    fourth is not, so to join only neighbours would hide a pair.
    """
    n_models = len(order)
    alike = [
        {j for j in range(n_models) if j != i and not different[order[i], order[j]]}
        for i in range(n_models)
    ]
    found = []

    def grow(group: list[int], candidates: set[int], done: set[int]) -> None:
        if not candidates and not done:
            if len(group) > 1:
                found.append(sorted(group))
            return
        pivot = max(sorted(candidates | done), key=lambda i: len(alike[i] & candidates))
        for i in sorted(candidates - alike[pivot]):
            grow([*group, i], candidates & alike[i], done & alike[i])
            candidates = candidates - {i}
            done = done | {i}

    grow([], set(range(n_models)), set())
    return tuple(tuple(int(order[i]) for i in group) for group in sorted(found))


def friedman_posthoc_test(
    scores: ArrayLike,
    *,
    posthoc: str = "wilcoxon",
    alpha: float = 0.05,
    higher_is_better: bool = True,
    missing: str = "raise",
) -> FriedmanPosthocResult:
    r"""
    Test which of several models differ, over many data sets.

    Each data set ranks the models. Friedman's test asks whether the mean ranks
    differ at all. If they do, every pair of models is compared.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    scores : array-like of shape (n_datasets, n_models)
        One score for each data set (row) and model (column): at least three
        models. An array, a list of rows or a :py:class:`pandas.DataFrame`.
    posthoc : {"wilcoxon", "nemenyi"}, default="wilcoxon"
        How a pair is compared. ``"wilcoxon"`` uses the scores of the two models
        in Wilcoxon's signed-rank test, and corrects for the number of pairs with
        Holm's method. ``"nemenyi"`` compares their mean ranks with one critical
        difference for all pairs.
    alpha : float, default=0.05
        A pair is different when its p-value is not above this level.
    higher_is_better : bool, default=True
        ``False`` for errors and losses.
    missing : {"raise", "drop"}, default="raise"
        What to do with a data set that has no score for some model: stop, or
        leave the data set out. A score is never filled in.

    Returns
    -------
    FriedmanPosthocResult
        With these attributes:

        statistic : float
            Friedman's chi-square value, corrected for ties.
        pvalue : float
            The p-value of Friedman's test.
        df : int
            Its degrees of freedom: the number of models minus one.
        mean_ranks : numpy.ndarray of shape (n_models,)
            The mean rank of each model. 1 is the best; models with the same score
            on a data set share the mean of their ranks.
        pvalues : numpy.ndarray of shape (n_models, n_models)
            The p-value of each pair, corrected for the number of pairs.
        raw_pvalues : numpy.ndarray of shape (n_models, n_models)
            The same without the correction. Nemenyi's test has none: there it
            equals ``pvalues``.
        different : numpy.ndarray of bool of shape (n_models, n_models)
            Which pairs are different. None is when ``pvalue`` is above ``alpha``.
        groups : tuple of tuple of int
            The largest groups of models (columns) in which no pair is different.
        critical_difference : float or None
            For ``"nemenyi"``, how far apart two mean ranks must be.
        n_datasets : int
            Number of data sets that were used.
        n_dropped : int
            Number of data sets that were left out.
        posthoc : str
            The test for the pairs.
        alpha : float
            The level.

    Raises
    ------
    TypeError
        If the scores or ``alpha`` are not real numbers.
    ValueError
        If ``posthoc`` or ``missing`` is unknown, or ``alpha`` is not between 0 and
        1; if ``scores`` is not 2-D, has fewer than three models, an infinite
        score, or a missing one with ``missing="raise"``; or if there are too few
        data sets for any pair to be different.

    See Also
    --------
    :py:func:`scikitplot.api.metrics.plot_critical_difference` : The result as a
        diagram.
    cochran_q_test : Several models on the samples of one data set.
    :py:func:`scipy.stats.wilcoxon` : Two models over many data sets.

    Notes
    -----
    **User notes.** "Not different" means "not shown to be different". With more
    data sets, two models of one group can turn out to be different.

    The data sets must be independent. The folds of one data set are not.

    Nemenyi's answer for two models depends on the others in the table: add three
    bad models, and the two can become "different" [2]_. With ``"wilcoxon"`` the
    raw p-value depends on the two models alone. After Holm's correction [3]_ it
    grows with the number of pairs, and Friedman's test looks at all models.

    Friedman's test can find a difference where no pair is different. Then it is
    not known which models differ.

    Too few data sets are an error, because the answer would always be "not
    different". At the level 0.05, ``"wilcoxon"`` needs 7 data sets for 3 models, 8
    for 4, 9 for 5, 11 for 10 and 13 for 15.

    There is no limit for the number of models, but with hundreds of them the
    groups can become very many: 300 models on 40 data sets had half a million,
    which took half a minute and 2 GB.

    With the ranks :math:`r_{ij}` of :math:`k` models on :math:`n` data sets and
    their sums :math:`R_j`, the statistic is

    .. math::

        \chi^2 = \frac{(k - 1) \sum_j \left(R_j - n (k + 1) / 2\right)^2}
                      {\sum_{ij} r_{ij}^2 - n k (k + 1)^2 / 4}

    as in :py:func:`scipy.stats.friedmanchisquare`. Without ties it equals the form
    in [1]_, which does not correct for them. The critical difference is
    :math:`q \sqrt{k (k + 1) / (6 n)}`, where :math:`q` is the quantile of the
    studentized range distribution divided by :math:`\sqrt{2}`.

    **Developer notes.** The Wilcoxon p-value is exact for up to 50 data sets on
    which the two models differ, also with ties, and comes from the normal
    distribution above that. Data sets on which the two are equal are left out, as
    in SciPy; [1]_ shares their ranks between the two.

    References
    ----------
    .. [1] Demšar, J. (2006). Statistical comparisons of classifiers over multiple
       data sets. Journal of Machine Learning Research, 7(1), 1-30.
    .. [2] Benavoli, A., Corani, G., and Mangili, F. (2016). Should we really use
       post-hoc tests based on mean-ranks? Journal of Machine Learning Research,
       17(5), 1-10.
    .. [3] Holm, S. (1979). A simple sequentially rejective multiple test
       procedure. Scandinavian Journal of Statistics, 6(2), 65-70.

    Examples
    --------
    The ROC AUC of four models on 14 data sets, from Table 6 of [1]_:

    >>> from scikitplot.stats import friedman_posthoc_test
    >>> auc = [
    ...     [0.763, 0.768, 0.771, 0.798],
    ...     [0.599, 0.591, 0.590, 0.569],
    ...     [0.954, 0.971, 0.968, 0.967],
    ...     [0.628, 0.661, 0.654, 0.657],
    ...     [0.882, 0.888, 0.886, 0.898],
    ...     [0.936, 0.931, 0.916, 0.931],
    ...     [0.661, 0.668, 0.609, 0.685],
    ...     [0.583, 0.583, 0.563, 0.625],
    ...     [0.775, 0.838, 0.866, 0.875],
    ...     [1.000, 1.000, 1.000, 1.000],
    ...     [0.940, 0.962, 0.965, 0.962],
    ...     [0.619, 0.666, 0.614, 0.669],
    ...     [0.972, 0.981, 0.975, 0.975],
    ...     [0.957, 0.978, 0.946, 0.970],
    ... ]
    >>> result = friedman_posthoc_test(auc, posthoc="nemenyi", alpha=0.1)
    >>> result.mean_ranks.round(3).tolist()
    [3.143, 2.0, 2.929, 1.929]
    >>> round(result.critical_difference, 2)
    1.12
    >>> result.different[0].tolist()
    [False, True, False, True]

    The first model is different from the second and the fourth. The third cannot
    be told apart from either side, so it is in both groups:

    >>> result.groups
    ((3, 1, 2), (2, 0))
    """
    if posthoc not in _POSTHOC:
        raise ValueError(f"posthoc must be one of {_POSTHOC}, got {posthoc!r}.")
    if missing not in _MISSING:
        raise ValueError(f"missing must be one of {_MISSING}, got {missing!r}.")
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(f"alpha must be a real number, got {type(alpha).__name__}.")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}.")
    table, n_dropped = _table(scores, missing)
    n, k = table.shape
    _check_enough(n, k, posthoc, alpha)

    signed = -table if higher_is_better else table
    ranks = np.stack([_stats.rankdata(row) for row in signed])
    # Twice the ranks are whole numbers, so equal mean ranks are exactly equal.
    doubled = np.rint(2 * ranks).astype(np.int64)
    mean_ranks = doubled.sum(axis=0) / (2 * n)
    statistic = _friedman(doubled)
    pvalue = float(_stats.chi2.sf(statistic, k - 1))

    first, second = np.array(list(combinations(range(k), 2))).T
    critical_difference = None
    if posthoc == "wilcoxon":
        raw = np.array(
            [
                _signed_rank_pvalue(table[:, i], table[:, j])
                for i, j in zip(first, second)
            ]
        )
        corrected = _holm(raw)
    else:
        raw = _nemenyi_pvalue(np.abs(mean_ranks[first] - mean_ranks[second]), n, k)
        corrected = raw
        quantile = float(_stats.studentized_range.ppf(1 - alpha, k, np.inf))
        critical_difference = quantile * float(np.sqrt(k * (k + 1) / (12 * n)))
    pvalues, raw_pvalues = np.ones((k, k)), np.ones((k, k))
    for matrix, values in ((pvalues, corrected), (raw_pvalues, raw)):
        matrix[first, second] = matrix[second, first] = values
    different = (pvalues <= alpha) & (pvalue <= alpha)
    return FriedmanPosthocResult(
        statistic=statistic,
        pvalue=pvalue,
        df=k - 1,
        mean_ranks=mean_ranks,
        pvalues=pvalues,
        raw_pvalues=raw_pvalues,
        different=different,
        groups=_groups(different, np.argsort(mean_ranks, kind="stable")),
        critical_difference=critical_difference,
        n_datasets=n,
        n_dropped=n_dropped,
        posthoc=posthoc,
        alpha=float(alpha),
    )
