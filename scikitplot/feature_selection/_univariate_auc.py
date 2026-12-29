# scikitplot/feature_selection/_univariate_auc.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
What each column alone tells about a yes/no target.

:func:`univariate_auc` measures every column against the target and returns two
tables: one row per column (how strong, in which direction, how sure), and one
row per bucket of a column (its target rate).
:func:`~scikitplot.feature_selection.plot_univariate_auc` draws them.

Two numbers for each column
---------------------------
``auc``
    Take one yes row and one no row at random: how often does the yes row have
    the larger value? Equal values count half. 0.5 is a coin, and 0.1 is as
    strong as 0.9, only the other way round.
``auc_buckets``
    The same question, but every row counts with the target rate of its bucket.
    It sees any shape, words and empty cells. Far from ``auc`` it means that the
    line turns, or that the empty cells tell.

Notes
-----
**User note.** The words of ``direction`` are listed in :func:`univariate_auc`.
``not_shown`` and ``too_few`` do not mean "no effect".

**Developer note.** Everything is computed from the distinct values of a column
and their counts, in sorted order, so the order of the rows cannot change a digit.
The numbers need no Matplotlib, and the chart judges nothing itself.

``auc_buckets`` as it is would be too high, because the same rows choose the order
of the buckets and measure it. For each pair of buckets, with :math:`p` and
:math:`q` the shares of all yes and of all no rows, :math:`d = p_i q_j - p_j q_i`
is close to normal with the standard error :math:`s`. Adding and subtracting noise
splits such a number into two independent parts (data thinning [1]_): one with 80%
of the information chooses which bucket is higher, the other one measures. The mean
over the noise has a closed form, with :math:`c = \sqrt{1 / 0.8 - 1}`:

.. math::

    \frac{1}{2} + \frac{1}{2} \sum_{i < j} \left[
        d \left( 2 \Phi\left(\frac{d}{c s}\right) - 1 \right)
        - \frac{2 s}{c} \varphi\left(\frac{d}{c s}\right) \right]

It is close to the mean of all possible five folds, and needs no seed. The true value
is never below 0.5, so a smaller result, as for buckets with exactly the same rate,
is 0.5.

Rows that belong together, such as ten visits of one patient, are no ten proofs. With
``groups``, every variance is that between the groups. In a bucket, the rows are
divided by the design effect: how much larger this variance is than that of single
rows [2]_. The AUC of a column has the variance of Obuchowski [3]_, and Student's
distribution, because a few large groups measure this variance badly.

References
----------
.. [1] Neufeld, A., Dharamshi, A., Gao, L. L., and Witten, D. (2024). "Data
   Thinning for Convolution-Closed Distributions". Journal of Machine Learning
   Research, 25(57), 1-35. https://jmlr.org/papers/v25/23-0446.html
.. [2] Rao, J. N. K. and Scott, A. J. (1992). "A simple method for the analysis of
   clustered binary data". Biometrics, 48(2), 577-585.
.. [3] Obuchowski, N. A. (1997). "Nonparametric analysis of clustered ROC curve
   data". Biometrics, 53(2), 567-578.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import numbers
from typing import Any

import numpy as np
import pandas as pd

from ._drift import _key, _next_number, _numeric_cuts
from ._drift_plots import _cut_texts
from ._policy import DriftPolicy
from ._schema import FeatureSchema, FeatureSpec, check_frame, profile_features
from ._stats import dtype_family
from ._types import DtypeFamily, FeatureKind, FeatureRole

__all__ = ["UnivariateAUCResult", "univariate_auc"]

_NOT_COMPARED = (
    FeatureKind.DATETIME.value,
    FeatureKind.TIMEDELTA.value,
    FeatureKind.TEXT.value,
    FeatureKind.OTHER.value,
    FeatureKind.UNKNOWN.value,
)
_NUMERIC_KINDS = (
    FeatureKind.NUMERIC_CONTINUOUS.value,
    FeatureKind.NUMERIC_DISCRETE.value,
)
_NUMBERS = (DtypeFamily.INTEGER, DtypeFamily.FLOAT, DtypeFamily.BOOLEAN)

_TABLE_COLUMNS = [
    "feature",
    "kind",
    "n",
    "n_missing",
    "auc",
    "auc_low",
    "auc_high",
    "auc_buckets",
    "direction",
    "pvalue_adjusted",
    "missing_direction",
    "missing_pvalue_adjusted",
    "rate_if_missing",
    "lift_if_missing",
    "note",
]
_BUCKET_COLUMNS = [
    "feature",
    "bucket",
    "label",
    "missing",
    "low",
    "high",
    "typical",
    "n",
    "n_positive",
    "rate",
    "rate_low",
    "rate_high",
    "lift",
]

_CHOOSES = 0.8  # part of the information that chooses the order, as in five folds
_OTHER, _MISSING = "(any other value)", "(missing)"
_NAN = float("nan")


@dataclasses.dataclass(frozen=True, eq=False)
class UnivariateAUCResult:
    """
    What each column alone tells about the target.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per column, the strongest first. See :func:`univariate_auc`.
    buckets : pandas.DataFrame
        One row per column and bucket, in the order of the values.
    left_out : dict of str to str
        Columns that were not measured, and why: ``constant``, ``empty``,
        ``identifier_like``, ``kind_not_compared`` or ``groups``.
    n_rows, n_positive, n_groups : int
        All rows, those of the positive class, and the groups of rows that belong
        together (as many as rows when none were given).
    min_rows : int
        Fewest rows of a bucket that is judged.
    ci : float
        Level of the intervals; ``1 - ci`` is the level of the tests.
    min_effect : float
        Smallest distance from an AUC of 0.5 that gets a direction.

    See Also
    --------
    univariate_auc : Makes this result.
    plot_univariate_auc : Draws it.
    """

    table: pd.DataFrame = dataclasses.field(repr=False)
    buckets: pd.DataFrame = dataclasses.field(repr=False)
    left_out: dict[str, str]
    n_rows: int
    n_positive: int
    n_groups: int
    min_rows: int
    ci: float
    min_effect: float

    @property
    def base_rate(self) -> float:
        """float: Share of the positive class in all rows."""
        return self.n_positive / self.n_rows


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #


def _check_whole(name: str, value: Any, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < low:
        raise ValueError(f"{name} must be at least {low}, got {value}")
    return int(value)


def _check_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _check_options(
    ci: Any, min_effect: Any, min_events: Any, n_bins: Any, min_count: Any
) -> tuple[float, float, int, int | None, int | None]:
    """Return the options as plain numbers, or say which one is wrong."""
    ci = _check_number("ci", ci)
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be above 0 and below 1, got {ci}")
    min_effect = _check_number("min_effect", min_effect)
    if not 0.0 <= min_effect < 0.5:  # noqa: PLR2004
        raise ValueError(f"min_effect must be from 0 to below 0.5, got {min_effect}")
    min_events = _check_whole("min_events", min_events, 1)
    if n_bins is not None:
        n_bins = _check_whole("n_bins", n_bins, 2)
    if min_count is not None:
        min_count = _check_whole("min_count", min_count, 1)
    return ci, min_effect, min_events, n_bins, min_count


def _why_not(spec: FeatureSpec, series: pd.Series) -> str | None:
    """Return why a column is left out by its kind alone, or None."""
    if spec.kind in _NOT_COMPARED:
        return "kind_not_compared" if series.notna().any() else "empty"
    if "identifier_like" in spec.assessment_names and spec.is_("identifier_like"):
        return "identifier_like"
    return None


def _one_per_row(X: pd.DataFrame, given: Any, name: str) -> pd.Series:
    """Return ``given`` as a Series with one value for each row of ``X``."""
    if isinstance(given, pd.Series):
        if not given.index.equals(X.index):
            raise ValueError(
                f"{name} and X have different indexes, so rows cannot be matched"
            )
        return given
    values = np.asarray(given)
    if values.ndim != 1:
        raise ValueError(
            f"{name} must have one value per row, got shape {values.shape}"
        )
    if len(values) != len(X):
        raise ValueError(f"{name} has {len(values)} values for {len(X)} rows of X")
    return pd.Series(values, dtype=object if values.dtype == object else None)


def _positive_rows(X: pd.DataFrame, y: Any, pos_label: Any) -> np.ndarray:
    """Tell which rows of ``X`` are of the positive class."""
    target = _one_per_row(X, y, "y")
    missing = int(target.isna().sum())
    if missing:
        raise ValueError(
            f"{missing} of {len(target)} rows have no target; leave them out of X and y"
        )
    # not the Series: a categorical one compares True and 1 as different
    values = np.asarray(target)
    classes = pd.unique(values).tolist()
    if len(classes) != 2:  # noqa: PLR2004
        raise ValueError(
            f"y must have two classes, got {len(classes)} in {len(target)} rows; for"
            " one class against the others, pass y == that_class, and for a number"
            " y > a_limit"
        )
    if pos_label is None:
        if not (set(classes) <= {0, 1} or set(classes) <= {-1, 1}):
            raise ValueError(
                f"y has the classes {classes}; name the one to look for with pos_label"
            )
        pos_label = 1
    elif pos_label not in classes:
        raise ValueError(f"pos_label={pos_label!r} is not one of the classes {classes}")
    return np.asarray(values == pos_label, dtype=bool)


@dataclasses.dataclass(frozen=True)
class _Groups:
    """Which rows belong together."""

    codes: np.ndarray
    count: int
    size: float  # of the group of a row taken at random, so one large group counts


def _find_groups(
    X: pd.DataFrame, groups: Any, schema: FeatureSchema
) -> tuple[_Groups | None, str | None]:
    """Return the groups of the rows, and the column of ``X`` that holds them."""
    column = groups if isinstance(groups, str) else None
    if groups is None:
        names = schema.select(role=FeatureRole.GROUP.value)
        if not names:
            return None, None
        if len(names) > 1:
            raise ValueError(
                f"the schema gives {names!r} the role 'group'; name one with groups"
            )
        column = names[0]
    if column is not None and column not in X.columns:
        raise KeyError(f"X does not have the column {column!r} of the groups")
    given = _one_per_row(X, X[column] if column is not None else groups, "groups")
    missing = int(given.isna().sum())
    if missing:
        raise ValueError(f"{missing} of {len(given)} rows have no group")
    codes, names = pd.factorize(given, sort=True)
    if len(names) == 1:
        raise ValueError("groups must have two groups or more, got one")
    if len(names) == len(X):  # each row stands alone
        return None, column
    sizes = np.bincount(codes)
    size = float((sizes.astype(float) ** 2).sum() / len(X))
    return _Groups(codes.astype(np.int64), len(names), size), column


def _fewest_for_events(positive: np.ndarray, groups: _Groups, min_events: int) -> int:
    """
    Return the fewest rows of a bucket that expects ``min_events`` groups of each class.

    Three customers can hold nearly all yes rows: these are three proofs, however many
    rows and other customers there are. So the rows of a class count as many groups as
    there would be if all were as large as that of a row of this class taken at random.
    """
    fewest = 1
    for rows in (positive, ~positive):
        inside = np.bincount(groups.codes[rows])
        # Python's whole numbers: the product can be above 2**63
        n, squares = int(inside.sum()), int(np.dot(inside, inside))
        fewest = max(fewest, -(-min_events * len(positive) * squares // n**2))
    return fewest


# --------------------------------------------------------------------------- #
# Statistics: every function takes the yes rows and all rows of each group
# --------------------------------------------------------------------------- #


def _squares(weight: np.ndarray, part: np.ndarray, middle: float) -> float:
    """Sum of the squared distances to ``middle``; ``part`` is used up."""
    part -= middle
    part *= part
    part *= weight
    return float(part.sum())


def _between_groups(
    below: np.ndarray, above: np.ndarray, auc: float, one: _Cells
) -> tuple[float, float]:
    """
    Return the variance of an AUC between groups of rows (Obuchowski), and its degrees.

    The variance is itself measured, with as many groups as there are, and the large
    ones count most. Its degrees of freedom are Satterthwaite's: those of each class
    follow from the sizes of its groups, and both are joined by their variances. Below
    one degree, one group is nearly the whole class; one keeps the interval finite, and
    such a column gets no word (see :func:`_fewest_for_events`).
    """
    parts, degrees = [], []
    for rows, wins, others in (
        (one.positive, below, 2 * np.count_nonzero(~one.positive)),
        (~one.positive, above, 2 * np.count_nonzero(one.positive)),
    ):
        codes, n = one.codes[rows], np.count_nonzero(rows)
        size = np.bincount(codes, minlength=one.n_groups)
        # whole numbers below 2**53 are added without a rounding, in any order
        total = np.bincount(codes, wins[one.place[rows]], minlength=one.n_groups)
        parts.append(((total / others - size * auc) / n, np.count_nonzero(size)))
        square = size.astype(float) ** 2
        degrees.append(max(float(square.sum() ** 2 / (square**2).sum()) - 1, 1.0))
    (a, n_a), (b, n_b) = parts
    n = np.count_nonzero(np.bincount(one.codes, minlength=one.n_groups))
    if min(n_a, n_b) < 2:  # noqa: PLR2004
        return math.inf, 0.0
    own = [float((a**2).sum() * n_a / (n_a - 1)), float((b**2).sum() * n_b / (n_b - 1))]
    unsure = sum(v**2 / df for v, df in zip(own, degrees))
    freedom = sum(own) ** 2 / unsure if unsure else min(degrees)
    return float(sum(own) + 2 * (a * b).sum() * n / (n - 1)), freedom


def _rank_auc(
    yes: np.ndarray, rows: np.ndarray, ci: float, one: _Cells | None = None
) -> tuple[float, ...]:
    """
    Return the AUC of ordered groups, its interval and the p-value of 0.5.

    The interval is DeLong's on the log-odds scale. The p-value is the larger one of
    two, because each of them is too small in one case. The rank-sum test takes a
    class that only spreads wider for a direction. DeLong's variance is far too small
    when a rare value has no yes row by luck, and 0 when the classes are apart
    completely: then there is no interval, and only the rank-sum test counts.

    ``one`` holds the single rows when they belong to groups. Groups never make a
    column look surer than single rows would. Their variance is measured with few
    groups, so Student's distribution takes the place of the normal one.
    """
    from scipy.special import expit  # noqa: PLC0415
    from scipy.stats import norm, t  # noqa: PLC0415

    no = rows - yes
    n1, n0 = int(yes.sum()), int(no.sum())
    if not n1 or not n0:
        return _NAN, _NAN, _NAN, 1.0
    # whole numbers: twice the wins of a yes row, and twice those over a no row; in
    # place, because a long column has as many distinct values as rows
    below = np.cumsum(no)
    below *= 2
    below -= no
    above = np.cumsum(yes)
    above *= -2
    above += yes
    above += 2 * n1
    auc = int(np.dot(yes, below)) / (2 * n1 * n0)
    if min(n1, n0) < 2:  # noqa: PLR2004
        return auc, _NAN, _NAN, 1.0
    n, ties = n1 + n0, rows[rows > 1].astype(float)
    spread = (n + 1 - float((ties**3 - ties).sum()) / (n * (n - 1))) / 12
    if spread <= 0.0:  # all values are equal
        return auc, _NAN, _NAN, 1.0
    z = abs(auc - 0.5) * math.sqrt(n1 * n0 / spread)
    if auc in (0.0, 1.0):
        size = 1.0 if one is None else one.size
        return auc, _NAN, _NAN, 2 * float(norm.sf(z / math.sqrt(size)))
    variance = _squares(yes, below / (2 * n0), auc) / (n1 * (n1 - 1))
    variance += _squares(no, above / (2 * n1), auc) / (n0 * (n0 - 1))
    law = norm
    if one is not None:
        between, freedom = _between_groups(below, above, auc, one)
        if math.isinf(between):
            return auc, _NAN, _NAN, 1.0
        z /= math.sqrt(max(between / variance, 1.0))
        if between > variance:
            variance, law = between, t(freedom)
    middle = math.log(auc / (1 - auc))
    error = math.sqrt(variance) / (auc * (1 - auc))
    half = float(law.isf((1 - ci) / 2)) * error
    low, high = float(expit(middle - half)), float(expit(middle + half))
    return auc, low, high, 2 * float(law.sf(min(z, abs(middle) / error)))


def _score_auc(yes: np.ndarray, rows: np.ndarray, score: np.ndarray) -> float:
    """AUC of a score that each bucket has; equal scores count half."""
    group = np.unique(score, return_inverse=True)[1]
    yes, no = np.bincount(group, yes), np.bincount(group, rows - yes)
    return float((yes * (np.cumsum(no) - no / 2)).sum() / (yes.sum() * no.sum()))


def _bucket_auc(yes: np.ndarray, rows: np.ndarray, effect: float = 1.0) -> float:
    """
    AUC of "the rate of my bucket", close to the mean of all possible five folds.

    ``effect`` is the design effect: how many rows count as one.
    """
    from scipy.stats import norm  # noqa: PLC0415

    no = rows - yes
    p, q = yes / yes.sum(), no / no.sum()
    c = math.sqrt(1 / _CHOOSES - 1)
    i, j = np.triu_indices(len(p), 1)
    d = p[i] * q[j] - p[j] * q[i]
    variance = (q[j] ** 2 * p[i] + q[i] ** 2 * p[j] - d**2) / yes.sum()
    variance += (p[j] ** 2 * q[i] + p[i] ** 2 * q[j] - d**2) / no.sum()
    s = np.sqrt(np.maximum(variance, 0.0) * effect)
    sure = s == 0  # one bucket has all yes rows and the other one all no rows
    total = float(np.abs(d[sure]).sum())
    d, s = d[~sure], s[~sure]
    z = d / (c * s)
    total += float(
        (d * (2 * norm.cdf(z) - 1) - 2 / c * s * norm.pdf(z)).sum()  # see the module
    )
    return 0.5 + 0.5 * max(total, 0.0)  # the true value is never below a coin


def _pair_counts(
    pairs: np.ndarray, positive: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the pairs of group and bucket that occur, in order, their rows and yes rows.

    There are ``n`` possible pairs. Counting all of them is ten times faster than
    sorting the rows, but many groups and buckets would need more memory than the rows.
    """
    if n <= 4 * len(pairs):
        size = np.bincount(pairs, minlength=n)
        found = np.flatnonzero(size)
        return found, size[found], np.bincount(pairs[positive], minlength=n)[found]
    found, place, size = np.unique(pairs, return_inverse=True, return_counts=True)
    return found, size, np.bincount(place[positive], minlength=len(found))


def _design_effects(
    bucket: np.ndarray, positive: np.ndarray, groups: _Groups, k: int
) -> np.ndarray:
    """
    Return for each of ``k`` buckets how many rows count as one.

    It is the variance of the rate between groups, divided by that of single rows, and
    at least 1. A rate of 0 or 1 has no variance: then each group counts once.
    """
    pairs, size, hits = _pair_counts(
        groups.codes * k + bucket, positive, groups.count * k
    )
    inside = pairs % k
    rows, yes = np.bincount(inside, size, k), np.bincount(inside, hits, k)
    members = np.bincount(inside, minlength=k)
    with np.errstate(divide="ignore", invalid="ignore"):
        gaps = np.bincount(inside, (hits - (yes / rows)[inside] * size) ** 2, k)
        effect = gaps * members / (members - 1) / (yes * (rows - yes) / rows)
        once = np.bincount(inside, size.astype(float) ** 2, k) / rows
    effect = np.where((yes > 0) & (yes < rows) & (members > 1), effect, once)
    return np.maximum(np.nan_to_num(effect, nan=1.0), 1.0)


def _mean_effect(effects: np.ndarray, rows: np.ndarray) -> float:
    """Design effect of a comparison of all buckets (first order, Rao and Scott)."""
    if len(rows) < 2:  # noqa: PLR2004
        return float(effects.mean())
    return float((effects * (1 - rows / rows.sum())).sum() / (len(rows) - 1))


def _differ_pvalue(yes: np.ndarray, rows: np.ndarray, effect: float = 1.0) -> float:
    """p-value of Pearson's chi-square test that all buckets have one rate."""
    from scipy.stats import chi2  # noqa: PLC0415

    base = yes.sum() / rows.sum()
    distance = ((yes - rows * base) ** 2 / (rows * base * (1 - base))).sum()
    return float(chi2.sf(distance / effect, len(rows) - 1))


def _rising(rate: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return the closest line that never falls (pool adjacent violators)."""
    parts: list[tuple[float, float, int]] = []
    for value, weight in zip(rate.tolist(), rows.tolist()):
        part = (value, float(weight), 1)
        while parts and parts[-1][0] >= part[0]:
            v, w, n = parts.pop()
            both = w + part[1]
            part = ((v * w + part[0] * part[1]) / both, both, n + part[2])
        parts.append(part)
    return np.repeat([v for v, _, _ in parts], [n for _, _, n in parts])


def _turns(
    yes: np.ndarray, rows: np.ndarray, effect: float = 1.0
) -> tuple[float, float]:
    """
    Return the p-value and the size of "the line neither only rises nor only falls".

    The distance to the closer of both lines is compared with chi-square of two
    degrees less than buckets. That bounds it for every line in one direction: a
    fitted line with one level only means that the opposite line fits without a
    distance, and each further level costs a degree. Each bucket has the variance of
    its own fitted rate. With one variance for all of them, buckets with a rate near
    one half beside many rows without a yes were called a turn far too often.

    The size is the AUC that is lost when the line may only rise, or only fall.
    """
    from scipy.stats import chi2  # noqa: PLC0415

    rate = yes / rows
    far = []
    for line in (_rising(rate, rows), -_rising(-rate, rows)):
        variance = line * (1 - line)
        some = variance > 0  # a fitted 0 or 1: every row of this bucket agrees
        gap = rows[some] * (rate[some] - line[some]) ** 2 / variance[some]
        far.append((float(gap.sum()), line))
    distance, line = min(far, key=lambda pair: pair[0])
    size = _score_auc(yes, rows, rate) - _score_auc(yes, rows, line)
    return float(chi2.sf(distance / effect, len(rows) - 2)), size


def _holm(pvalues: list[float]) -> np.ndarray:
    """Correct p-values for their number, with Holm's method."""
    raw = np.asarray(pvalues, dtype=float)
    order = np.argsort(raw, kind="stable")
    adjusted = np.empty_like(raw)
    adjusted[order] = np.maximum.accumulate(np.arange(raw.size, 0, -1) * raw[order])
    return np.minimum(adjusted, 1.0)


def _wilson(
    yes: np.ndarray, rows: np.ndarray, ci: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return Wilson's interval of each rate; ``rows`` need not be whole numbers."""
    from scipy.stats import norm  # noqa: PLC0415

    z = float(norm.isf((1 - ci) / 2))
    rate, scale = yes / rows, 1 + z * z / rows
    middle = (rate + z * z / (2 * rows)) / scale
    half = z / scale * np.sqrt(rate * (1 - rate) / rows + z * z / (4 * rows**2))
    # at 0 and 1 the border is exact; the formula leaves a rounding error there
    low = np.where(rate == 0, 0.0, middle - half)
    return low, np.where(rate == 1, 1.0, middle + half)


# --------------------------------------------------------------------------- #
# Buckets
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class _Buckets:
    """The buckets of one column without its empty cells."""

    labels: list[str]
    low: list[float]
    high: list[float]
    typical: list[float]
    yes: np.ndarray
    rows: np.ndarray
    inside: np.ndarray  # the bucket of each distinct value


@dataclasses.dataclass(frozen=True)
class _Values:
    """The distinct values of one column in order, with their counts."""

    distinct: np.ndarray
    yes: np.ndarray
    rows: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Cells:
    """The full cells of one column row by row, when rows belong to groups."""

    place: np.ndarray  # of its value among the distinct ones
    positive: np.ndarray
    codes: np.ndarray
    n_groups: int
    size: float


def _count(values: np.ndarray, positive: np.ndarray) -> _Values:
    """
    Count each distinct value, in order.

    Two sorted copies are faster than the places of all rows, and need less memory.
    """
    ordered = np.sort(values)
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    if not len(ordered):
        starts = starts[:0]
    distinct = ordered[starts]
    rows = np.diff(np.r_[starts, len(ordered)]).astype(np.int64)
    found, times = np.unique(values[positive], return_counts=True)
    yes = np.zeros(len(distinct), dtype=np.int64)
    yes[np.searchsorted(distinct, found)] = times
    return _Values(distinct, yes, rows)


def _join(rows: np.ndarray, fewest: int) -> np.ndarray:
    """Join neighbours from the left until each group has ``fewest`` rows."""
    group = np.empty(len(rows), dtype=np.intp)
    current, total = 0, 0
    for i, n in enumerate(rows.tolist()):
        group[i] = current
        total += n
        if total >= fewest:
            current, total = current + 1, 0
    if current and group[-1] == current:  # too few are left: the last group gets them
        group[group == current] = current - 1
    return group


def _median(values: np.ndarray, rows: np.ndarray) -> float:
    """Median of sorted distinct values that stand ``rows`` times each."""
    n, ends = int(rows.sum()), np.cumsum(rows)
    first, second = np.searchsorted(ends, [(n - 1) // 2, n // 2], side="right")
    a, b = float(values[first]), float(values[second])
    return a if a == b else a + (b - a) / 2


def _starts(group: np.ndarray) -> np.ndarray:
    """Return where each group begins; ``group`` never falls."""
    return np.flatnonzero(np.r_[True, group[1:] != group[:-1]])


def _number_buckets(
    column: _Values, *, n_bins: int, fewest: int, each_value: bool
) -> _Buckets:
    """
    Cut a number into buckets with at least ``fewest`` rows.

    With ``each_value`` every value has a bucket of its own; else the borders are
    those of a drift reference. Then neighbours with too few rows are joined.
    """
    numbers_ = column.distinct.astype(float, copy=False)
    if each_value:
        inside = np.arange(len(numbers_))
        cuts = numbers_[1:]
    else:
        n = int(column.rows.sum())
        policy = DriftPolicy(n_bins=max(1, min(n_bins, n // fewest)), min_count=fewest)
        first = np.searchsorted(numbers_, -np.inf, side="right")
        last = np.searchsorted(numbers_, np.inf, side="left")
        every = numbers_[first:last]
        if n > len(numbers_):
            every = np.repeat(every, column.rows[first:last])
        cuts = _numeric_cuts(every, policy) if every.size else np.empty(0)
        inside = np.searchsorted(cuts, numbers_, side="right")
    sizes = np.bincount(inside, column.rows, minlength=len(cuts) + 1).astype(np.int64)
    joined, some = _join(sizes, fewest), sizes > 0
    joined[some] = np.unique(joined[some], return_inverse=True)[1]
    group = joined[inside]
    starts = _starts(group)
    ends = np.r_[starts[1:], len(group)]
    typical = [_median(numbers_[a:b], column.rows[a:b]) for a, b in zip(starts, ends)]
    single = [b - a == 1 for a, b in zip(starts, ends)]
    # borders[i] lies between bucket i and i + 1; a closed one belongs to bucket i
    borders, closed = [], []
    for a in starts[1:]:
        cut = float(cuts[inside[a] - 1])
        before = cuts[cuts < cut][-1:]
        ends_a_value = not each_value and any(cut == _next_number(b) for b in before)
        borders.append(float(before[0]) if ends_a_value else cut)
        closed.append(ends_a_value)
    return _Buckets(
        labels=_number_labels(numbers_, starts, ends, borders, closed, each_value),
        low=[
            typical[i] if single[i] else ([-math.inf, *borders][i])
            for i in range(len(starts))
        ],
        high=[
            typical[i] if single[i] else ([*borders, math.inf][i])
            for i in range(len(starts))
        ],
        typical=typical,
        yes=np.add.reduceat(column.yes, starts),
        rows=np.add.reduceat(column.rows, starts),
        inside=group,
    )


def _number_labels(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    values: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    borders: list[float],
    closed: list[bool],
    each_value: bool,
) -> list[str]:
    """Name the buckets of a number; no name shows a value outside the borders."""
    shown = sorted({*borders, *(float(values[a]) for a in starts if a + 1 in ends)})
    texts = dict(zip(shown, _cut_texts(shown))) if shown else {}
    last = len(starts) - 1
    labels = []
    for i, (a, b) in enumerate(zip(starts, ends)):
        if b - a == 1:
            labels.append(texts[float(values[a])])
        elif not last:
            labels.append("(any number)")
        elif i == 0:
            labels.append(f"{'up to' if closed[0] else 'below'} {texts[borders[0]]}")
        else:
            low = f"{'above ' if closed[i - 1] else ''}{texts[borders[i - 1]]}"
            if i == last:
                labels.append(low if closed[i - 1] else f"{low} and more")
            elif each_value:  # whole numbers read better with the last one inside
                labels.append(f"{low} to {_key(float(values[b - 1]))}")
            else:
                labels.append(f"{low} to {texts[borders[i]]}")
    return labels


def _level_buckets(column: _Values, names: list[str], fewest: int) -> _Buckets:
    """Buckets of ordered words: neighbours with too few rows are joined."""
    group = _join(column.rows, fewest)
    starts = _starts(group)
    labels = [
        names[a] if b - a == 1 else f"{names[a]} to {names[b - 1]}"
        for a, b in zip(starts, np.r_[starts[1:], len(group)])
    ]
    yes, rows = (np.add.reduceat(n, starts) for n in (column.yes, column.rows))
    nan = [_NAN] * len(rows)
    return _Buckets(labels, nan, nan, nan, yes, rows, group)


def _word_buckets(
    column: _Values, names: list[str], fewest: int, max_words: int
) -> _Buckets:
    """
    Buckets of words, the highest rate first and the joined ones last.

    Words with fewer than ``fewest`` rows share one bucket. When this bucket is still
    too small, the next rare words join it.
    """
    order = sorted(range(len(names)), key=lambda i: (-column.rows[i], names[i]))
    kept = [i for i in order if column.rows[i] >= fewest][:max_words]
    joined = order[len(kept) :]
    while joined and kept and column.rows[joined].sum() < fewest:
        joined.append(kept.pop())
    kept.sort(
        key=lambda i: (-column.yes[i] / column.rows[i], -column.rows[i], names[i])
    )
    labels = [names[i] for i in kept]
    inside = np.full(len(names), len(kept), dtype=np.intp)
    inside[kept] = np.arange(len(kept))
    yes, rows = [int(column.yes[i]) for i in kept], [int(column.rows[i]) for i in kept]
    if joined:
        labels.append(_OTHER)
        yes.append(int(column.yes[joined].sum()))
        rows.append(int(column.rows[joined].sum()))
    nan = [_NAN] * len(labels)
    return _Buckets(labels, nan, nan, nan, np.asarray(yes), np.asarray(rows), inside)


# --------------------------------------------------------------------------- #
# One column
# --------------------------------------------------------------------------- #


def _present_numbers(
    series: pd.Series, family: DtypeFamily
) -> tuple[np.ndarray, np.ndarray]:
    """Return which cells hold a number, and these numbers without a rounding."""
    present = series.notna().to_numpy()
    cells = series[present]
    if family is DtypeFamily.FLOAT:
        values = cells.to_numpy(dtype="float64", na_value=np.nan)
        known = ~np.isnan(values)  # a nullable column can hold NaN beside NA
        places = np.flatnonzero(present)[known]
        present = np.zeros(len(series), dtype=bool)
        present[places] = True
        return present, values[known]
    values = cells.to_numpy()
    if values.dtype == object:  # nullable whole numbers, and numbers from JSON
        kind = "bool" if family is DtypeFamily.BOOLEAN else "int64"
        # above 2**63 they stay as they are: Python compares them without a rounding
        with contextlib.suppress(OverflowError):
            values = values.astype(kind)
    return present, values


@dataclasses.dataclass
class _Column:
    """One measured column, before the p-values are corrected."""

    name: str
    kind: str
    n_missing: int
    missing_yes: int
    auc: tuple[float, ...]
    buckets: _Buckets
    effects: np.ndarray  # design effect of each bucket, the empty cells last
    missing_effect: float
    ordered: bool
    notes: list[str]


def _read_cells(
    series: pd.Series, family: DtypeFamily, *, numeric: bool
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Return which cells are full, what stands in them, and the names of all words.

    A word is given by its number: its place in ``names``.
    """
    if numeric:
        return (*_present_numbers(series, family), [])
    if family is DtypeFamily.CATEGORICAL:
        codes = series.cat.codes.to_numpy()
        present = codes >= 0
        used, cells = np.unique(codes[present], return_inverse=True)
        return present, cells, [_key(series.cat.categories[i]) for i in used]
    present = series.notna().to_numpy()
    cells, words = pd.factorize(series[present])
    return present, cells, [_key(word) for word in words]


def _measure(  # ruff: ignore[too-many-arguments]
    series: pd.Series,
    positive: np.ndarray,
    groups: _Groups | None,
    *,
    name: str,
    kind: str,
    policy: DriftPolicy,
    n_bins: int,
    fewest: int,
    ci: float,
) -> _Column | str:
    """Measure one column, or say why it is left out."""
    family = dtype_family(series)
    words = kind == FeatureKind.CATEGORICAL_NOMINAL.value
    numeric = family in _NUMBERS and not words
    ordered = numeric or (
        family is DtypeFamily.CATEGORICAL and bool(series.dtype.ordered) and not words
    )
    if kind in _NUMERIC_KINDS and not numeric and series.notna().any():
        raise ValueError(
            f"schema calls {name!r} {kind}, but the column holds {family.value} values"
        )
    present, cells, names = _read_cells(series, family, numeric=numeric)
    column = _count(cells, positive[present])
    distinct, n = len(column.distinct), int(present.sum())
    n_missing = len(series) - n
    if not n:
        return "empty"
    if distinct == 1 and not n_missing:
        return "constant"
    one = None
    if groups is not None:
        one = _Cells(
            place=np.searchsorted(column.distinct, cells),
            positive=positive[present],
            codes=groups.codes[present],
            n_groups=groups.count,
            size=groups.size,
        )
    auc = (_NAN, _NAN, _NAN, 1.0)
    if ordered:
        auc = _rank_auc(column.yes, column.rows, ci, one)
    few = distinct <= policy.max_categories
    if numeric:
        each_value = few and kind != FeatureKind.NUMERIC_CONTINUOUS.value
        buckets = _number_buckets(
            column, n_bins=n_bins, fewest=fewest, each_value=each_value
        )
        if family is DtypeFamily.BOOLEAN:
            truth = {"0": "False", "1": "True"}
            buckets = dataclasses.replace(
                buckets, labels=[truth.get(text, text) for text in buckets.labels]
            )
    elif ordered:
        most = fewest if few else max(fewest, -(-n // policy.max_categories))
        buckets = _level_buckets(column, names, most)
    else:
        buckets = _word_buckets(column, names, fewest, policy.max_categories)

    notes = []
    rate = buckets.yes / buckets.rows
    if distinct == 1:  # that a cell is empty can still tell something
        notes.append("one_value")
    if kind == FeatureKind.CATEGORICAL_ORDINAL.value and not ordered:
        notes.append("order_unknown")
    missing_yes = int(np.count_nonzero(positive & ~present))
    apart = bool(np.isin(rate, (0.0, 1.0)).all())
    # a value that only yes rows have, and an empty cell in every no row
    by_empty = n_missing > 0 and missing_yes in (0, n_missing)
    if (apart and (len(rate) > 1 or by_empty)) or auc[0] in (0.0, 1.0):
        notes.append("complete_separation")
    effects, missing_effect = _column_effects(
        len(series), present, positive, groups, one, buckets
    )
    return _Column(
        name=name,
        kind=kind,
        n_missing=n_missing,
        missing_yes=missing_yes,
        auc=auc,
        buckets=buckets,
        effects=effects,
        missing_effect=missing_effect,
        ordered=ordered,
        notes=notes,
    )


def _column_effects(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    total: int,
    present: np.ndarray,
    positive: np.ndarray,
    groups: _Groups | None,
    one: _Cells | None,
    buckets: _Buckets,
) -> tuple[np.ndarray, float]:
    """Return the design effect of each bucket, and that of "is the cell empty"."""
    k = len(buckets.rows)
    if groups is None or one is None:
        return np.ones(k + 1), 1.0
    bucket = np.full(total, k, dtype=np.int64)
    bucket[present] = buckets.inside[one.place]
    effects = _design_effects(bucket, positive, groups, k + 1)
    n = int(present.sum())
    if n == total:
        return effects, 1.0
    two = _design_effects((~present).astype(np.int64), positive, groups, 2)
    return effects, _mean_effect(two, np.array([n, total - n]))


# --------------------------------------------------------------------------- #
# Judging
# --------------------------------------------------------------------------- #


def _questions(column: _Column, positive: int, total: int, fewest: int) -> dict:
    """
    Return the p-value and the size of each question that can change a word.

    A column with two buckets cannot turn, and one with an order and two buckets
    cannot differ without a direction.
    """
    asked: dict[str, tuple[float, float]] = {}
    yes, rows = column.buckets.yes, column.buckets.rows
    k = len(rows)
    if k > 1 and 0 < yes.sum() < rows.sum():
        effect = _mean_effect(column.effects[:k], rows)
        three = k > 2  # noqa: PLR2004
        if column.ordered:
            asked["direction"] = (column.auc[3], column.auc[0] - 0.5)
            if three:
                asked["turns"] = _turns(yes, rows, effect)
        if three or not column.ordered:
            asked["differs"] = (
                _differ_pvalue(yes, rows, effect),
                _bucket_auc(yes, rows, effect) - 0.5,
            )
    if min(column.n_missing, total - column.n_missing) >= fewest:
        empty = np.array([positive - column.missing_yes, column.missing_yes])
        cells = np.array([total - column.n_missing, column.n_missing])
        size = _score_auc(empty, cells, np.arange(2)) - 0.5
        asked["missing"] = (
            _differ_pvalue(empty, cells, column.missing_effect),
            size,
        )
    return asked


def _word(
    asked: dict[str, tuple[float, float]], *, alpha: float, min_effect: float
) -> tuple[str, float]:
    """Return the word for the values of a column, and the p-value behind it."""
    if not asked:
        return "too_few", _NAN
    shown = {name: size for name, (pvalue, size) in asked.items() if pvalue < alpha}
    # a line that turns also has a direction on the whole: the turn is the news
    for name in ("turns", "direction", "differs"):
        if name in shown and abs(shown[name]) >= min_effect:
            word = name
            if name == "direction":
                word = "rises" if shown[name] > 0 else "falls"
            return word, asked[name][0]
    smallest = min(pvalue for pvalue, _ in asked.values())
    return ("tiny" if shown else "not_shown"), smallest


def univariate_auc(  # ruff: ignore[too-many-arguments]
    X: pd.DataFrame,
    y: Any,
    *,
    groups: Any = None,
    schema: FeatureSchema | None = None,
    pos_label: Any = None,
    n_bins: int | None = None,
    ci: float = 0.95,
    min_count: int | None = None,
    min_events: int = 5,
    min_effect: float = 0.02,
) -> UnivariateAUCResult:
    """
    Measure what each column alone tells about a yes/no target.

    Parameters
    ----------
    X : pandas.DataFrame
        The columns, one row per case. Leave the target out of it.
    y : array-like of shape (n_rows,)
        The target with two classes and without empty cells. A Series must have
        the index of ``X``.
    groups : str, array-like of shape (n_rows,) or None, default=None
        Which rows belong together, such as the customer of each row: a column of
        ``X``, or one value per row. None takes the column with the role ``group`` of
        the schema, and without one every row stands alone.
    schema : FeatureSchema or None, default=None
        Kinds and roles of the columns; profiled from ``X`` when None. Only its
        ``role="feature"`` columns are measured.
    pos_label : int, float, bool, str or None, default=None
        The class whose rate is measured ("yes"). None means 1, for the classes
        ``{0, 1}``, ``{-1, 1}`` and ``{False, True}``; others need it.
    n_bins : int or None, default=None
        Most buckets of a continuous number, beside those of its frequent values.
        None takes ``drift.n_bins`` of the policy of the schema.
    ci : float, default=0.95
        Level of the intervals. The words are judged at the level ``1 - ci``.
    min_count : int or None, default=None
        Fewest rows of a bucket, or fewest groups of usual size when ``groups`` are
        given. None takes ``drift.min_count`` of that policy.
    min_events : int, default=5
        Fewest rows of the rarer class that a bucket must expect. With few of them
        there are fewer buckets. When ``groups`` are given, it is also the fewest
        groups of each class: yes rows that nearly all belong to three customers are
        three proofs, and every word is ``too_few``.
    min_effect : float, default=0.02
        Smallest distance from an AUC of 0.5 that gets a direction.

    Returns
    -------
    UnivariateAUCResult
        With these attributes:

        table : pandas.DataFrame
            One row per column, the largest ``auc_buckets`` first: ``feature``,
            ``kind``, ``n``, ``n_missing``, ``auc`` with its interval ``auc_low``
            and ``auc_high``, ``auc_buckets``, ``direction``,
            ``pvalue_adjusted``, the same for "is the cell empty" as
            ``missing_direction`` and ``missing_pvalue_adjusted``,
            ``rate_if_missing``, ``lift_if_missing`` and ``note``.
        buckets : pandas.DataFrame
            One row per column and bucket: ``feature``, ``bucket``, ``label``,
            ``missing``, ``low``, ``high``, ``typical`` (the median), ``n``,
            ``n_positive``, ``rate`` with its interval ``rate_low`` and
            ``rate_high``, and ``lift`` (rate divided by the rate of all rows).
        left_out : dict of str to str
            Columns that were not measured, and why.

    Raises
    ------
    TypeError
        If ``X`` is not a DataFrame, or an option has the wrong type.
    KeyError
        If ``X`` misses a column of the schema, or that of the groups.
    ValueError
        If ``groups`` do not fit ``X``, have empty cells or are only one; if ``y``
        does not fit ``X``, has empty cells or not exactly two classes, or
        needs ``pos_label``; if an option is out of its range; or if a column does
        not hold what the schema says.

    See Also
    --------
    plot_univariate_auc : Draw the strongest columns.
    analysis_plan : Which plots and tests fit each column.
    ReferenceProfile : Whether columns have changed since the training.

    Notes
    -----
    **User note.** ``direction`` is one of these words:

    ``rises``, ``falls``
        More of it goes with more yes, or with fewer.
    ``turns``
        The rate neither only rises nor only falls, such as risk at both ends. It
        goes before the two above.
    ``differs``
        The buckets differ without a clear order. For words it is the only one.
    ``tiny``
        Not by luck, but its measured size is below ``min_effect``.
    ``not_shown``
        Nothing beyond luck. It does **not** mean that there is no effect: two
        columns can say nothing alone and everything together (see the example).
    ``too_few``
        Nothing to compare: not enough rows, or not enough of the rarer class, for
        two buckets, or all rows with a value are of one class (then see
        ``missing_direction``).

    ``missing_direction`` uses the same words for "is the cell empty": ``rises``
    means more yes among the empty cells. A column without any has no word there.

    An AUC near 0 or 1 is very strong, or known only after the target: ask when the
    value was written. ``note`` says ``complete_separation`` when no yes row and no
    no row share a value or bucket, also when only the empty cells tell them apart.

    **Several rows for one customer, patient or machine?** Then pass ``groups``. Ten
    rows of one customer are no ten proofs. In a trial with 300 customers of ten rows,
    columns that say nothing got a direction in every table without it, and in 2% to
    6% of the tables with it. The rates and the AUC stay the same; the intervals are
    wider, and there are fewer buckets.

    The strongest columns were chosen with these rows, so they look a little better
    here than on new rows. To choose columns for a model, do it inside each fold.

    Were some of the no rows left out on purpose, to balance the table? Then the
    rates are not those of the real world. The AUC stays the same.

    Whole numbers that are only names, such as a customer number, are measured like
    any number unless the policy gives them the role ``identifier``. Free text that
    repeats is measured by word unless its kind is ``text``.

    **Developer note.** The p-values are corrected with Holm's method over all
    questions of all columns. A direction has to pass two tests, DeLong's and the
    rank-sum test: the first is too sure when a rare value has no yes row by luck,
    the second when one class only spreads wider. The interval of ``auc`` is
    DeLong's [1]_ on the log-odds scale, that of a rate is Wilson's [2]_. With 10 yes
    rows and an AUC of 0.98, the first holds the truth in about 86% of the cases, not
    in 95%.
    ``auc_buckets`` has no interval: the obvious one, DeLong's around it, held the
    truth in only 77% to 93%.

    Every bucket has at least ``min_count`` rows, so no name of a bucket is the value
    of one single row; the first and the last one are open. Only the bucket of the
    empty cells can be smaller.

    References
    ----------
    .. [1] DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988).
       Comparing the areas under two or more correlated receiver operating
       characteristic curves: a nonparametric approach. Biometrics, 44(3),
       837-845.
    .. [2] Brown, L. D., Cai, T. T., and DasGupta, A. (2001). Interval estimation
       for a binomial proportion. Statistical Science, 16(2), 101-133.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from scikitplot.feature_selection import univariate_auc
    >>> rng = np.random.default_rng(0)
    >>> yes = rng.random(4000) < 0.2
    >>> X = pd.DataFrame(
    ...     {
    ...         "debt": rng.normal(size=4000) + yes,
    ...         "pressure": rng.normal(size=4000) * (1 + 1.5 * yes),
    ...         "shoe_size": rng.normal(size=4000),
    ...     }
    ... )
    >>> result = univariate_auc(X, yes)
    >>> result.table.set_index("feature")["direction"].to_dict()
    {'debt': 'rises', 'pressure': 'turns', 'shoe_size': 'not_shown'}

    Two columns that say nothing alone, and everything together:

    >>> pair = pd.DataFrame(rng.normal(size=(4000, 2)), columns=["a", "b"])
    >>> both = univariate_auc(pair, (pair["a"] > 0) ^ (pair["b"] > 0))
    >>> both.table["direction"].tolist()
    ['not_shown', 'not_shown']
    """
    X = check_frame(X)
    if not len(X):
        raise ValueError("X has no rows")
    ci, min_effect, min_events, n_bins, min_count = _check_options(
        ci, min_effect, min_events, n_bins, min_count
    )
    if schema is None:
        schema = profile_features(X)
    elif not isinstance(schema, FeatureSchema):
        raise TypeError(f"schema must be a FeatureSchema, got {type(schema).__name__}")
    absent = [name for name in schema.feature_names if name not in X.columns]
    if absent:
        raise KeyError(f"X does not have the columns {absent[:5]!r} of the schema")
    positive = _positive_rows(X, y, pos_label)
    together, group_column = _find_groups(X, groups, schema)
    policy = schema.policy.drift
    n_bins = policy.n_bins if n_bins is None else n_bins
    min_count = policy.min_count if min_count is None else min_count

    total, n_positive = len(X), int(positive.sum())
    rarer = min(n_positive, total - n_positive)
    fewest = max(min_count, -(-min_events * total // rarer))
    if together is not None:
        fewest = math.ceil(fewest * together.size)
        fewest = max(fewest, _fewest_for_events(positive, together, min_events))
    left_out: dict[str, str] = {}
    columns: list[_Column] = []
    for name in schema.feature_names:
        measured: _Column | str | None = (
            "groups" if name == group_column else _why_not(schema[name], X[name])
        )
        if measured is None:
            measured = _measure(
                X[name],
                positive,
                together,
                name=name,
                kind=schema[name].kind,
                policy=policy,
                n_bins=n_bins,
                fewest=fewest,
                ci=ci,
            )
        if isinstance(measured, str):
            left_out[name] = measured
        else:
            columns.append(measured)

    asked = [_questions(c, n_positive, total, fewest) for c in columns]
    adjusted = iter(_holm([p for one in asked for p, _ in one.values()]).tolist())
    asked = [{k: (next(adjusted), size) for k, (_, size) in q.items()} for q in asked]
    rows, parts = [], []
    for column, questions in zip(columns, asked):
        frame = _bucket_frame(column, n_positive / total, ci)
        parts.append(frame)
        rows.append(
            _table_row(column, questions, frame, alpha=1 - ci, min_effect=min_effect)
        )
    table = pd.DataFrame(rows, columns=_TABLE_COLUMNS)
    order = np.lexsort(
        (
            -(table["auc"].astype(float) - 0.5).abs().fillna(0.0),
            -table["auc_buckets"].astype(float).fillna(0.0),
        )
    )
    table = table.iloc[order].reset_index(drop=True)
    buckets = (
        pd.concat([parts[i] for i in order], ignore_index=True)
        if parts
        else pd.DataFrame(columns=_BUCKET_COLUMNS)
    )
    return UnivariateAUCResult(
        table=table,
        buckets=buckets,
        left_out=left_out,
        n_rows=total,
        n_positive=n_positive,
        n_groups=total if together is None else together.count,
        min_rows=fewest,
        ci=ci,
        min_effect=min_effect,
    )


def _bucket_frame(column: _Column, base_rate: float, ci: float) -> pd.DataFrame:
    """Return the rows of one column in the table of buckets."""
    b = column.buckets
    labels, low, high, typical = b.labels, b.low, b.high, b.typical
    yes, rows = b.yes, b.rows
    missing = [False] * len(labels)
    if column.n_missing:
        labels, missing = [*labels, _MISSING], [*missing, True]
        low, high, typical = ([*part, _NAN] for part in (low, high, typical))
        yes = np.append(yes, column.missing_yes)
        rows = np.append(rows, column.n_missing)
    effects = column.effects[: len(rows)]
    rate_low, rate_high = _wilson(yes / effects, rows / effects, ci)
    return pd.DataFrame(
        {
            "feature": column.name,
            "bucket": np.arange(len(labels)),
            "label": labels,
            "missing": missing,
            "low": low,
            "high": high,
            "typical": typical,
            "n": rows,
            "n_positive": yes,
            "rate": yes / rows,
            "rate_low": rate_low,
            "rate_high": rate_high,
            "lift": yes / rows / base_rate,
        },
        columns=_BUCKET_COLUMNS,
    )


def _table_row(
    column: _Column,
    asked: dict[str, tuple[float, float]],
    buckets: pd.DataFrame,
    *,
    alpha: float,
    min_effect: float,
) -> dict[str, Any]:
    """Return the row of one column in the table of columns."""
    values = {name: asked[name] for name in asked if name != "missing"}
    word, pvalue = _word(values, alpha=alpha, min_effect=min_effect)
    empty_word, empty_pvalue, rate, lift = None, _NAN, _NAN, _NAN
    if column.n_missing:
        empty = {"direction": asked["missing"]} if "missing" in asked else {}
        empty_word, empty_pvalue = _word(empty, alpha=alpha, min_effect=min_effect)
        rate, lift = buckets["rate"].iloc[-1], buckets["lift"].iloc[-1]
    several = len(buckets) > 1
    all_rows = buckets["n"].to_numpy()
    return {
        "feature": column.name,
        "kind": column.kind,
        "n": int(column.buckets.rows.sum()),
        "n_missing": column.n_missing,
        "auc": column.auc[0],
        "auc_low": column.auc[1],
        "auc_high": column.auc[2],
        "auc_buckets": (
            _bucket_auc(
                buckets["n_positive"].to_numpy(),
                all_rows,
                _mean_effect(column.effects[: len(all_rows)], all_rows),
            )
            if several
            else _NAN
        ),
        "direction": word,
        "pvalue_adjusted": pvalue,
        "missing_direction": empty_word,
        "missing_pvalue_adjusted": empty_pvalue,
        "rate_if_missing": rate,
        "lift_if_missing": lift,
        "note": ", ".join(column.notes),
    }
