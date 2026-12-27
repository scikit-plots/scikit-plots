# scikitplot/stats/_model_comparison.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for whether classifiers differ on the same samples.

Every model predicts the same test samples, so their results are paired. These
tests use the pairs: a sample that all models get right (or wrong) says nothing
about which one is better.

==============================  ===============================================
Question                        Function
==============================  ===============================================
Do 2 models differ in accuracy  :py:func:`~.mcnemar_test`
Do 3 or more models             :py:func:`~.cochran_q_test`
Do 2 models differ in ROC AUC   :py:func:`~.delong_test`
==============================  ===============================================
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite, sqrt
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from scipy import stats as _stats

if TYPE_CHECKING:
    from typing import Any

    from numpy.typing import ArrayLike

__all__ = [
    "cochran_q_test",
    "delong_test",
    "mcnemar_test",
]

_MCNEMAR_METHODS = ("exact", "asymptotic")


# Compared by identity (eq=False): the generated ``==`` would compare the arrays
# and raise "truth value of an array is ambiguous".
@dataclass(frozen=True, eq=False)
class McNemarResult:
    """Result of :py:func:`~.mcnemar_test`; its docstring describes the fields."""

    statistic: float
    pvalue: float
    table: np.ndarray
    method: str


@dataclass(frozen=True, eq=False)
class CochranQResult:
    """Result of :py:func:`~.cochran_q_test`; its docstring describes the fields."""

    statistic: float
    pvalue: float
    df: int
    n_correct: np.ndarray
    n_discordant: int


@dataclass(frozen=True, eq=False)
class DeLongResult:
    """Result of :py:func:`~.delong_test`; its docstring describes the fields."""

    statistic: float
    pvalue: float
    auc: np.ndarray
    covariance: np.ndarray


def _column(values: ArrayLike, name: str, hint: str) -> np.ndarray:
    """
    Return one value per sample as a 1-D array without missing values.

    Parameters
    ----------
    values : array-like
        The values given by the caller.
    name : str
        Name of the argument, for the messages.
    hint : str
        What to pass instead, when ``values`` is not 1-D.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        The values, in the dtype they have.

    Raises
    ------
    ValueError
        If ``values`` is not 1-D, is empty or has missing values.
    """
    # Not at the top: importing pandas costs more than importing this package.
    from pandas import isna  # noqa: PLC0415

    column = np.asarray(values)
    if column.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {column.shape}. {hint}")
    if column.size == 0:
        raise ValueError(f"{name} is empty: at least one sample is needed.")
    n_missing = int(np.count_nonzero(isna(column)))
    if n_missing:
        raise ValueError(
            f"{name} has {n_missing} missing value(s). "
            "Remove these samples from every argument."
        )
    return column


def _check_length(y_true: np.ndarray, column: np.ndarray, name: str) -> None:
    """
    Raise when a column does not have one value for each sample.

    Parameters
    ----------
    y_true : numpy.ndarray of shape (n_samples,)
        True labels.
    column : numpy.ndarray of shape (n_values,)
        Labels or scores of one model.
    name : str
        Name of the argument, for the message.

    Raises
    ------
    ValueError
        If the lengths differ.
    """
    if column.size != y_true.size:
        raise ValueError(
            f"y_true has {y_true.size} samples, but {name} has {column.size}."
        )


def _value_kind(column: np.ndarray) -> str | None:
    """
    Return the one kind that all values of a column have.

    Parameters
    ----------
    column : numpy.ndarray of shape (n_samples,)
        Values without missing ones.

    Returns
    -------
    {"text", "bytes", "number", None}
        ``"number"`` for real numbers only. ``None`` for every other type, such
        as dates, and for a mix of kinds.
    """
    if column.dtype.kind in "biuf":
        return "number"
    if column.dtype.kind in "US":
        return "text" if column.dtype.kind == "U" else "bytes"
    if column.dtype.kind == "O":
        number = (Real, Decimal, np.bool_)
        for kind, types in (("text", str), ("bytes", bytes), ("number", number)):
            if all(isinstance(value, types) for value in column):
                return kind
    return None


def _is_whole(column: np.ndarray) -> bool:
    """
    Tell whether numeric labels are all whole numbers.

    Parameters
    ----------
    column : numpy.ndarray of shape (n_samples,)
        Values of one kind, as :py:func:`_value_kind` tells it.

    Returns
    -------
    bool
        ``True`` also for text. ``False`` if a value is infinite.
    """
    if column.dtype.kind == "f":
        return bool(np.all(np.isfinite(column) & (column == np.floor(column))))
    if column.dtype.kind == "O":
        # A table with one text column has this dtype in every column, and so
        # have decimals from a database.
        return all(
            isinstance(value, Integral) or (isfinite(value) and value % 1 == 0)
            for value in column
            if isinstance(value, (Real, Decimal))
        )
    return True


def _label_kind(column: np.ndarray, name: str) -> str:
    """
    Return the kind of the labels, and refuse those that cannot be compared.

    Parameters
    ----------
    column : numpy.ndarray of shape (n_samples,)
        Labels without missing values.
    name : str
        Name of the argument, for the message.

    Returns
    -------
    {"text", "bytes", "number"}
        The kind that all labels have.

    Raises
    ------
    TypeError
        If the labels are of another type, such as dates, or of several kinds.
    """
    kind = _value_kind(column)
    if kind is None:
        raise TypeError(
            f"{name} must have labels that are all numbers or all text, got other "
            f"values or a mix (dtype {column.dtype}). Give every argument the same "
            "names or codes for the classes."
        )
    return kind


def _correct(y_true: ArrayLike, predictions: dict[str, ArrayLike]) -> np.ndarray:
    """
    Tell which samples each model gets right.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels.
    predictions : dict of str to array-like of shape (n_samples,)
        Predicted labels of each model, by the name of its argument.

    Returns
    -------
    numpy.ndarray of bool of shape (n_models, n_samples)
        ``True`` where the prediction is the true label.

    Raises
    ------
    TypeError
        If labels are neither all numbers nor all text, or if those of a model
        cannot be equal to the true ones, such as ``"1"`` and ``1``.
    ValueError
        If an argument is not 1-D, is empty, has missing values or another
        length than ``y_true``, or if a model gives scores in place of labels.
    """
    hint = "Pass one label per sample."
    truth = _column(y_true, "y_true", hint)
    truth_kind = _label_kind(truth, "y_true")
    rows = []
    for name, values in predictions.items():
        column = _column(
            values, name, "Pass one label per sample, each model as its own argument."
        )
        _check_length(truth, column, name)
        kind = _label_kind(column, name)
        # Without these two checks every sample would count as wrong: a tiny
        # p-value beside a model with fitting labels, and 1 beside another
        # model with the same mistake.
        if kind != truth_kind:
            raise TypeError(
                f"y_true has {truth_kind} labels, but {name} has {kind} labels, "
                "so no prediction can be right. Give both the same type."
            )
        if not _is_whole(column) and _is_whole(truth):
            raise ValueError(
                f"{name} has numbers that are not whole, so it looks like scores. "
                "Pass the predicted labels, or compare the scores with delong_test."
            )
        rows.append(np.asarray(truth == column, dtype=bool))
    return np.stack(rows)


def mcnemar_test(
    y_true: ArrayLike,
    y_pred_a: ArrayLike,
    y_pred_b: ArrayLike,
    *,
    method: str = "exact",
) -> McNemarResult:
    r"""
    Test whether two classifiers have the same accuracy, on the same samples.

    McNemar's test looks only at the samples where one model is right and the
    other is wrong. If both are equally good, each of these is as likely to
    favour one model as the other.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels: numbers or text, with any number of classes.
    y_pred_a, y_pred_b : array-like of shape (n_samples,)
        Labels predicted by each model, in the same order as ``y_true``.
    method : {"exact", "asymptotic"}, default="exact"
        ``"exact"`` uses the binomial distribution and is valid for any number
        of samples. ``"asymptotic"`` uses the chi-square distribution with one
        degree of freedom; it needs about 25 samples on which the models
        disagree.

    Returns
    -------
    McNemarResult
        With these attributes:

        statistic : float
            For ``"exact"``, the smaller of the two counts of samples that only
            one model gets right. For ``"asymptotic"``, the chi-square value.
        pvalue : float
            Two-sided p-value. It is 1 when the models never disagree.
        table : numpy.ndarray of shape (2, 2)
            Number of samples: ``[[both right, only a right],
            [only b right, both wrong]]``.
        method : str
            The method used.

    Raises
    ------
    TypeError
        If labels are neither all numbers nor all text, or if the predicted
        ones cannot be equal to the true ones, such as ``"1"`` and ``1``.
    ValueError
        If ``method`` is unknown; if an argument is not 1-D, is empty, has
        missing values or another length than ``y_true``; or if a model gives
        scores in place of labels.

    See Also
    --------
    cochran_q_test : Three or more models at once.
    delong_test : Two models by their ROC AUC, from scores.

    Notes
    -----
    **User notes.** Use samples that no model was trained on. A large p-value
    does not show that the models are equal: with few samples on which they
    disagree, a real difference stays hidden. Comparing many pairs of models
    finds a small p-value by chance; begin with :py:func:`~.cochran_q_test`, or
    correct the p-values for the number of pairs.

    Every model must use the labels of ``y_true``. One that says -1 where
    ``y_true`` says 0, as the outlier detectors of scikit-learn do, is counted
    as wrong there.

    With :math:`b` samples that only the first model gets right and :math:`c`
    that only the second gets right, the statistic of ``"asymptotic"`` is
    :math:`(b - c)^2 / (b + c)`.

    **Developer notes.** There is no option for a continuity correction. It
    makes the chi-square value imitate the exact test, which is the default
    here.

    References
    ----------
    .. [1] McNemar, Q. (1947). Note on the sampling error of the difference
       between correlated proportions or percentages. Psychometrika, 12(2),
       153-157.

    Examples
    --------
    >>> from scikitplot.stats import mcnemar_test
    >>> y_true = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    >>> model_a = [1, 1, 1, 1, 1, 1, 0, 0, 0, 1]
    >>> model_b = [0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    >>> result = mcnemar_test(y_true, model_a, model_b)
    >>> result.table.tolist()
    [[4, 5], [0, 1]]
    >>> round(result.pvalue, 4)
    0.0625

    The first model is right five times where the second is wrong, never the
    other way round. That is not yet enough to call them different at the 5%
    level.
    """
    if method not in _MCNEMAR_METHODS:
        raise ValueError(f"method must be one of {_MCNEMAR_METHODS}, got {method!r}.")
    right_a, right_b = _correct(y_true, {"y_pred_a": y_pred_a, "y_pred_b": y_pred_b})
    only_a = int(np.count_nonzero(right_a & ~right_b))
    only_b = int(np.count_nonzero(right_b & ~right_a))
    both = int(np.count_nonzero(right_a & right_b))
    table = np.array(
        [[both, only_a], [only_b, right_a.size - both - only_a - only_b]],
        dtype=np.int64,
    )
    n_discordant = only_a + only_b
    if method == "exact":
        statistic = float(min(only_a, only_b))
        # Twice the smaller tail; both tails hold the middle when only_a == only_b.
        pvalue = min(1.0, 2.0 * float(_stats.binom.cdf(statistic, n_discordant, 0.5)))
    else:
        # No disagreement is no evidence of a difference: 0 / 0 is read as 0.
        statistic = (only_a - only_b) ** 2 / n_discordant if n_discordant else 0.0
        pvalue = float(_stats.chi2.sf(statistic, 1))
    return McNemarResult(statistic, pvalue, table, method)


def cochran_q_test(y_true: ArrayLike, *y_preds: ArrayLike) -> CochranQResult:
    r"""
    Test whether several classifiers have the same accuracy, on the same samples.

    Cochran's Q test asks one question about all models at once. A small
    p-value says that at least one of them differs, not which one.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels: numbers or text, with any number of classes.
    *y_preds : array-like of shape (n_samples,)
        Labels predicted by each model, one argument per model, in the same
        order as ``y_true``. At least two models.

    Returns
    -------
    CochranQResult
        With these attributes:

        statistic : float
            Cochran's Q.
        pvalue : float
            From the chi-square distribution. It is 1 when the models never
            disagree.
        df : int
            Degrees of freedom: the number of models minus one.
        n_correct : numpy.ndarray of shape (n_models,)
            Number of samples that each model gets right.
        n_discordant : int
            Number of samples that some models get right and others wrong.

    Raises
    ------
    TypeError
        If labels are neither all numbers nor all text, or if the predicted
        ones cannot be equal to the true ones, such as ``"1"`` and ``1``.
    ValueError
        If there are fewer than two models; if an argument is not 1-D, is
        empty, has missing values or another length than ``y_true``; or if a
        model gives scores in place of labels.

    See Also
    --------
    mcnemar_test : Two models, also with an exact p-value.

    Notes
    -----
    **User notes.** The p-value is an approximation for many samples. Do not
    rely on it when ``n_discordant`` times the number of models is below about
    24. After a small p-value, compare the pairs with
    :py:func:`~.mcnemar_test` and correct for the number of pairs.

    Every model must use the labels of ``y_true``: a class with another name or
    code is counted as wrong.

    For :math:`k` models, let :math:`G_j` be the number of samples that model
    :math:`j` gets right, :math:`L_i` the number of models that get sample
    :math:`i` right, and :math:`T` the sum of either:

    .. math::

        Q = \frac{(k - 1) \left(k \sum_j G_j^2 - T^2\right)}
                 {k T - \sum_i L_i^2}

    **Developer notes.** With two models, Q is the ``"asymptotic"`` statistic
    of :py:func:`~.mcnemar_test`. Both sums are Python integers, so Q is
    rounded once, in the division.

    References
    ----------
    .. [1] Cochran, W. G. (1950). The comparison of percentages in matched
       samples. Biometrika, 37(3/4), 256-266.

    Examples
    --------
    >>> from scikitplot.stats import cochran_q_test
    >>> y_true = [1] * 12
    >>> model_a = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    >>> model_b = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1]
    >>> model_c = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    >>> result = cochran_q_test(y_true, model_a, model_b, model_c)
    >>> result.n_correct.tolist()
    [10, 8, 2]
    >>> round(result.statistic, 4), result.df
    (11.5556, 2)
    >>> round(result.pvalue, 4)
    0.0031
    """
    n_models = len(y_preds)
    if n_models < 2:  # noqa: PLR2004
        raise ValueError(
            f"At least two models are needed, got {n_models}. Pass each model as its "
            "own argument; for one array with a column per model, *y_preds.T."
        )
    right = _correct(
        y_true, {f"y_preds[{index}]": pred for index, pred in enumerate(y_preds)}
    )
    per_model = [int(count) for count in np.count_nonzero(right, axis=1)]
    per_sample = np.count_nonzero(right, axis=0)
    total = sum(per_model)
    numerator = n_models * sum(count**2 for count in per_model) - total**2
    denominator = n_models * total - int(np.sum(per_sample.astype(np.int64) ** 2))
    # No disagreement is no evidence of a difference: 0 / 0 is read as 0.
    statistic = (n_models - 1) * numerator / denominator if denominator else 0.0
    return CochranQResult(
        statistic=statistic,
        pvalue=float(_stats.chi2.sf(statistic, n_models - 1)),
        df=n_models - 1,
        n_correct=np.array(per_model, dtype=np.int64),
        n_discordant=int(np.count_nonzero((per_sample > 0) & (per_sample < n_models))),
    )


def _positive_mask(y_true: ArrayLike, pos_label: Any) -> np.ndarray:
    """
    Tell which samples are positive.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels with two classes.
    pos_label : int, float, bool, str or None
        Label of the positive class, or ``None`` for 1.

    Returns
    -------
    numpy.ndarray of bool of shape (n_samples,)
        ``True`` for the positive class.

    Raises
    ------
    ValueError
        If ``y_true`` is not 1-D, is empty, has missing values, has not exactly
        two classes, or has fewer than two samples of one class; or if
        ``pos_label`` is not one of the classes, or is needed and not given.
    """
    truth = _column(y_true, "y_true", "Pass one label per sample.")
    classes = list(dict.fromkeys(truth.tolist()))
    if len(classes) != 2:  # noqa: PLR2004
        raise ValueError(
            f"y_true must have exactly two classes, got {len(classes)}. "
            "For one class against the others, pass y_true == that_class."
        )
    if pos_label is None:
        if not (set(classes) <= {0, 1} or set(classes) <= {-1, 1}):
            raise ValueError(
                f"y_true has the classes {classes}: say with pos_label which one "
                "gets the high scores."
            )
        pos_label = 1
    elif pos_label not in classes:
        raise ValueError(
            f"pos_label={pos_label!r} is not one of the classes {classes}."
        )
    positive = np.asarray(truth == pos_label, dtype=bool)
    n_positive = int(np.count_nonzero(positive))
    if min(n_positive, positive.size - n_positive) < 2:  # noqa: PLR2004
        raise ValueError(
            "At least two samples of each class are needed, got "
            f"{n_positive} positive and {positive.size - n_positive} negative."
        )
    return positive


def _scores(values: ArrayLike, name: str, y_true: np.ndarray) -> np.ndarray:
    """
    Return the scores of one model as numbers.

    Parameters
    ----------
    values : array-like of shape (n_samples,)
        The scores given by the caller.
    name : str
        Name of the argument, for the messages.
    y_true : numpy.ndarray of shape (n_samples,)
        One value per sample, for the length.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        The scores, in the dtype they have, so that no two of them become equal.

    Raises
    ------
    TypeError
        If the scores are not real numbers.
    ValueError
        If ``values`` is not 1-D, is empty, has missing values or another
        length than ``y_true``.
    """
    column = _column(
        values, name, "Pass the scores of the positive class, such as proba[:, 1]."
    )
    _check_length(y_true, column, name)
    # A column of type object stays one: as floats, two large whole numbers or
    # two decimals can become equal, and that would be a tie.
    if _value_kind(column) != "number":
        raise TypeError(f"{name} must be real numbers, got dtype {column.dtype}.")
    return column


def _doubled_wins(scores: np.ndarray, others: np.ndarray) -> np.ndarray:
    """
    Count for each score how many of the others are lower; a tie counts half.

    Parameters
    ----------
    scores, others : numpy.ndarray
        Scores of the two classes.

    Returns
    -------
    numpy.ndarray of int64
        Twice the count, so that a tie stays a whole number.
    """
    ordered = np.sort(others)
    lower = np.searchsorted(ordered, scores, side="left")
    lower_or_equal = np.searchsorted(ordered, scores, side="right")
    return (lower + lower_or_equal).astype(np.int64)


def delong_test(
    y_true: ArrayLike,
    y_score_a: ArrayLike,
    y_score_b: ArrayLike,
    *,
    pos_label: Any = None,
) -> DeLongResult:
    r"""
    Test whether two classifiers have the same ROC AUC, on the same samples.

    DeLong's test compares the areas under two ROC curves and takes into
    account that both come from the same samples.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True labels with two classes, and at least two samples of each.
    y_score_a, y_score_b : array-like of shape (n_samples,)
        Scores of each model, in the same order as ``y_true``: higher means more
        likely positive. Only their order counts, so probabilities can be
        compared with the values of a decision function.
    pos_label : int, float, bool, str or None, default=None
        Label of the positive class. ``None`` means 1, for the labels
        ``{0, 1}``, ``{-1, 1}`` and ``{False, True}``; other labels need it.

    Returns
    -------
    DeLongResult
        With these attributes:

        statistic : float
            The difference of the areas divided by its standard error (z). It
            is positive when the first model has the larger area.
        pvalue : float
            Two-sided, from the normal distribution. It is 1 when the two areas
            are equal.
        auc : numpy.ndarray of shape (2,)
            ROC AUC of each model.
        covariance : numpy.ndarray of shape (2, 2)
            Estimated covariance matrix of the two areas.

    Raises
    ------
    TypeError
        If the scores are not real numbers.
    ValueError
        If an argument is not 1-D, is empty, has missing values or another
        length than ``y_true``; if ``y_true`` has not exactly two classes, or
        fewer than two samples of one class; or if ``pos_label`` is not one of
        the classes, or is needed and not given.

    Warns
    -----
    RuntimeWarning
        If the areas differ, but their difference has no estimated variance,
        such as a model that separates the classes perfectly and one that gives
        every sample the same score. ``statistic`` and ``pvalue`` are then NaN.

    See Also
    --------
    mcnemar_test : Two models by their accuracy, from labels.
    :py:func:`sklearn.metrics.roc_auc_score` : The area for one model.

    Notes
    -----
    **User notes.** Use samples that no model was trained on. The p-value is an
    approximation for many samples. When an area is close to 1 and one class has
    few samples, it tends to be too large, so a real difference can stay hidden.

    **Developer notes.** The wins of each score over the scores of the other
    class are counted as whole numbers, so the areas are rounded once. The
    variance is computed from the differences between the two models, not from
    ``covariance``: for two models that are almost equal, the difference of its
    entries would keep only rounding errors. Time grows with
    :math:`n \log n`, memory with :math:`n`.

    References
    ----------
    .. [1] DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988).
       Comparing the areas under two or more correlated receiver operating
       characteristic curves: a nonparametric approach. Biometrics, 44(3),
       837-845.

    Examples
    --------
    >>> from scikitplot.stats import delong_test
    >>> y_true = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    >>> model_a = [0.1, 0.2, 0.3, 0.4, 0.7, 0.5, 0.6, 0.8, 0.9, 0.9]
    >>> model_b = [0.1, 0.6, 0.3, 0.7, 0.8, 0.2, 0.5, 0.4, 0.9, 0.7]
    >>> result = delong_test(y_true, model_a, model_b)
    >>> result.auc.tolist()
    [0.92, 0.54]
    >>> round(result.statistic, 4), round(result.pvalue, 4)
    (2.2392, 0.0251)
    """
    positive = _positive_mask(y_true, pos_label)
    models = [
        _scores(y_score_a, "y_score_a", positive),
        _scores(y_score_b, "y_score_b", positive),
    ]
    n_positive = int(np.count_nonzero(positive))
    n_negative = positive.size - n_positive
    # One row per model. A negative "wins" over the positives that it is not
    # below, so its row counts against the area: covariances do not change.
    wins_positive = np.stack([_doubled_wins(s[positive], s[~positive]) for s in models])
    wins_negative = np.stack([_doubled_wins(s[~positive], s[positive]) for s in models])
    totals = [int(total) for total in wins_positive.sum(axis=1)]
    n_pairs_doubled = 2 * n_positive * n_negative
    scale_positive = 4.0 * n_negative**2 * n_positive
    scale_negative = 4.0 * n_positive**2 * n_negative
    covariance = np.cov(wins_positive) / scale_positive
    covariance += np.cov(wins_negative) / scale_negative
    difference = (totals[0] - totals[1]) / n_pairs_doubled
    variance = np.var(wins_positive[0] - wins_positive[1], ddof=1) / scale_positive
    variance += np.var(wins_negative[0] - wins_negative[1], ddof=1) / scale_negative
    if totals[0] == totals[1]:
        # Also for a variance of 0, two models with the same order: 0 / 0 is
        # read as 0, because there is no evidence of a difference.
        statistic = 0.0
    elif variance > 0.0:
        statistic = difference / sqrt(variance)
    else:
        warnings.warn(
            "delong_test: the areas differ, but the variance of their difference "
            "is estimated as 0, so there is no p-value. More samples may help.",
            RuntimeWarning,
            stacklevel=2,
        )
        statistic = float("nan")
    return DeLongResult(
        statistic=statistic,
        pvalue=2.0 * float(_stats.norm.sf(abs(statistic))),
        auc=np.array([total / n_pairs_doubled for total in totals]),
        covariance=covariance,
    )
