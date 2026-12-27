"""Tests of :mod:`scikitplot.stats._model_comparison`.

Expected values come from the definitions, worked out with exact fractions, or
from a published table. None is a copy of what the functions returned.
"""

from __future__ import annotations

import dataclasses
import doctest
import enum
import math
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from .. import _model_comparison as mc

RTOL = 1e-10


@pytest.fixture(autouse=True)
def _a_warning_is_an_error():
    """Only the tests that expect a warning may cause one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def _paired(both, only_a, only_b, none):
    """Labels of two models that give this table; the true label is always 1."""
    model_a = np.repeat([1, 1, 0, 0], [both, only_a, only_b, none])
    model_b = np.repeat([1, 0, 1, 0], [both, only_a, only_b, none])
    return np.ones_like(model_a), model_a, model_b


# --- the definitions, with exact fractions -----------------------------------


def _exact_mcnemar_pvalue(only_a, only_b):
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def _cochran_q(right):
    """Q from the squared distances of the model totals to their mean."""
    k = len(right)
    totals = [sum(row) for row in right]
    mean = Fraction(sum(totals), k)
    per_sample = [sum(column) for column in zip(*right)]
    spread = sum((total - mean) ** 2 for total in totals)
    return Fraction(k * (k - 1)) * spread / sum(c * (k - c) for c in per_sample)


def _delong(y_true, scores):
    """Areas and covariance from every pair of a positive and a negative."""
    positive = [i for i, label in enumerate(y_true) if label]
    negative = [i for i, label in enumerate(y_true) if not label]
    m, n = len(positive), len(negative)

    def win(s, i, j):
        return Fraction(int(s[i] > s[j]) * 2 + int(s[i] == s[j]), 2)

    by_positive = [
        [sum(win(s, i, j) for j in negative) / n for i in positive] for s in scores
    ]
    by_negative = [
        [sum(win(s, i, j) for i in positive) / m for j in negative] for s in scores
    ]
    areas = [sum(row) / m for row in by_positive]

    def cov(rows, a, b):
        pairs = zip(rows[a], rows[b])
        return sum((x - areas[a]) * (y - areas[b]) for x, y in pairs) / (
            len(rows[a]) - 1
        )

    covariance = [
        [cov(by_positive, a, b) / m + cov(by_negative, a, b) / n for b in (0, 1)]
        for a in (0, 1)
    ]
    return areas, covariance


# --- McNemar -----------------------------------------------------------------


def test_mcnemar_gives_the_published_value():
    # Agresti (1990), Categorical Data Analysis, p. 350: 1600 people asked twice.
    # Published: chi-square 17.3559, p 3.099e-05. By the definition, 64**2 / 236.
    result = mc.mcnemar_test(*_paired(794, 150, 86, 570), method="asymptotic")
    assert result.table.tolist() == [[794, 150], [86, 570]]
    assert result.method == "asymptotic"
    assert round(result.statistic, 4) == 17.3559
    assert round(result.pvalue, 8) == 3.099e-05
    assert result.statistic == pytest.approx(float(Fraction(64**2, 236)), rel=RTOL)
    # With one degree of freedom the tail is erfc(sqrt(x / 2)).
    assert result.pvalue == pytest.approx(math.erfc(math.sqrt(512 / 59)), rel=RTOL)


@pytest.mark.parametrize("only_b", [0, 1, 4, 5, 6, 40, 86])
@pytest.mark.parametrize("only_a", [0, 1, 5, 6, 39, 150])
def test_mcnemar_exact_is_the_binomial_probability(only_a, only_b):
    result = mc.mcnemar_test(*_paired(3, only_a, only_b, 2))
    assert result.method == "exact"
    assert result.statistic == min(only_a, only_b)
    expected = float(_exact_mcnemar_pvalue(only_a, only_b))
    assert result.pvalue == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_mcnemar_without_disagreement_has_a_p_value_of_one(method):
    result = mc.mcnemar_test(*_paired(4, 0, 0, 3), method=method)
    assert (result.statistic, result.pvalue) == (0.0, 1.0)


@pytest.mark.parametrize("method", ["exact", "asymptotic"])
def test_mcnemar_does_not_depend_on_which_model_is_first(method):
    y_true, model_a, model_b = _paired(5, 9, 2, 1)
    one = mc.mcnemar_test(y_true, model_a, model_b, method=method)
    other = mc.mcnemar_test(y_true, model_b, model_a, method=method)
    assert (one.statistic, one.pvalue) == (other.statistic, other.pvalue)
    assert one.table.tolist() == other.table.T.tolist()


def test_mcnemar_refuses_an_unknown_method():
    with pytest.raises(ValueError, match=r"method must be one of .*'chi2'"):
        mc.mcnemar_test([1, 0], [1, 0], [1, 1], method="chi2")


# --- labels ------------------------------------------------------------------

TRUTH = ["cat", "dog", "cow", "cat", "dog"]
MODEL_A = ["cat", "dog", "cow", "dog", "cat"]
MODEL_B = ["cat", "cow", "dog", "cat", "dog"]
CODES = {"cat": 0, "dog": 1, "cow": 2}


@pytest.mark.parametrize(
    "convert",
    [
        list,
        np.array,
        lambda labels: np.array(labels, dtype=object),
        lambda labels: np.array(labels, dtype="S"),
        pd.Series,
        pd.Categorical,
        lambda labels: [CODES[label] for label in labels],
        lambda labels: np.array([CODES[label] for label in labels], dtype=np.float32),
        lambda labels: np.array([CODES[label] + 0.5 for label in labels]),
        lambda labels: pd.array([CODES[label] for label in labels], dtype="Int64"),
        lambda labels: [Decimal(CODES[label]) for label in labels],
    ],
    ids=[
        "list", "text", "object", "bytes", "series", "categorical", "int", "float",
        "not whole in y_true too", "nullable int", "decimal",
    ],
)  # fmt: skip
def test_labels_of_every_type_give_the_same_table(convert):
    result = mc.mcnemar_test(convert(TRUTH), convert(MODEL_A), convert(MODEL_B))
    assert result.table.tolist() == [[1, 2], [2, 0]]


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [([1, 0], [True, False]), ([1.0, 0.0], [1, 0]), ([1, "a"], ["1", "a"])],
    ids=["bool and int", "float and int", "a list that NumPy turns into text"],
)
def test_equal_labels_of_two_types_are_right(y_true, y_pred):
    assert mc.mcnemar_test(y_true, y_pred, y_pred).table.tolist() == [[2, 0], [0, 0]]


@pytest.mark.parametrize(
    ("y_true", "y_pred", "words"),
    [
        ([1, 0], ["1", "0"], "y_true has number labels, but y_pred_b has text labels"),
        (["1", "0"], [1, 0], "y_true has text labels, but y_pred_b has number labels"),
        (
            [b"1", b"0"],
            ["1", "0"],
            "y_true has bytes labels, but y_pred_b has text labels",
        ),
        (np.array(["1", "0"], dtype=object), [1, 0], "y_true has text labels"),
    ],
)
def test_labels_that_can_never_be_equal_are_refused(y_true, y_pred, words):
    with pytest.raises(TypeError, match=words):
        mc.mcnemar_test(y_true, y_true, y_pred)


class _Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


@pytest.mark.parametrize(
    "labels",
    [
        np.array(["2026-01-01", "2026-01-02"], dtype="M8[D]"),
        np.array(["2026-01-01", "2026-01-02"], dtype="M8[ns]"),
        np.array([1, "a"], dtype=object),
        np.array([0.5, "a"], dtype=object),
        list(_Colour),
        pd.Series([(0,), (1,)]),
        np.array([0j, 1j]),
    ],
    ids=[
        "days",
        "nanoseconds",
        "a mix",
        "a score and a text",
        "enum",
        "tuples",
        "complex",
    ],
)
def test_labels_that_are_neither_numbers_nor_text_are_refused(labels):
    # They can differ from an equal label of another type: the date of a table
    # and the same date as text would count as wrong in every sample.
    with pytest.raises(
        TypeError, match="y_true must have labels that are all numbers or all"
    ):
        mc.mcnemar_test(labels, [0, 1], [0, 1])
    with pytest.raises(
        TypeError, match=r"y_preds\[1\] must have labels that are all numbers"
    ):
        mc.cochran_q_test([0, 1], [0, 1], labels)


SCORES = [0.9, 0.2, 0.7]


@pytest.mark.parametrize(
    "scores",
    [
        SCORES,
        np.array(SCORES, dtype=np.float32),
        # One text column gives every column of the array the type object.
        pd.DataFrame({"name": ["a", "b", "c"], "score": SCORES}).to_numpy()[:, 1],
        [Decimal("0.9"), Decimal("0.2"), Decimal("0.7")],
        [Fraction(9, 10), Fraction(1, 5), Fraction(7, 10)],
        [1, 0, 0.7],
        np.array([1, 0, 0.7], dtype=object),
        [np.inf, -np.inf, np.inf],
        np.array([np.inf, -np.inf, np.inf], dtype=object),
    ],
    ids=[
        "list", "float32", "a table with text", "decimal", "fraction", "one of three",
        "one of three, object", "infinite", "infinite, object",
    ],
)  # fmt: skip
def test_scores_in_place_of_labels_are_refused(scores):
    with pytest.raises(
        ValueError, match="y_pred_b has numbers that are not whole.*delong_test"
    ):
        mc.mcnemar_test([1, 0, 1], [1, 0, 1], scores)
    with pytest.raises(
        ValueError, match=r"y_preds\[0\] has numbers that are not whole"
    ):
        mc.cochran_q_test(np.array([1, 0, 1], dtype=object), scores, [1, 0, 1])


@pytest.mark.parametrize(
    "missing",
    [
        [1.0, float("nan"), 0.0],
        [1, None, 0],
        ["a", None, "b"],
        pd.array([1, None, 0], dtype="Int64"),
        np.array(["2026-01-01", "NaT", "2026-01-02"], dtype="M8[D]"),
    ],
    ids=["nan", "none", "none in text", "pandas NA", "NaT"],
)
def test_missing_labels_are_refused(missing):
    # None == None is true, so two missing labels would count as right.
    with pytest.raises(ValueError, match=r"y_true has 1 missing value\(s\)"):
        mc.mcnemar_test(missing, missing, missing)
    with pytest.raises(ValueError, match=r"y_preds\[1\] has 1 missing value\(s\)"):
        mc.cochran_q_test([1, 1, 0], [1, 1, 0], missing)


@pytest.mark.parametrize(
    ("y_true", "y_pred", "words"),
    [
        ([], [], "y_true is empty"),
        ([1, 0], [1, 0, 1], "y_true has 2 samples, but y_pred_b has 3"),
        ([1, 0], [1], "y_true has 2 samples, but y_pred_b has 1"),
        ([1, 0], [[1, 0], [0, 1]], r"y_pred_b must be 1-D, got shape \(2, 2\)"),
        ([[1], [0]], [1, 0], r"y_true must be 1-D, got shape \(2, 1\)"),
        (1, 1, r"y_true must be 1-D, got shape \(\)"),
    ],
)
def test_other_shapes_are_refused(y_true, y_pred, words):
    with pytest.raises(ValueError, match=words):
        mc.mcnemar_test(y_true, y_true, y_pred)


# --- Cochran's Q -------------------------------------------------------------


def test_cochran_gives_the_value_worked_out_by_hand():
    # Totals 10, 8 and 2; the sum over samples of c * (3 - c) is 18.
    # Q = 6 * ((10/3)**2 + (4/3)**2 + (14/3)**2) / 18 = 104 / 9.
    right = [[1] * 10 + [0, 0], [1] * 7 + [0] * 4 + [1], [1, 1] + [0] * 10]
    result = mc.cochran_q_test([1] * 12, *right)
    assert result.statistic == pytest.approx(104 / 9, rel=RTOL)
    # With two degrees of freedom the tail is exp(-x / 2).
    assert result.pvalue == pytest.approx(math.exp(-52 / 9), rel=RTOL)
    assert result.df == 2
    assert result.n_correct.tolist() == [10, 8, 2]
    assert result.n_discordant == 9


@pytest.mark.parametrize("n_models", [2, 3, 4, 7])
def test_cochran_follows_the_definition(n_models):
    rng = np.random.default_rng(n_models)
    for n_samples in (5, 40, 300):
        right = rng.random((n_models, n_samples)) < rng.random((n_models, 1))
        result = mc.cochran_q_test(np.ones(n_samples, dtype=int), *right.astype(int))
        assert result.statistic == pytest.approx(
            float(_cochran_q(right.tolist())), rel=RTOL
        )
        assert result.df == n_models - 1
        assert result.n_discordant == np.sum(right.any(axis=0) & ~right.all(axis=0))


def test_cochran_of_two_models_is_the_asymptotic_mcnemar_test():
    labels = _paired(8, 11, 3, 2)
    cochran = mc.cochran_q_test(*labels)
    mcnemar = mc.mcnemar_test(*labels, method="asymptotic")
    assert (cochran.statistic, cochran.pvalue) == (mcnemar.statistic, mcnemar.pvalue)


def test_cochran_without_disagreement_has_a_p_value_of_one():
    result = mc.cochran_q_test([1, 0, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1])
    assert (result.statistic, result.pvalue, result.n_discordant) == (0.0, 1.0, 0)


@pytest.mark.parametrize("n_models", [0, 1])
def test_cochran_needs_two_models(n_models):
    with pytest.raises(
        ValueError, match=f"At least two models are needed, got {n_models}"
    ):
        mc.cochran_q_test([1, 0], *[[1, 0]] * n_models)


def test_cochran_takes_the_columns_of_one_array():
    y_preds = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
    result = mc.cochran_q_test([1, 0, 1, 1], *y_preds.T)
    assert result.n_correct.tolist() == [4, 2, 2]


# --- DeLong ------------------------------------------------------------------


@pytest.mark.parametrize("n_levels", [2, 5, 1000])
@pytest.mark.parametrize(
    ("n_positive", "n_negative"), [(2, 2), (5, 30), (30, 5), (25, 25)]
)
def test_delong_follows_the_definition_also_with_ties(n_positive, n_negative, n_levels):
    rng = np.random.default_rng([n_positive, n_negative, n_levels])
    y_true = rng.permutation(np.repeat([1, 0], [n_positive, n_negative]))
    compared = 0
    for _ in range(4):
        scores = rng.integers(
            0, n_levels, size=(2, y_true.size)
        ) + y_true * rng.integers(0, 2)
        areas, covariance = _delong(y_true, scores.tolist())
        variance = covariance[0][0] + covariance[1][1] - 2 * covariance[0][1]
        if variance == 0:
            continue
        compared += 1
        result = mc.delong_test(y_true, *scores)
        z = float(areas[0] - areas[1]) / math.sqrt(variance)
        np.testing.assert_allclose(result.auc, np.array(areas, dtype=float), rtol=RTOL)
        expected = np.array(covariance, dtype=float)
        np.testing.assert_allclose(result.covariance, expected, rtol=RTOL, atol=1e-17)
        assert result.statistic == pytest.approx(z, rel=RTOL)
        assert result.pvalue == pytest.approx(
            math.erfc(abs(z) / math.sqrt(2)), rel=RTOL
        )
    assert compared


def test_delong_has_the_areas_of_scikit_learn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=400)
    scores = (rng.normal(size=(2, 400)) + y_true).round(1)
    result = mc.delong_test(y_true, *scores)
    expected = [roc_auc_score(y_true, score) for score in scores]
    np.testing.assert_allclose(result.auc, expected, rtol=RTOL)


def test_delong_sees_the_smallest_difference_in_many_samples():
    # The models order one neighbouring pair of 20000 * 20000 differently. The
    # difference is then 1 / (m * n) and its variance 2 / (m * n)**2, so z is
    # 1 / sqrt(2) for every size. The entries of the covariance matrix are more
    # than 1e11 times larger: their difference would be mostly rounding errors.
    n = 20_000
    y_true = np.tile([0, 1], n)
    model_a = np.arange(2 * n)
    model_b = model_a.copy()
    model_b[[n, n + 1]] = model_b[[n + 1, n]]
    result = mc.delong_test(y_true, model_a, model_b)
    assert result.statistic == pytest.approx(1 / math.sqrt(2), rel=1e-9)


def test_delong_uses_only_the_order_of_the_scores():
    rng = np.random.default_rng(3)
    y_true = np.tile([0, 1], 20)
    score = rng.normal(size=40) + y_true
    result = mc.delong_test(y_true, score, 1 / (1 + np.exp(-3 * score)))
    assert (result.statistic, result.pvalue) == (0.0, 1.0)


def test_delong_changes_its_sign_with_the_order_of_the_models():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    good, poor = [1, 2, 3, 6, 4, 5, 7, 8], [1, 6, 3, 8, 4, 2, 7, 5]
    one, other = mc.delong_test(y_true, good, poor), mc.delong_test(y_true, poor, good)
    assert one.auc[0] > one.auc[1]
    assert one.statistic > 0
    assert (other.statistic, other.pvalue) == (-one.statistic, one.pvalue)


@pytest.mark.parametrize(
    "constant_first", [False, True], ids=["perfect first", "constant first"]
)
def test_delong_without_a_variance_gives_nan_and_not_a_p_value_of_zero(constant_first):
    y_true = [0, 0, 0, 1, 1, 1]
    models = [[1, 2, 3, 4, 5, 6], [7] * 6]
    if constant_first:
        models.reverse()
    with pytest.warns(
        RuntimeWarning, match="variance of their difference is estimated as 0"
    ):
        result = mc.delong_test(y_true, *models)
    assert math.isnan(result.statistic)
    assert math.isnan(result.pvalue)
    assert sorted(result.auc) == [0.5, 1.0]


@pytest.mark.parametrize(
    ("labels", "pos_label"),
    [
        ([0, 1], None),
        ([-1, 1], None),
        ([False, True], None),
        ([0.0, 1.0], None),
        ([1, 0], 0),
        (["no", "yes"], "yes"),
        ([2, 3], 3),
    ],
)
def test_delong_knows_the_positive_class(labels, pos_label):
    index = [0, 0, 0, 0, 1, 1, 1, 1]
    good, poor = [1, 2, 3, 6, 4, 5, 7, 8], [1, 6, 3, 8, 4, 2, 7, 5]
    y_true = [labels[i] for i in index]
    result = mc.delong_test(y_true, good, poor, pos_label=pos_label)
    # Of the 16 pairs, the models order 14 and 8 correctly.
    assert result.auc.tolist() == [14 / 16, 8 / 16]


@pytest.mark.parametrize(
    ("y_true", "pos_label", "words"),
    [
        ([0, 0, 0, 0], None, "exactly two classes, got 1"),
        ([0, 1, 2, 1], None, "exactly two classes, got 3.*pass y_true == that_class"),
        ([0, 1, 2, 1], 1, "exactly two classes, got 3"),
        (["n", "y", "n", "y"], None, "say with pos_label"),
        ([1, 2, 1, 2], None, "say with pos_label"),
        ([0, -1, 0, -1], None, "say with pos_label"),
        ([0, 1, 0, 1], 2, "pos_label=2 is not one of the classes"),
        ([0, 1, 1, 1], None, "got 3 positive and 1 negative"),
        ([0, 0, 0, 1], None, "got 1 positive and 3 negative"),
        ([0, 1, None, 1], None, "y_true has 1 missing value"),
    ],
)
def test_delong_refuses_labels_that_it_cannot_use(y_true, pos_label, words):
    with pytest.raises(ValueError, match=words):
        mc.delong_test(y_true, [1, 2, 3, 4], [4, 3, 2, 1], pos_label=pos_label)


@pytest.mark.parametrize(
    ("score", "error", "words"),
    [
        ([0.1, np.nan, 0.3, 0.4], ValueError, "y_score_b has 1 missing value"),
        ([0.1, 0.2, 0.3], ValueError, "y_true has 4 samples, but y_score_b has 3"),
        (np.ones((4, 2)), ValueError, r"y_score_b must be 1-D.*proba\[:, 1\]"),
        (["0.1", "0.2", "0.3", "0.4"], TypeError, "y_score_b must be real numbers"),
        ([1j, 2j, 3j, 4j], TypeError, "y_score_b must be real numbers"),
        (
            np.array([1j, 2, 3, 4], dtype=object),
            TypeError,
            "y_score_b must be real numbers",
        ),
        (
            np.array([1, 2, 3, "4"], dtype=object),
            TypeError,
            "y_score_b must be real numbers",
        ),
    ],
)
def test_delong_refuses_scores_that_it_cannot_use(score, error, words):
    with pytest.raises(error, match=words):
        mc.delong_test([0, 1, 0, 1], [1, 2, 3, 4], score)


def test_delong_takes_infinite_scores():
    # A log-probability of 0 is -inf.
    y_true = [0, 0, 0, 1, 1, 1]
    finite = mc.delong_test(y_true, [-9, 2, 4, 3, 5, 9], [1, 4, 2, 3, 6, 5])
    infinite = mc.delong_test(y_true, [-np.inf, 2, 4, 3, 5, np.inf], [1, 4, 2, 3, 6, 5])
    assert finite.statistic == infinite.statistic


@pytest.mark.parametrize(
    "score",
    [
        [2**53, 1, 2**53 + 1, 2],
        np.array([2**53, 1, 2**53 + 1, 2], dtype=object),
        np.array([10**400, 1, 10**400 + 1, 2], dtype=object),
        [Decimal("0.10000000000000000001"), 0, Decimal("0.10000000000000000002"), 0.05],
    ],
    ids=["int", "int, object", "larger than any float", "decimal"],
)
def test_delong_keeps_numbers_apart_that_are_equal_as_floats(score):
    # As 64-bit floats, 2**53 and 2**53 + 1 are one number, so this would be a tie.
    result = mc.delong_test([0, 0, 1, 1], score, [1, 2, 3, 4])
    assert result.auc.tolist() == [0.75, 1.0]


def test_delong_takes_numbers_of_type_object():
    score = [1.5, 2.5, 3.5, 0.5]
    for column in (np.array(score, dtype=object), pd.array(score, dtype="Float64")):
        result = mc.delong_test([0, 0, 1, 1], column, [1, 2, 3, 4])
        assert result.auc.tolist() == [0.5, 1.0]


# --- all three ---------------------------------------------------------------


def test_a_false_alarm_is_as_rare_as_promised():
    """Models that are equally good get p < 0.05 in at most about 5% of trials."""
    rng = np.random.default_rng(2026)
    n_trials, n_samples = 800, 120
    y_true = np.tile([0, 1], n_samples // 2)
    alarms = dict.fromkeys(
        ["exact", "asymptotic", "cochran", "delong", "delong near 1"], 0
    )
    for _ in range(n_trials):
        # The difficulty of a sample is common to all models: they are paired.
        noise = rng.normal(size=(3, n_samples)) + rng.normal(size=n_samples)
        scores = noise + np.where(y_true == 1, 1.0, -1.0)
        labels = (scores > 0).astype(int)
        near_one = noise + np.where(y_true == 1, 2.5, -2.5)
        for method in ("exact", "asymptotic"):
            alarms[method] += (
                mc.mcnemar_test(y_true, *labels[:2], method=method).pvalue < 0.05
            )
        alarms["cochran"] += mc.cochran_q_test(y_true, *labels).pvalue < 0.05
        alarms["delong"] += mc.delong_test(y_true, *scores[:2]).pvalue < 0.05
        alarms["delong near 1"] += mc.delong_test(y_true, *near_one[:2]).pvalue < 0.05
    # 0.05 plus four standard errors; a test that never fires is wrong as well.
    limit = 0.05 + 4 * math.sqrt(0.05 * 0.95 / n_trials)
    rates = {name: count / n_trials for name, count in alarms.items()}
    assert all(0 < rate < limit for rate in rates.values()), rates


def test_a_real_difference_is_found():
    rng = np.random.default_rng(7)
    y_true = np.tile([0, 1], 300)
    noise = rng.normal(size=(3, 600)) + rng.normal(size=600)
    scores = noise + np.outer([2.0, 2.0, 0.3], 2 * y_true - 1)
    labels = (scores > 0).astype(int)
    assert mc.mcnemar_test(y_true, labels[0], labels[2]).pvalue < 1e-6
    assert mc.cochran_q_test(y_true, *labels).pvalue < 1e-6
    assert mc.delong_test(y_true, scores[0], scores[2]).pvalue < 1e-6


def test_the_order_of_the_samples_does_not_matter():
    rng = np.random.default_rng(5)
    y_true = np.tile([0, 1], 30)
    scores = (rng.normal(size=(3, 60)) + y_true).round(1)
    labels = (scores > 0.5).astype(int)
    order = rng.permutation(60)
    calls = [
        lambda i: mc.mcnemar_test(y_true[i], *labels[:2, i]),
        lambda i: mc.cochran_q_test(y_true[i], *labels[:, i]),
        lambda i: mc.delong_test(y_true[i], *scores[:2, i]),
    ]
    for call in calls:
        assert call(order).pvalue == pytest.approx(call(np.arange(60)).pvalue, rel=RTOL)


def test_the_inputs_are_not_changed():
    y_true, score_a, score_b = (
        np.array([0, 1, 0, 1]),
        np.array([3, 1, 2, 4]),
        np.arange(4),
    )
    before = [column.copy() for column in (y_true, score_a, score_b)]
    mc.delong_test(y_true, score_a, score_b)
    mc.mcnemar_test(y_true, score_a, score_b)
    mc.cochran_q_test(y_true, score_a, score_b)
    for column, copy in zip((y_true, score_a, score_b), before):
        np.testing.assert_array_equal(column, copy)


def test_a_result_cannot_be_changed_and_can_be_compared():
    labels = _paired(1, 1, 1, 1)
    calls = [
        lambda: mc.mcnemar_test(*labels),
        lambda: mc.cochran_q_test(*labels),
        lambda: mc.delong_test([0, 0, 1, 1], [1, 2, 3, 4], [1, 3, 2, 4]),
    ]
    for call in calls:
        result = call()
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.pvalue = 0.0
        assert isinstance(result.statistic, float)
        assert isinstance(result.pvalue, float)
        # Comparing the arrays inside would raise "truth value is ambiguous".
        assert result == result  # noqa: PLR0124
        assert result != call()


def test_the_examples_in_the_docstrings_run():
    outcome = doctest.testmod(mc)
    assert outcome.attempted > 0
    assert outcome.failed == 0
