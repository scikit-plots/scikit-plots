"""Tests of :mod:`scikitplot.stats._many_datasets`.

Expected values come from a published table, from SciPy, or from the definitions,
worked out with exact fractions. None is a copy of what the function returned.
"""

from __future__ import annotations

import dataclasses
import doctest
import warnings
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from .. import _many_datasets as md
from .._many_datasets import friedman_posthoc_test

# Demsar (2006), Table 6: C4.5, C4.5+m, C4.5+cf and C4.5+m+cf on 14 data sets.
AUC = np.array(
    [
        [0.763, 0.768, 0.771, 0.798],
        [0.599, 0.591, 0.590, 0.569],
        [0.954, 0.971, 0.968, 0.967],
        [0.628, 0.661, 0.654, 0.657],
        [0.882, 0.888, 0.886, 0.898],
        [0.936, 0.931, 0.916, 0.931],
        [0.661, 0.668, 0.609, 0.685],
        [0.583, 0.583, 0.563, 0.625],
        [0.775, 0.838, 0.866, 0.875],
        [1.000, 1.000, 1.000, 1.000],
        [0.940, 0.962, 0.965, 0.962],
        [0.619, 0.666, 0.614, 0.669],
        [0.972, 0.981, 0.975, 0.975],
        [0.957, 0.978, 0.946, 0.970],
    ]
)
# The same paper, Table 5(a): the factors for 3 to 10 models at 0.05.
FACTORS = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


@pytest.fixture(autouse=True)
def _a_warning_is_an_error():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def _different_pairs(result):
    return {(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(result.different)))}


# --- the published example -----------------------------------------------------


@pytest.mark.parametrize(("alpha", "expected"), [(0.05, 1.25), (0.10, 1.12)])
def test_the_published_critical_difference(alpha, expected):
    result = friedman_posthoc_test(AUC, posthoc="nemenyi", alpha=alpha)
    assert round(result.critical_difference, 2) == expected


def test_the_published_example_at_a_tenth():
    result = friedman_posthoc_test(AUC, posthoc="nemenyi", alpha=0.1)
    # In 14ths, by hand from the table. The paper ranked numbers with more digits.
    assert result.mean_ranks.tolist() == [44 / 14, 28 / 14, 41 / 14, 27 / 14]
    assert _different_pairs(result) == {(0, 1), (0, 3)}
    assert result.groups == ((3, 1, 2), (2, 0))
    assert (result.n_datasets, result.n_dropped, result.df) == (14, 0, 3)


@pytest.mark.parametrize("n_models", FACTORS)
def test_the_published_factors(n_models):
    scores = np.tile(np.arange(n_models), (20, 1))
    result = friedman_posthoc_test(scores, posthoc="nemenyi")
    unit = np.sqrt(n_models * (n_models + 1) / (6 * 20))
    # Printed with 3 digits, and not always rounded to the nearest.
    assert result.critical_difference / unit == pytest.approx(FACTORS[n_models], abs=1e-3)


def test_nemenyi_differs_exactly_beyond_the_critical_difference():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(60):
        scores = rng.normal(size=(12, 6)) + np.linspace(0, 1.5, 6)
        result = friedman_posthoc_test(scores, posthoc="nemenyi")
        if result.pvalue > 0.05:
            continue
        gaps = np.abs(result.mean_ranks[:, None] - result.mean_ranks)
        np.testing.assert_array_equal(result.different, gaps >= result.critical_difference)
        np.testing.assert_array_equal(result.pvalues, result.raw_pvalues)
        seen |= set(result.different[np.triu_indices(6, 1)].tolist())
    assert seen == {True, False}


# --- against SciPy and the definitions -----------------------------------------


def _all_signs_pvalue(first, second):
    """Wilcoxon's p-value from each of the 2**n choices of signs."""
    difference = [a - b for a, b in zip(first, second) if a != b]
    if not difference:
        return Fraction(1)
    ranks = [Fraction(float(r)) for r in stats.rankdata([abs(d) for d in difference])]
    won = sum(r for r, d in zip(ranks, difference) if d > 0)
    smaller = min(won, sum(ranks) - won)
    signs = product((0, 1), repeat=len(ranks))
    hits = sum(sum(r for r, s in zip(ranks, sign) if s) <= smaller for sign in signs)
    return min(Fraction(1), Fraction(2 * hits, 2 ** len(ranks)))


def test_100_random_tables_with_ties_against_scipy():
    rng = np.random.default_rng(1)
    for _ in range(100):
        n, k = int(rng.integers(13, 40)), int(rng.integers(3, 9))
        scores = rng.integers(0, 6, size=(n, k)).astype(float)
        result = friedman_posthoc_test(scores)
        ranks = np.mean([stats.rankdata(-row) for row in scores], axis=0)
        np.testing.assert_allclose(result.mean_ranks, ranks, rtol=1e-12)
        statistic, pvalue = stats.friedmanchisquare(*scores.T)
        assert result.statistic == pytest.approx(statistic, rel=1e-10)
        assert result.pvalue == pytest.approx(pvalue, rel=1e-9)


def test_the_pair_test_is_exact_with_ties():
    rng = np.random.default_rng(2)
    for _ in range(25):
        scores = rng.integers(0, 5, size=(9, 3))
        result = friedman_posthoc_test(scores)
        for i, j in combinations(range(3), 2):
            columns = scores[:, i].tolist(), scores[:, j].tolist()
            assert result.raw_pvalues[i, j] == float(_all_signs_pvalue(*columns))


def test_the_pair_test_without_ties_against_scipy():
    rng = np.random.default_rng(3)
    # SciPy 1.7 has the exact values for up to 25.
    for n in (8, 20, 25):
        scores = rng.normal(size=(n, 3)) + [0, 0.3, 0.6]
        result = friedman_posthoc_test(scores)
        for i, j in combinations(range(3), 2):
            options = (None, "wilcox", False, "two-sided", "exact")
            expected = stats.wilcoxon(scores[:, i] - scores[:, j], *options)[1]
            assert result.raw_pvalues[i, j] == pytest.approx(expected, rel=1e-10)


def test_fifty_data_sets_are_still_exact():
    rng = np.random.default_rng(11)
    difference = rng.integers(-6, 9, size=50) * 2 + 1  # odd, so never zero
    doubled = [int(2 * rank) for rank in stats.rankdata(np.abs(difference))]
    ways = {0: 1}
    for rank in doubled:
        more = dict(ways)
        for total, count in ways.items():
            more[total + rank] = more.get(total + rank, 0) + count
        ways = more
    won = sum(rank for rank, d in zip(doubled, difference) if d > 0)
    smaller = min(won, sum(doubled) - won)
    exact = Fraction(2 * sum(n for total, n in ways.items() if total <= smaller), 2**50)
    pvalue = md._signed_rank_pvalue(difference.astype(float), np.zeros(50))
    assert pvalue == float(exact)
    assert pvalue != pytest.approx(stats.wilcoxon(difference)[1], rel=1e-6)


def test_many_data_sets_take_the_normal_distribution():
    rng = np.random.default_rng(4)
    scores = rng.integers(0, 9, size=(90, 3)) + np.array([0, 1, 1])
    result = friedman_posthoc_test(scores)
    for i, j in combinations(range(3), 2):
        difference = (scores[:, i] - scores[:, j]).astype(float)
        assert np.count_nonzero(difference) > 50
        assert result.raw_pvalues[i, j] == pytest.approx(
            stats.wilcoxon(difference)[1], rel=1e-9
        )


def test_five_differences_and_a_zero():
    # Of 2**5 choices of signs, one is as good for each side: 2 / 32. The normal
    # distribution, which SciPy 1.7 takes here, says 0.043.
    first = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.0])
    assert md._signed_rank_pvalue(first, np.zeros(6)) == 0.0625


def test_percent_and_fractions_give_the_same_pvalues():
    rng = np.random.default_rng(5)
    noisy = 0
    for _ in range(40):
        whole = rng.integers(700, 990, size=(20, 1)) + rng.integers(-12, 13, size=(20, 3))
        expected = friedman_posthoc_test(whole).raw_pvalues
        for scale in (10, 1000, 7):
            scores = whole / scale
            np.testing.assert_array_equal(
                friedman_posthoc_test(scores).raw_pvalues, expected
            )
        sizes = np.abs(whole[:, 0] / 1000 - whole[:, 1] / 1000)
        noisy += len(np.unique(sizes)) != len(np.unique(np.abs(whole[:, 0] - whole[:, 1])))
    # The control: rounding does split equal differences in some of these tables.
    assert noisy > 5


def test_rounding_does_not_decide_about_the_published_table():
    # On the first two models, 0.768 - 0.763 and 0.936 - 0.931 are equal, but not as
    # floats. Taken as different they give 0.0108, and after Holm's correction 0.065.
    thousandths = np.rint(AUC * 1000).astype(int)
    exact = _all_signs_pvalue(thousandths[:, 0].tolist(), thousandths[:, 1].tolist())
    result = friedman_posthoc_test(AUC)
    assert result.raw_pvalues[0, 1] == float(exact) == 0.00732421875
    assert result.pvalues[0, 1] == 6 * float(exact)
    assert _different_pairs(result) == {(0, 1)}
    assert result.groups == ((3, 1, 2), (3, 2, 0))


def test_a_data_set_with_large_scores_does_not_blur_the_small_ones():
    small = np.array([3e-9, 1e-9, 2e-9, 4e-9, 5e-9, 6e-9, 7e-9, 0.0])
    first = np.append(small, 1e9)
    second = np.append(np.zeros(8), 1e9 + 1)
    signs = [1, -1, 1, 1, 1, 1, 1, 0]
    first[:8] *= signs
    exact = _all_signs_pvalue(first.tolist(), second.tolist())
    assert md._signed_rank_pvalue(first, second) == float(exact)


def test_holm_by_hand():
    raw = np.array([0.04, 0.01, 0.03, 0.005, 0.5])
    # sorted: 5 * 0.005, 4 * 0.01, 3 * 0.03, 2 * 0.04 (not below the last), 0.5
    np.testing.assert_allclose(md._holm(raw), [0.09, 0.04, 0.09, 0.025, 0.5], rtol=1e-12)
    np.testing.assert_array_equal(md._holm(np.array([0.6, 0.7])), [1.0, 1.0])


def test_the_corrected_pvalues_are_holms():
    rng = np.random.default_rng(6)
    result = friedman_posthoc_test(rng.normal(size=(20, 5)) + np.arange(5) / 3)
    pairs = np.triu_indices(5, 1)
    raw, corrected = result.raw_pvalues[pairs], result.pvalues[pairs]
    order = np.argsort(raw)
    expected = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(10, 0, -1)))
    np.testing.assert_allclose(corrected[order], expected, rtol=1e-12)
    np.testing.assert_array_equal(result.pvalues, result.pvalues.T)
    np.testing.assert_array_equal(np.diag(result.pvalues), np.ones(5))
    assert result.critical_difference is None


# --- what the answer may depend on ----------------------------------------------


def _with_three_bad_models(seed):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(20, 1))
    four = base + rng.normal(scale=0.3, size=(20, 4)) - [0, 0.12, 0, 0]
    return four, np.hstack([four, base + rng.normal(scale=0.3, size=(20, 3)) - 0.25])


def test_a_bad_model_does_not_change_the_raw_pvalue_of_two_others():
    for seed in range(20):
        four, seven = _with_three_bad_models(seed)
        before = friedman_posthoc_test(four).raw_pvalues
        after = friedman_posthoc_test(seven).raw_pvalues
        np.testing.assert_array_equal(after[:4, :4], before)


def test_with_nemenyi_it_does():
    changed = 0
    for seed in range(200):
        four, seven = _with_three_bad_models(seed)
        before = friedman_posthoc_test(four, posthoc="nemenyi").different[0, 1]
        after = friedman_posthoc_test(seven, posthoc="nemenyi").different[0, 1]
        changed += before != after
    assert changed


def test_equal_models_are_called_different_as_often_as_alpha_says():
    rng = np.random.default_rng(7)
    spoken = marked = 0
    for _ in range(500):
        result = friedman_posthoc_test(rng.normal(size=(14, 4)))
        spoken += result.pvalue <= 0.05
        marked += result.different.any()
    # 25 are expected; a count outside of 10 to 40 has a chance of 1 in 580.
    assert 10 <= spoken <= 40
    assert marked <= spoken


def test_without_a_friedman_difference_no_pair_is_different():
    rng = np.random.default_rng(8)
    held_back = 0
    for _ in range(1500):
        result = friedman_posthoc_test(rng.normal(size=(12, 3)))
        if result.pvalue > 0.05:
            assert not result.different.any()
            assert len(result.groups) == 1
            assert sorted(result.groups[0]) == [0, 1, 2]
            held_back += (result.pvalues <= 0.05).any()
    assert held_back


def test_losses_and_scores_agree():
    one = friedman_posthoc_test(AUC)
    other = friedman_posthoc_test(1 - AUC, higher_is_better=False)
    np.testing.assert_array_equal(other.mean_ranks, one.mean_ranks)
    turned = friedman_posthoc_test(AUC, higher_is_better=False)
    np.testing.assert_allclose(turned.mean_ranks, 5 - one.mean_ranks)
    np.testing.assert_array_equal(turned.raw_pvalues, one.raw_pvalues)


def test_equal_models():
    result = friedman_posthoc_test(np.ones((10, 4)))
    assert (result.statistic, result.pvalue) == (0.0, 1.0)
    assert result.mean_ranks.tolist() == [2.5] * 4
    np.testing.assert_array_equal(result.raw_pvalues, np.ones((4, 4)))
    assert result.groups == ((0, 1, 2, 3),)


# --- the groups --------------------------------------------------------------------


def test_the_groups_are_all_the_largest_ones():
    rng = np.random.default_rng(9)
    apart = 0
    for _ in range(200):
        k = 7
        different = np.triu(rng.random((k, k)) < rng.uniform(0.1, 0.9), 1)
        different |= different.T
        order = rng.permutation(k)
        place = {int(model): index for index, model in enumerate(order)}
        alike = [
            set(group)
            for size in range(2, k + 1)
            for group in combinations(range(k), size)
            if not any(different[i, j] for i, j in combinations(group, 2))
        ]
        largest = [group for group in alike if not any(group < other for other in alike)]
        expected = sorted(sorted(place[model] for model in group) for group in largest)
        groups = md._groups(different, order)
        assert [[place[model] for model in group] for group in groups] == expected
        apart += any(group[-1] - group[0] >= len(group) for group in expected)
    assert apart > 50


def test_forty_models():
    rng = np.random.default_rng(10)
    scores = rng.normal(size=(30, 40)) + np.linspace(0, 3, 40)
    result = friedman_posthoc_test(scores)
    joined = np.zeros((40, 40), dtype=bool)
    for group in result.groups:
        joined[np.ix_(group, group)] = True
    off_diagonal = ~np.eye(40, dtype=bool)
    np.testing.assert_array_equal(joined[off_diagonal], ~result.different[off_diagonal])


# --- too few data sets ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("posthoc", "n_models", "enough"),
    [
        ("wilcoxon", 3, 7),
        ("wilcoxon", 4, 8),
        ("wilcoxon", 5, 9),
        ("wilcoxon", 10, 11),
        ("wilcoxon", 15, 13),
        ("nemenyi", 3, 3),
        ("nemenyi", 4, 3),
    ],
)
def test_too_few_data_sets(posthoc, n_models, enough):
    # The clearest result that there can be: each data set has the same order.
    scores = np.tile(np.arange(n_models), (enough, 1)) * np.arange(1, enough + 1)[:, None]
    assert friedman_posthoc_test(scores, posthoc=posthoc).different.any()
    with pytest.raises(ValueError, match=f"At least {enough} data sets are needed"):
        friedman_posthoc_test(scores[1:], posthoc=posthoc)


def test_the_message_names_the_table():
    with pytest.raises(ValueError, match=r"5 data sets \(rows\).*4 models \(col.*0\.375"):
        friedman_posthoc_test(AUC[:5])


# --- the input --------------------------------------------------------------------------


@pytest.mark.parametrize("absent", [None, np.nan, pd.NA])
def test_a_missing_score_is_refused_or_its_data_set_left_out(absent):
    rows = [list(row) for row in AUC]
    rows[3][1] = absent
    rows[7][0] = rows[7][2] = absent
    with pytest.raises(ValueError, match="2 of 14 data sets have no score"):
        friedman_posthoc_test(rows)
    result = friedman_posthoc_test(rows, missing="drop")
    expected = friedman_posthoc_test(np.delete(AUC, [3, 7], axis=0))
    assert (result.n_datasets, result.n_dropped) == (12, 2)
    np.testing.assert_array_equal(result.pvalues, expected.pvalues)
    np.testing.assert_array_equal(result.mean_ranks, expected.mean_ranks)


def test_no_complete_data_set():
    scores = np.where(np.eye(9, 3, dtype=bool), np.nan, 1.0)
    scores[:, 0] = np.nan
    with pytest.raises(ValueError, match=r"0 data sets \(rows\) are too few"):
        friedman_posthoc_test(scores, missing="drop")


@pytest.mark.parametrize(
    "scores",
    [
        AUC.tolist(),
        pd.DataFrame(AUC, columns=list("abcd")),
        pd.DataFrame(AUC).astype("Float64"),
        [[Decimal(str(value)) for value in row] for row in AUC.tolist()],
        np.asfortranarray(AUC),
    ],
    ids=["lists", "DataFrame", "Float64", "Decimal", "columns first"],
)
def test_the_form_of_the_table_does_not_matter(scores):
    result = friedman_posthoc_test(scores)
    expected = friedman_posthoc_test(AUC)
    np.testing.assert_array_equal(result.pvalues, expected.pvalues)
    assert result.statistic == expected.statistic


def test_the_table_is_not_changed():
    scores = AUC.copy()
    scores.flags.writeable = False
    friedman_posthoc_test(scores)
    np.testing.assert_array_equal(scores, AUC)


@pytest.mark.parametrize(
    ("scores", "error", "message"),
    [
        (AUC[0], ValueError, r"must be a table.*shape \(4,\)"),
        (AUC[:, :2], ValueError, r"At least three models.*scipy\.stats\.wilcoxon"),
        (AUC[:, :1], ValueError, "At least three models"),
        (np.where(AUC == 1, np.inf, AUC), ValueError, "must be finite"),
        (AUC + 0j, TypeError, "real numbers"),
        (AUC.astype(str), TypeError, "real numbers"),
        (pd.DataFrame(AUC).assign(name="iris"), TypeError, "names of the data sets"),
    ],
)
def test_a_wrong_table(scores, error, message):
    with pytest.raises(error, match=message):
        friedman_posthoc_test(scores)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"posthoc": "tukey"}, ValueError, "posthoc must be one of"),
        ({"missing": "fill"}, ValueError, "missing must be one of"),
        ({"alpha": 0}, ValueError, "between 0 and 1"),
        ({"alpha": 1}, ValueError, "between 0 and 1"),
        ({"alpha": float("nan")}, ValueError, "between 0 and 1"),
        ({"alpha": "0.05"}, TypeError, "alpha must be a real number"),
        ({"alpha": True}, TypeError, "alpha must be a real number"),
    ],
)
def test_a_wrong_option(options, error, message):
    with pytest.raises(error, match=message):
        friedman_posthoc_test(AUC, **options)


# --- the module ----------------------------------------------------------------------------


def test_the_result_cannot_be_changed():
    result = friedman_posthoc_test(AUC)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.pvalue = 0.0
    assert (result.posthoc, result.alpha) == ("wilcoxon", 0.05)


def test_the_name_is_public():
    from ... import stats as skplt_stats

    assert skplt_stats.friedman_posthoc_test is friedman_posthoc_test
    assert "friedman_posthoc_test" in skplt_stats.__all__


def test_docstring_examples_run():
    assert doctest.testmod(md).failed == 0
    assert doctest.testmod(md).attempted > 0
