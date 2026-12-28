"""Tests of :mod:`scikitplot.stats._bootstrap_interval`.

Expected values come from the exact distribution of a draw, from every draw that
is possible, or from another method. None is a copy of what the function returned.
"""

from __future__ import annotations

import doctest
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score

from .. import _bootstrap_interval as bi
from .._model_comparison import delong_test

CLASSES = np.repeat([0, 1], [40, 2])
PATIENTS = np.repeat(np.arange(8), [1, 2, 3, 4, 5, 6, 7, 8])


@pytest.fixture(autouse=True)
def _a_warning_is_an_error():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def draws(n_rows, **options):
    """Return how often each row is in each draw, a line for each draw."""
    seen = []

    def keep(times):
        seen.append(times.copy())
        return 0.0

    bi.bootstrap_interval(keep, n_rows, **options)
    return np.array(seen)


# --- what is drawn ------------------------------------------------------------


def test_a_draw_has_as_many_rows_as_there_are():
    times = draws(30, n_boot=200)
    assert times.shape == (200, 30)
    assert set(times.sum(axis=1)) == {30}
    assert times.min() == 0
    assert times.max() > 1


def test_every_row_is_drawn_equally_often():
    # 42 rows, 5,000 draws: each row is there 5,000 times, give or take 71.
    for strata in (None, CLASSES):
        total = draws(42, strata=strata, n_boot=5000).sum(axis=0)
        assert abs(total - 5000).max() < 71 * 4.5


def test_inside_of_each_class_no_class_changes_its_size():
    times = draws(42, strata=CLASSES, n_boot=500)
    assert set(times[:, CLASSES == 1].sum(axis=1)) == {2}
    assert set(times[:, CLASSES == 0].sum(axis=1)) == {40}
    assert len(np.unique(times[:, CLASSES == 1], axis=0)) == 3  # 0+2, 1+1, 2+0


def test_without_strata_a_class_can_be_missing():
    times = draws(42, n_boot=2000)
    missing = (times[:, CLASSES == 1].sum(axis=1) == 0).mean()
    assert missing == pytest.approx((40 / 42) ** 42, abs=0.03)


def test_the_order_of_the_rows_does_not_have_to_follow_the_strata():
    mixed = np.tile([0, 1, 2], 14)
    times = draws(42, strata=mixed, n_boot=200)
    for one in range(3):
        assert set(times[:, mixed == one].sum(axis=1)) == {14}


def test_all_rows_of_a_group_are_drawn_together():
    order = np.random.default_rng(1).permutation(PATIENTS.size)
    groups = PATIENTS[order]
    times = draws(groups.size, groups=groups, n_boot=300)
    for group in range(8):
        rows = times[:, groups == group]
        assert np.all(rows == rows[:, :1])
    firsts = np.array([np.flatnonzero(groups == g)[0] for g in range(8)])
    assert set(times[:, firsts].sum(axis=1)) == {8}  # as many groups as there are


def test_groups_of_one_class_are_drawn_inside_of_it():
    sick = PATIENTS >= 6  # 2 of 8 patients
    times = draws(PATIENTS.size, strata=sick, groups=PATIENTS, n_boot=300)
    firsts = np.unique(PATIENTS, return_index=True)[1]
    assert set(times[:, firsts[6:]].sum(axis=1)) == {2}
    assert set(times[:, firsts[:6]].sum(axis=1)) == {6}


def test_groups_with_two_classes_are_drawn_from_all():
    label = np.arange(PATIENTS.size) % 2
    times = draws(PATIENTS.size, strata=label, groups=PATIENTS, n_boot=100)
    same = draws(PATIENTS.size, groups=PATIENTS, n_boot=100)
    np.testing.assert_array_equal(times, same)


@pytest.mark.parametrize(
    "names",
    [
        list("aabbbc"),
        np.array(["a", "a", 1, 1, 1, 2.5], dtype=object),
        pd.Series([7, 7, 5, 5, 5, 9], index=[3, 1, 0, 2, 9, 9]),
        pd.Categorical(["x", "x", "y", "y", "y", "z"]),
    ],
    ids=["text", "a mix", "another index", "categories"],
)
def test_groups_can_have_any_names(names):
    times = draws(6, groups=names, n_boot=50)
    np.testing.assert_array_equal(times, draws(6, groups=[0, 0, 1, 1, 1, 2], n_boot=50))


# --- the interval -------------------------------------------------------------


@pytest.mark.parametrize("ci", [0.5, 0.8, 0.95])
def test_the_ends_are_those_of_the_exact_distribution(ci):
    # 60 rows, 24 of them are 1: their number in a draw is binomial.
    values = np.repeat([1, 0], [24, 36])
    exact = scipy_stats.binom(60, 0.4)
    result = bi.bootstrap_interval(
        lambda times: times @ values, 60, ci=ci, n_boot=20_000
    )
    assert abs(result.low - exact.ppf((1 - ci) / 2)) <= 1
    assert abs(result.high - exact.ppf((1 + ci) / 2)) <= 1
    assert result.n_left_out == 0


def test_the_ends_are_those_of_all_possible_draws():
    values = np.array([1.0, 2.0, 4.0, 8.0])
    every = [np.mean(values[list(i)]) for i in itertools.product(range(4), repeat=4)]
    result = bi.bootstrap_interval(
        lambda times: times @ values / 4, 4, ci=0.7, n_boot=20_000
    )
    low, high = np.quantile(every, [0.15, 0.85])
    assert (result.low, result.high) == pytest.approx((low, high), abs=0.26)


def test_the_same_seed_gives_the_same_interval():
    def mean(times):
        return times @ np.arange(20) / 20

    first, again, other = (
        bi.bootstrap_interval(mean, 20, seed=seed) for seed in (3, 3, 4)
    )
    assert (first.low, first.high) == (again.low, again.high)
    assert (first.low, first.high) != (other.low, other.high)


def test_the_random_numbers_of_the_user_are_left_alone():
    np.random.seed(5)
    expected = np.random.random(3)
    np.random.seed(5)
    draws(20, n_boot=5)
    np.testing.assert_array_equal(np.random.random(3), expected)


def test_a_curve_gets_its_ends_at_each_point():
    table = np.random.default_rng(0).normal(size=(25, 6))
    whole = bi.bootstrap_interval(lambda times: times @ table / 25, 25)
    assert whole.low.shape == whole.high.shape == (6,)
    for place in range(6):
        alone = bi.bootstrap_interval(lambda t: t @ table[:, place] / 25, 25)
        assert type(alone.low) is type(alone.high) is float
        assert (whole.low[place], whole.high[place]) == pytest.approx(
            (alone.low, alone.high)
        )


def test_a_draw_without_a_value_is_left_out_and_counted():
    seen = []

    def share(times):
        rare = times[CLASSES == 1].sum()
        seen.append(rare)
        return [np.nan, 1.0] if rare == 0 else [rare, 1.0]

    result = bi.bootstrap_interval(share, 42, n_boot=2000)
    seen = np.array(seen)
    assert result.n_left_out == np.count_nonzero(seen == 0) > 0
    low, high = np.quantile(seen[seen > 0], [0.025, 0.975])
    assert (result.low[0], result.high[0]) == (low, high)
    assert result.low[0] >= 1  # no 0 was put in its place


def test_no_value_at_all_is_an_error():
    with pytest.raises(ValueError, match="NaN in all 7 draws"):
        bi.bootstrap_interval(lambda _: np.nan, 5, n_boot=7)


def test_as_the_method_of_delong_for_1000_rows():
    rng = np.random.default_rng(2)
    label = rng.integers(0, 2, 1000)
    score = label * 0.9 + rng.normal(size=1000)
    result = bi.bootstrap_interval(
        lambda times: roc_auc_score(label, score, sample_weight=times),
        1000,
        strata=label,
        n_boot=1000,
    )
    area = roc_auc_score(label, score)
    error = np.sqrt(delong_test(label, score, rng.random(1000)).covariance[0, 0])
    expected = (area - 1.96 * error, area + 1.96 * error)
    assert (result.low, result.high) == pytest.approx(expected, abs=0.004)


# --- wrong input --------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "error", "words"),
    [
        ({"ci": 1}, ValueError, "ci must be between 0 and 1"),
        ({"ci": 0}, ValueError, "ci must be between 0 and 1"),
        ({"ci": 95}, ValueError, "such as 0.95, got 95"),
        ({"ci": float("nan")}, ValueError, "ci must be between"),
        ({"ci": True}, TypeError, "ci must be a number, got bool"),
        ({"ci": "0.95"}, TypeError, "ci must be a number, got str"),
        ({"n_boot": 0}, ValueError, "n_boot must be at least 1, got 0"),
        ({"n_boot": 10.0}, TypeError, "n_boot must be an int, got float"),
        ({"n_boot": True}, TypeError, "n_boot must be an int, got bool"),
        ({"seed": -1}, ValueError, "seed must be at least 0, got -1"),
        ({"seed": None}, TypeError, "seed must be an int, got NoneType"),
        ({"n_rows": 0}, ValueError, "n_rows must be at least 1"),
        ({"groups": [1, 2]}, ValueError, "groups has 2 values for 3 rows"),
        ({"strata": [1, 2, 3, 4]}, ValueError, "strata has 4 values for 3 rows"),
        ({"groups": [1, None, 2]}, ValueError, "groups has 1 missing"),
        ({"groups": [[1], [2], [3]]}, ValueError, "groups must be 1-D"),
    ],
)
def test_a_wrong_option_is_told(options, error, words):
    with pytest.raises(error, match=words):
        bi.bootstrap_interval(lambda _: 0.0, **{"n_rows": 3, **options})


def test_one_row():
    result = bi.bootstrap_interval(lambda times: times[0] * 2.5, 1)
    assert (result.low, result.high, result.n_left_out) == (2.5, 2.5, 0)


def test_the_example_in_the_docstring():
    found = doctest.DocTestFinder().find(
        bi.bootstrap_interval, "bootstrap_interval", module=False
    )
    assert sum(len(test.examples) for test in found) > 5
    runner = doctest.DocTestRunner()
    for test in found:
        runner.run(test)
    assert runner.failures == 0
