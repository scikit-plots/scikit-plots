# scikitplot/feature_selection/tests/test__univariate_auc.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The numbers of ``univariate_auc``: against trusted libraries and known truths."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

from scikitplot.feature_selection import (
    ReferenceProfile,
    UnivariateAUCResult,
    profile_features,
    univariate_auc,
)
from scikitplot.feature_selection import _univariate_auc as module


def _row(result, name):
    return result.table.set_index("feature").loc[name]


def _buckets(result, name):
    frame = result.buckets
    return frame[frame["feature"] == name].reset_index(drop=True)


def _word(values, y, **options):
    return univariate_auc(pd.DataFrame({"x": values}), y, **options).table[
        "direction"
    ].iloc[0]


def _rows_with(rates, n_each):
    """Return places 0, 1, 2 ... and a target with exactly these rates."""
    x = np.repeat(np.arange(len(rates)), n_each)
    y = np.concatenate(
        [np.arange(n_each) < round(rate * n_each) for rate in rates]
    )
    return x, y


@pytest.fixture(scope="module")
def known():
    """6,000 rows whose truth is known: the table of the first sketch, and more."""
    rng = np.random.default_rng(0)
    n = 6000
    y = rng.random(n) < 0.2
    X = pd.DataFrame(
        {
            "both_ends": rng.normal(size=n) * (1 + 1.6 * y),
            "mostly_zero": np.where(rng.random(n) < 0.7, 0.0, rng.gamma(2, 50, n)),
            "empty_tells": np.where(
                rng.random(n) < 0.1 + 0.45 * y, np.nan, rng.normal(size=n)
            ),
            "debt": rng.normal(size=n) + y,
            "savings": rng.normal(size=n) - y,
            "town": np.where(
                rng.random(n) < 0.05 + 0.15 * y, "ankara", rng.choice(list("bcd"), n)
            ),
        }
    )
    return X, y


# --------------------------------------------------------------------------- #
# The AUC of a column
# --------------------------------------------------------------------------- #


def test_auc_equals_scikit_learn():
    rng = np.random.default_rng(1)
    y = rng.random(400) < 0.3
    X = pd.DataFrame(
        {f"c{i}": rng.normal(size=400).round(i % 3) for i in range(200)}
    )
    result = univariate_auc(X, y).table.set_index("feature")["auc"]
    for name in X:
        assert result[name] == pytest.approx(roc_auc_score(y, X[name]), abs=1e-12)


def test_a_column_that_falls_is_as_strong_as_one_that_rises():
    data = load_breast_cancer(as_frame=True)
    result = univariate_auc(data.data, data.target)
    auc = pd.Series(
        {name: roc_auc_score(data.target, data.data[name]) for name in data.data}
    )
    strongest = (auc - 0.5).abs().nlargest(10).index
    top = result.table.head(10)
    assert set(top["feature"]) == set(strongest)
    assert set(top["direction"]) == {"falls"}


def test_yes_and_no_swapped(known):
    X, y = known
    one, other = univariate_auc(X, y), univariate_auc(X, ~y)
    for name in X:
        a, b = _row(one, name), _row(other, name)
        if name != "town":
            assert a["auc"] == pytest.approx(1 - b["auc"], abs=1e-12)
        assert a["auc_buckets"] == pytest.approx(b["auc_buckets"], abs=1e-12)
        turned = {"rises": "falls", "falls": "rises"}
        assert b["direction"] == turned.get(a["direction"], a["direction"])


def test_a_rare_class_gets_the_same_buckets_as_yes_and_as_no():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = np.zeros(2000, dtype=bool)
    y[np.argsort(-(x + 0.8 * rng.normal(size=2000)))[:20]] = True
    X = pd.DataFrame({"x": x})
    rare, common = univariate_auc(X, y), univariate_auc(X, ~y)
    assert len(rare.buckets) == len(common.buckets) == 4
    assert rare.min_rows == common.min_rows == 500
    assert _row(rare, "x")["auc_buckets"] == pytest.approx(
        _row(common, "x")["auc_buckets"], abs=1e-12
    )


@pytest.mark.parametrize(
    ("n_yes", "n_no", "wider"), [(10, 990, 1), (20, 980, 2.6), (50, 450, 2.6)]
)
def test_no_direction_by_luck_or_by_a_wider_class(n_yes, n_no, wider):
    rng = np.random.default_rng(2)
    y = np.arange(n_yes + n_no) < n_yes
    found = 0
    for _ in range(1500):
        x = np.r_[rng.normal(size=n_yes) * wider, rng.normal(size=n_no)]
        counts = module._count(x, y)
        found += module._rank_auc(counts.yes, counts.rows, 0.95)[3] < 0.05
    assert found / 1500 < 0.065  # the rank-sum test alone: 0.15 for a wider class


def test_a_rare_value_without_a_yes_is_no_proof():
    # 3 yes rows are expected among 150; DeLong alone gives 1e-60 when none is there
    auc, low, high, pvalue = module._rank_auc(
        np.array([100, 0]), np.array([4850, 150]), 0.95
    )
    assert low < auc < high < 0.5
    expected = mannwhitneyu(
        np.zeros(100),
        np.repeat([0, 1], [4750, 150]),
        use_continuity=False,
        method="asymptotic",
    ).pvalue
    assert pvalue == pytest.approx(expected)
    assert pvalue > 0.05


def test_the_interval_is_even_on_the_log_odds_scale():
    rng = np.random.default_rng(3)
    y = np.arange(300) < 40
    counts = module._count(rng.normal(size=300) + 2 * y, y)
    auc, low, high, _ = module._rank_auc(counts.yes, counts.rows, 0.95)
    middle, left, right = (np.log(v / (1 - v)) for v in (auc, low, high))
    assert right - middle == pytest.approx(middle - left)
    assert high - auc < auc - low  # so it is not even on the scale of the AUC


# --------------------------------------------------------------------------- #
# The AUC of the buckets
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "leak",
    [
        lambda y: y,
        lambda y: y.astype(int),
        lambda y: np.where(y, "closed", "open"),
        lambda y: pd.Categorical(np.where(y, "b", "a"), ["a", "b"], ordered=True),
    ],
)
def test_a_copy_of_the_target_is_the_strongest_column(leak):
    rng = np.random.default_rng(3)
    y = rng.random(1000) < 0.3
    X = pd.DataFrame({"good": rng.normal(size=1000) + 2 * y, "copy": leak(y)})
    result = univariate_auc(X, y)
    first = result.table.iloc[0]
    assert first["feature"] == "copy"
    assert first["auc_buckets"] == 1.0
    assert first["note"] == "complete_separation"
    assert first["direction"] in ("rises", "differs")
    assert first["pvalue_adjusted"] < 1e-50
    assert np.isnan(first["auc_low"]) and np.isnan(first["auc_high"])


def _five_folds(bucket, y, k, rng):
    fold = rng.permutation(len(y)) % 5
    scores = []
    for i in range(5):
        rest = fold != i
        rows = np.bincount(bucket[rest], minlength=k)
        rate = np.bincount(bucket[rest], y[rest], minlength=k) / rows
        scores.append(roc_auc_score(y[~rest], rate[bucket[~rest]]))
    return np.mean(scores)


@pytest.mark.parametrize(
    "rates", [[0.2] * 50, [0.8] + [0.2] * 49, np.linspace(0.1, 0.3, 50)]
)
def test_auc_buckets_is_the_mean_of_many_five_folds(rates):
    rng = np.random.default_rng(4)
    bucket = rng.integers(0, 50, 5000)
    y = rng.random(5000) < np.asarray(rates)[bucket]
    yes = np.bincount(bucket[y], minlength=50)
    rows = np.bincount(bucket, minlength=50)
    folds = np.mean([_five_folds(bucket, y, 50, rng) for _ in range(60)])
    assert module._bucket_auc(yes, rows) == pytest.approx(max(folds, 0.5), abs=0.005)


def test_buckets_with_one_rate_are_a_coin():
    # the same share of yes in each year, by design: five folds would say 0.28
    x, y = _rows_with([0.45] * 11, 20)
    assert module._bucket_auc(np.full(11, 9), np.full(11, 20)) == 0.5
    result = univariate_auc(pd.DataFrame({"year": x}), y, min_count=20)
    assert _row(result, "year")["auc_buckets"] == 0.5


# --------------------------------------------------------------------------- #
# The words
# --------------------------------------------------------------------------- #


def test_the_words_of_known_columns(known):
    result = univariate_auc(*known)
    words = result.table.set_index("feature")["direction"].to_dict()
    assert words == {
        "both_ends": "turns",
        "mostly_zero": "not_shown",
        "empty_tells": "not_shown",
        "debt": "rises",
        "savings": "falls",
        "town": "differs",
    }
    empty = _row(result, "empty_tells")
    assert empty["missing_direction"] == "rises"
    assert empty["lift_if_missing"] > 2.5
    assert empty["auc_buckets"] > 0.7 > empty["auc"]


def test_a_rise_that_stays_level_is_no_turn():
    # half of the rows are 0 without a yes, and 15 other values share one rate
    rng = np.random.default_rng(5)
    rows = np.array([1000] + [66] * 15)
    called = 0
    for _ in range(1000):
        yes = np.r_[0, rng.binomial(66, 0.25, 15)]
        pvalue, size = module._turns(yes, rows)
        called += pvalue < 0.05 and size >= 0.02
    assert called / 1000 < 0.05  # one variance for all buckets: 0.29


def test_a_column_that_turns_on_its_way_up_turns():
    rates = [0.45, 0.2, 0.1, 0.1, 0.12, 0.2, 0.3, 0.45, 0.6, 0.75]
    x, y = _rows_with(rates, 600)
    result = univariate_auc(pd.DataFrame({"x": x}), y)
    row = _row(result, "x")
    assert row["auc_low"] > 0.6  # the direction alone would say "rises"
    assert row["direction"] == "turns"


@pytest.mark.parametrize(
    ("rates", "word"),
    [
        (np.linspace(0.198, 0.202, 10), "tiny"),
        ([0.2] * 10, "not_shown"),
        ([0.05, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.59], "rises"),
        ([0.05, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.3], "turns"),
    ],
)
def test_two_million_rows_need_a_size_too(rates, word):
    x, y = _rows_with(rates, 200_000)
    assert _word(x, y) == word


def test_min_effect_decides_between_tiny_and_a_direction():
    x, y = _rows_with(np.linspace(0.18, 0.22, 10), 20_000)
    assert _word(x, y, min_effect=0.02) == "rises"
    assert _word(x, y, min_effect=0.03) == "tiny"
    assert _word(x, y, min_effect=0.0) == "rises"


def test_a_number_can_differ_without_an_order():
    # lower at both ends: too weak for a proof that it turns, but not by luck
    x, y = _rows_with([0.05, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.05], 70)
    assert _word(x, y) == "differs"


def test_two_columns_that_only_tell_together():
    rng = np.random.default_rng(6)
    X = pd.DataFrame(rng.normal(size=(5000, 2)), columns=["a", "b"])
    result = univariate_auc(X, (X["a"] > 0) ^ (X["b"] > 0))
    assert result.table["direction"].tolist() == ["not_shown", "not_shown"]


def test_columns_that_say_nothing_get_no_word():
    false, schema = 0, None
    for seed in range(100):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(300, 50))).add_prefix("c")
        X.iloc[:, :10] = X.iloc[:, :10].round(0)
        schema = schema or profile_features(X)
        words = univariate_auc(X, rng.random(300) < 0.3, schema=schema).table
        false += not set(words["direction"]) <= {"not_shown", "too_few"}
    assert false <= 9  # 5% are promised; more than 9 of 100 has a chance of 3%


def test_pvalues_are_corrected_for_all_columns(known):
    X, y = known
    alone = _row(univariate_auc(X[["mostly_zero"]].assign(z=0.0), y), "mostly_zero")
    town = _row(univariate_auc(X[["town"]], y), "town")
    counts = pd.crosstab(X["town"], y)
    assert town["pvalue_adjusted"] == pytest.approx(
        chi2_contingency(counts, correction=False)[1]
    )
    many = univariate_auc(X, y)
    assert _row(many, "town")["pvalue_adjusted"] > town["pvalue_adjusted"]
    assert alone["pvalue_adjusted"] <= _row(many, "mostly_zero")["pvalue_adjusted"]


def test_holm():
    np.testing.assert_allclose(
        module._holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02]
    )
    assert module._holm([]).size == 0
    assert module._holm([0.9, 0.8]).tolist() == [1.0, 1.0]


# --------------------------------------------------------------------------- #
# Buckets
# --------------------------------------------------------------------------- #


def test_every_row_is_in_one_bucket(known):
    X, y = known
    result = univariate_auc(X, y)
    for name in X:
        part = _buckets(result, name)
        assert part["n"].sum() == len(X)
        assert part["n_positive"].sum() == y.sum()
        assert np.average(part["rate"], weights=part["n"]) == pytest.approx(y.mean())
        np.testing.assert_allclose(part["lift"], part["rate"] / y.mean())
        assert (part["rate_low"] <= part["rate"]).all()
        assert (part["rate"] <= part["rate_high"]).all()
        assert part["bucket"].tolist() == list(range(len(part)))


def test_the_borders_hold_what_they_say(known):
    X, y = known
    result = univariate_auc(X, y)
    for name in ("both_ends", "debt"):
        for bucket in _buckets(result, name).itertuples():
            inside = (X[name] >= bucket.low) & (X[name] < bucket.high)
            assert inside.sum() == bucket.n
            assert X[name][inside].median() == pytest.approx(bucket.typical)
            assert y[inside.to_numpy()].sum() == bucket.n_positive
        ends = _buckets(result, name)
        assert ends["low"].iloc[0] == -np.inf  # the smallest value is not told
        assert ends["high"].iloc[-1] == np.inf


def test_the_buckets_are_those_of_drift(known):
    X, y = known
    result = univariate_auc(X, y)
    for ref in ReferenceProfile.fit(X[["both_ends", "mostly_zero"]]).features:
        counts = ref.bucket_counts(X[ref.name])
        part = _buckets(result, ref.name)
        assert part["n"].tolist() == [n for n in counts.tolist() if n]


def test_a_frequent_value_has_a_bucket_of_its_own(known):
    part = _buckets(univariate_auc(*known), "mostly_zero")
    assert part["label"].iloc[0] == "0"
    assert part["label"].iloc[1].startswith("above 0 to ")
    assert part["label"].iloc[-1].endswith(" and more")
    assert part[["low", "high", "typical"]].iloc[0].tolist() == [0, 0, 0]


def test_a_frequent_value_at_the_top():
    rng = np.random.default_rng(7)
    x = np.minimum(rng.normal(size=1000), 0.3)
    labels = _buckets(univariate_auc(pd.DataFrame({"x": x}), x > 0), "x")["label"]
    assert labels.iloc[-1] == "0.3"
    assert labels.iloc[-2].endswith(" to 0.3")


def test_one_value_with_one_row_has_no_name():
    kids = np.repeat([0, 1, 2, 14], [700, 700, 599, 1])
    y = np.arange(2000) % 5 == 0
    part = _buckets(univariate_auc(pd.DataFrame({"kids": kids}), y), "kids")
    assert part["label"].tolist() == ["0", "1", "2 and more"]
    assert part["high"].iloc[-1] == np.inf
    assert (part["n"] >= 30).all()


def test_small_neighbours_are_joined_in_the_order_of_the_values():
    x = np.repeat([0, 1, 2, 3, 10], [10, 100, 20, 20, 100])
    part = _buckets(univariate_auc(pd.DataFrame({"x": x}), x % 2 == 0), "x")
    assert part["label"].tolist() == ["below 2", "2 to 3", "10"]
    assert part["n"].tolist() == [110, 40, 100]


def test_join():
    def join(rows, fewest):
        return module._join(np.array(rows), fewest).tolist()

    assert join([5, 5, 5], 5) == [0, 1, 2]
    assert join([3, 3, 3, 3], 5) == [0, 0, 1, 1]
    assert join([5, 1, 1], 5) == [0, 0, 0]
    assert join([1, 1], 5) == [0, 0]
    assert join([0, 5, 0, 5, 0], 5) == [0, 0, 1, 1, 1]


def test_ordered_words_keep_their_order():
    sizes = pd.Categorical(
        np.repeat(["L", "S", "M", "XS"], [500, 200, 300, 5]),
        ["XS", "S", "M", "L"],
        ordered=True,
    )
    y = np.arange(1005) % 3 == 0
    result = univariate_auc(pd.DataFrame({"size": sizes}), y)
    assert _buckets(result, "size")["label"].tolist() == ["XS to S", "M", "L"]
    assert _row(result, "size")["auc"] == pytest.approx(roc_auc_score(y, sizes.codes))


def test_words_stand_by_rate_and_rare_ones_are_joined():
    x = np.repeat(["low", "high", "rare1", "rare2"], [500, 500, 20, 15])
    y = np.r_[np.arange(500) < 50, np.arange(500) < 200, np.arange(35) < 30]
    part = _buckets(univariate_auc(pd.DataFrame({"x": x}), y), "x")
    assert part["label"].tolist() == ["high", "low", "(any other value)"]
    assert part["n"].tolist() == [500, 500, 35]


def test_a_rare_word_alone_is_not_shown_by_name():
    x = np.repeat(["a", "b", "secret"], [500, 40, 3])
    y = np.arange(543) % 2 == 0
    part = _buckets(univariate_auc(pd.DataFrame({"x": x}), y), "x")
    assert part["label"].tolist() == ["a", "(any other value)"]
    assert part["n"].tolist() == [500, 43]


def test_thousands_of_words():
    rng = np.random.default_rng(8)
    words = np.char.add("w", rng.zipf(1.5, 20_000).astype(str))
    part = _buckets(
        univariate_auc(pd.DataFrame({"x": words}), rng.random(20_000) < 0.2), "x"
    )
    assert len(part) <= 51
    assert part["label"].iloc[-1] == "(any other value)"


def test_only_the_most_frequent_words_are_kept():
    x = np.repeat([f"w{i:02d}" for i in range(80)], 50 + np.arange(80))
    y = np.arange(len(x)) % 4 == 0
    X = pd.DataFrame({"x": x})
    part = _buckets(univariate_auc(X, y), "x")
    assert len(part) == 51  # max_categories of the policy, and the others
    assert "w30" in set(part["label"]) and "w29" not in set(part["label"])
    schema = profile_features(X, {"drift": {"max_categories": 5}})
    assert len(_buckets(univariate_auc(X, y, schema=schema), "x")) == 6


def test_few_yes_rows_make_fewer_buckets():
    rng = np.random.default_rng(9)
    X = pd.DataFrame({"x": rng.normal(size=20_000)})
    y = np.arange(20_000) % 1000 == 0
    result = univariate_auc(X, y)
    assert result.min_rows == 5000
    assert len(result.buckets) == 4
    assert len(univariate_auc(X, y, min_events=10).buckets) == 2


@pytest.mark.parametrize("n_yes", [1, 9])
def test_too_few_yes_rows(n_yes):
    y = np.arange(1000) < n_yes
    X = pd.DataFrame({"x": np.arange(1000.0), "word": np.tile(["a", "b"], 500)})
    result = univariate_auc(X, y)
    assert set(result.table["direction"]) == {"too_few"}
    assert result.table["pvalue_adjusted"].isna().all()
    assert _row(result, "x")["auc"] == 0.0


def test_one_column_with_twenty_rows():
    result = univariate_auc(pd.DataFrame({"x": range(20)}), [0, 1] * 10)
    assert result.table["direction"].tolist() == ["too_few"]
    assert result.buckets["label"].tolist() == ["(any number)"]


# --------------------------------------------------------------------------- #
# Empty cells, kinds and types
# --------------------------------------------------------------------------- #


def test_empty_cells_are_judged_apart():
    rng = np.random.default_rng(10)
    y = rng.random(3000) < 0.2
    x = pd.DataFrame(
        {
            "full": rng.normal(size=3000),
            "few": np.r_[[np.nan] * 5, rng.normal(size=2995)],
            "nothing": np.where(rng.random(3000) < 0.3, np.nan, rng.normal(size=3000)),
            "fewer_yes": np.where(rng.random(3000) < 0.3 * ~y, np.nan, 1.0),
        }
    )
    result = univariate_auc(x, y)
    words = result.table.set_index("feature")["missing_direction"]
    assert pd.isna(words["full"])
    assert words.drop("full").to_dict() == {
        "few": "too_few",
        "nothing": "not_shown",
        "fewer_yes": "falls",
    }
    assert _row(result, "fewer_yes")["note"] == "one_value"
    assert _buckets(result, "few")["missing"].tolist()[-1]


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("value", ["closed", 1.0, "number"])
def test_a_value_that_only_one_class_has_is_a_complete_separation(value, swap):
    rng = np.random.default_rng(12)
    y = rng.random(1000) < 0.3
    cells = pd.Series(rng.normal(size=1000) if value == "number" else [value] * 1000)
    X = pd.DataFrame({"leak": cells.where(y)})
    row = _row(univariate_auc(X, ~y if swap else y), "leak")
    assert "complete_separation" in row["note"].split(", ")
    assert row["missing_direction"] == ("rises" if swap else "falls")
    # one row of the other class among the empty cells: no longer complete
    X.loc[np.flatnonzero(y)[0], "leak"] = np.nan
    if value != "number":
        row = _row(univariate_auc(X, ~y if swap else y), "leak")
        assert "complete_separation" not in row["note"]


def test_what_is_left_out():
    n = 400
    X = pd.DataFrame(
        {
            "x": np.arange(n, dtype=float),
            "constant": 1,
            "empty": np.nan,
            "code": [f"c{i}" for i in range(n)],
            "day": pd.date_range("2020-01-01", periods=n),
            "text": ["some words"] * n,
            "key": np.arange(n) + 10**6,
        }
    )
    schema = profile_features(
        X, {"kinds": {"text": "text"}, "roles": {"identifier": ["key"]}}
    )
    result = univariate_auc(X, X["x"] > 200, schema=schema)
    assert result.table["feature"].tolist() == ["x"]
    assert result.left_out == {
        "constant": "constant",
        "empty": "empty",
        "code": "identifier_like",
        "day": "kind_not_compared",
        "text": "kind_not_compared",
    }


def test_nothing_is_left():
    result = univariate_auc(pd.DataFrame({"x": [1.0] * 10}), [0, 1] * 5)
    assert not len(result.table) and not len(result.buckets)
    assert result.left_out == {"x": "constant"}


def test_numbers_that_are_names_are_words():
    x = np.repeat([10, 20, 30], 200)
    X = pd.DataFrame({"plan": x})
    y = np.isin(np.arange(600) % 20, (0, 1)) | (x == 20) & (np.arange(600) % 2 == 0)
    schema = profile_features(X, {"kinds": {"plan": "categorical_nominal"}})
    result = univariate_auc(X, y, schema=schema)
    assert _row(result, "plan")["direction"] == "differs"
    assert np.isnan(_row(result, "plan")["auc"])
    assert _buckets(result, "plan")["label"].iloc[0] == "20"


def test_an_order_that_is_not_known():
    X = pd.DataFrame({"size": np.tile(["S", "M", "L"], 100)})
    schema = profile_features(X, {"kinds": {"size": "categorical_ordinal"}})
    row = _row(univariate_auc(X, [0, 1] * 150, schema=schema), "size")
    assert row["note"] == "order_unknown"
    assert np.isnan(row["auc"])


@pytest.mark.parametrize(
    "dtype", ["int8", "uint64", "float32", "Int64", "Float64", "object"]
)
def test_the_same_result_for_each_type(dtype):
    rng = np.random.default_rng(11)
    x = pd.Series(rng.integers(0, 100, 800))
    y = rng.random(800) < x / 200
    expected = univariate_auc(pd.DataFrame({"x": x.astype(float)}), y)
    result = univariate_auc(pd.DataFrame({"x": x.astype(dtype)}), y)
    pd.testing.assert_frame_equal(result.buckets, expected.buckets)
    assert _row(result, "x")["auc"] == _row(expected, "x")["auc"]


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "object", "boolean", "string"])
def test_nullable_columns(dtype):
    values = {"boolean": [True, False, pd.NA], "string": ["a", "b", pd.NA]}
    x = pd.Series(values.get(dtype, [1, 0, pd.NA]) * 200, dtype=dtype)
    y = np.tile([1, 0, 0, 1, 0, 1], 100)
    row = _row(univariate_auc(pd.DataFrame({"x": x}), y), "x")
    assert (row["n"], row["n_missing"]) == (400, 200)
    assert row["auc_buckets"] > 0.6


def test_nan_beside_na_is_missing_too():
    x = pd.arrays.FloatingArray(
        np.tile([np.nan, 1.0, 2.0, 3.0], 100), np.tile([False, False, False, True], 100)
    )
    assert pd.isna(x).sum() == 100  # pandas does not count the NaN
    y = np.arange(400) % 3 == 0
    row = _row(univariate_auc(pd.DataFrame({"x": x}), y), "x")
    assert (row["n"], row["n_missing"]) == (200, 200)


def test_large_whole_numbers_stay_apart():
    # as float64, the values 199 and 200 of these are one number
    x = 2**60 + 64 * np.arange(400)
    assert float(x[199]) == float(x[200])
    result = univariate_auc(pd.DataFrame({"x": x}), np.arange(400) >= 200)
    assert _row(result, "x")["auc"] == 1.0


def test_infinity_is_in_the_first_and_the_last_bucket():
    rng = np.random.default_rng(12)
    x = rng.normal(size=1000)
    x[:20], x[20:40] = np.inf, -np.inf
    y = rng.random(1000) < 0.3
    result = univariate_auc(pd.DataFrame({"x": x}), y)
    part = _buckets(result, "x")
    assert part["n"].sum() == 1000
    assert part["low"].iloc[0] == -np.inf and part["high"].iloc[-1] == np.inf
    order = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    order[:20], order[20:40] = 1000, -1
    assert _row(result, "x")["auc"] == pytest.approx(roc_auc_score(y, order))


# --------------------------------------------------------------------------- #
# Rows that belong together
# --------------------------------------------------------------------------- #


def _customers(rng, n_groups=300, n_each=10, effect=0.0, same_target=True):
    """Ten rows for each customer. With ``effect=0`` no column says anything."""
    code = np.repeat(np.arange(n_groups), n_each)
    risk = rng.normal(size=n_groups)
    if same_target:
        y = (risk > np.quantile(risk, 0.8))[code]
    else:
        y = rng.random(len(code)) < 1 / (1 + np.exp(1.8 - 1.5 * risk[code]))
    age = rng.normal(size=n_groups) + effect * risk
    X = pd.DataFrame(
        {
            "age": age[code],
            "visit": age[code] + rng.normal(size=len(code)),
            "town": rng.choice(list("abcd"), n_groups)[code],
            "gap": np.where(
                (rng.random(n_groups) < 0.3)[code], np.nan, rng.normal(size=len(code))
            ),
        }
    )
    return X, y, code


def _has_a_word(result):
    silent = {"not_shown", "too_few"}
    words = set(result.table["direction"]) | set(
        result.table["missing_direction"].dropna()
    )
    return not words <= silent


@pytest.mark.parametrize("same_target", [True, False])
def test_ten_rows_of_a_customer_are_no_ten_proofs(same_target):
    false = {"rows": 0, "groups": 0}
    schema = None
    for seed in range(60):
        rng = np.random.default_rng(seed)
        X, y, code = _customers(rng, same_target=same_target)
        schema = schema or profile_features(X)
        false["rows"] += _has_a_word(univariate_auc(X, y, schema=schema))
        false["groups"] += _has_a_word(
            univariate_auc(X, y, groups=code, schema=schema)
        )
    assert false["rows"] > 30  # without groups most tables have a false word
    assert false["groups"] <= 7  # more than 7 of 60 at 5% has a chance of 1%


def test_a_true_effect_is_found_between_customers():
    X, y, code = _customers(np.random.default_rng(0), effect=1.0)
    result = univariate_auc(X, y, groups=code)
    words = result.table.set_index("feature")["direction"]
    assert words["age"] == words["visit"] == "rises"
    assert words["town"] == "not_shown"


def test_groups_change_the_doubt_and_not_the_value():
    X, y, code = _customers(np.random.default_rng(1), effect=0.5)
    one = univariate_auc(X, y, min_count=300, min_events=1)
    other = univariate_auc(X, y, groups=code, min_events=1)
    assert one.min_rows == other.min_rows == 300
    for name in ("age", "visit"):
        a, b = _row(one, name), _row(other, name)
        assert a["auc"] == b["auc"]
        assert b["auc_high"] - b["auc_low"] > 1.4 * (a["auc_high"] - a["auc_low"])
        assert b["pvalue_adjusted"] > a["pvalue_adjusted"]
        same = ["label", "n", "n_positive", "rate", "lift", "typical"]
        a, b = _buckets(one, name), _buckets(other, name)
        pd.testing.assert_frame_equal(a[same], b[same])
        assert (b["rate_low"] <= a["rate_low"]).all()
        assert (b["rate_high"] >= a["rate_high"]).all()
        wider = (b["rate_high"] - b["rate_low"]) / (a["rate_high"] - a["rate_low"])
        assert wider.mean() > 1.4


def test_groups_never_make_a_column_look_surer():
    # one yes and one no row in each pair, and both have nearly the same value
    rng = np.random.default_rng(1)
    code = np.repeat(np.arange(400), 2)
    X = pd.DataFrame({"x": rng.normal(size=400)[code] + 0.1 * rng.normal(size=800)})
    y = np.tile([True, False], 400)
    one = univariate_auc(X, y, min_count=60)
    other = univariate_auc(X, y, groups=code)
    assert one.min_rows == other.min_rows == 60
    pd.testing.assert_frame_equal(one.table, other.table)
    pd.testing.assert_frame_equal(one.buckets, other.buckets)


def test_a_rare_value_without_a_yes_is_no_proof_for_groups_either():
    y, x = np.arange(4950) < 100, np.arange(4950) >= 4800
    counts = module._count(x, y)
    alone = module._rank_auc(counts.yes, counts.rows, 0.95)[3]
    row = np.repeat(np.arange(4950), 5)
    cells = module._Cells(x[row].astype(int), y[row], row, 4950, 5.0)
    copies = module._rank_auc(5 * counts.yes, 5 * counts.rows, 0.95, cells)[3]
    assert copies == pytest.approx(alone, rel=0.05)
    assert copies > 0.05


def test_the_width_of_the_interval_is_that_of_new_customers():
    # how far the AUC of new tables lies apart, against what one table says about it
    seen, said = [], []
    for seed in range(400):
        X, y, code = _customers(
            np.random.default_rng(seed), 150, effect=0.7, same_target=False
        )
        cells = module._Cells(
            np.argsort(np.argsort(X["visit"].to_numpy())), y, code, 150, 10.0
        )
        counts = module._count(X["visit"].to_numpy(), y)
        auc, low, high, _ = module._rank_auc(counts.yes, counts.rows, 0.95, cells)
        seen.append(np.log(auc / (1 - auc)))
        said.append(np.log(high / (1 - high)) - np.log(low / (1 - low)))
    assert np.mean(said) / 3.92 == pytest.approx(np.std(seen), rel=0.1)


def test_design_effects():
    groups = module._Groups(np.repeat(np.arange(200), 5), 200, 5.0)
    rng = np.random.default_rng(2)
    whole = np.repeat(rng.random(200) < 0.3, 5)  # five equal rows are one row
    bucket = np.repeat(np.arange(200) % 2, 5)
    np.testing.assert_allclose(
        module._design_effects(bucket, whole, groups, 2), 5.0, rtol=0.02
    )
    alone = rng.random(1000) < 0.3
    assert (module._design_effects(bucket, alone, groups, 2) < 1.4).all()
    never = np.zeros(1000, dtype=bool)  # no variance: each group counts once
    assert module._design_effects(bucket, never, groups, 3).tolist() == [5, 5, 1]


def test_both_ways_to_count_pairs_agree():
    rng = np.random.default_rng(3)
    pairs, positive = rng.integers(0, 500, 1000), rng.random(1000) < 0.3
    dense = module._pair_counts(pairs, positive, 500)
    sparse = module._pair_counts(pairs, positive, 5000)
    for one, other in zip(dense, sparse):
        np.testing.assert_array_equal(one, other)


@pytest.mark.parametrize("dtype", [int, str, "category"])
def test_how_groups_are_given(dtype):
    X, y, code = _customers(np.random.default_rng(3), effect=0.5)
    names = pd.Series(code + 1000).astype(dtype)
    expected = univariate_auc(X, y, groups=names)
    assert expected.n_groups == 300
    with_column = X.assign(customer=names)
    schema = profile_features(with_column, {"roles": {"group": ["customer"]}})
    for result in (
        univariate_auc(X, y, groups=names.to_numpy()),
        univariate_auc(with_column, y, groups="customer"),
        univariate_auc(with_column, y, schema=schema),
    ):
        pd.testing.assert_frame_equal(result.table, expected.table)
    assert univariate_auc(with_column, y, groups="customer").left_out == {
        "customer": "groups"
    }


def test_rows_that_all_stand_alone(known):
    X, y = known
    result = univariate_auc(X, y, groups=np.arange(len(X)))
    pd.testing.assert_frame_equal(result.table, univariate_auc(X, y).table)
    assert result.n_groups == len(X)


def test_a_copy_of_the_target_counts_groups():
    X, y, code = _customers(np.random.default_rng(4))
    X["copy"] = y
    first = univariate_auc(X, y, groups=code).table.iloc[0]
    assert first["feature"] == "copy" and first["direction"] == "rises"
    assert 1e-80 < first["pvalue_adjusted"] < 1e-30  # 300 customers, not 3,000 rows
    assert first["pvalue_adjusted"] > 1e200 * _row(univariate_auc(X, y), "copy")[
        "pvalue_adjusted"
    ]


def test_few_groups_are_too_few():
    rng = np.random.default_rng(5)
    code = np.repeat(np.arange(5), 1000)
    X = pd.DataFrame({"x": rng.normal(size=5000)})
    y = rng.random(5000) < 0.5
    assert univariate_auc(X, y, groups=code).table["direction"][0] == "too_few"
    # one customer with nearly all rows does not count as many
    code = np.r_[np.zeros(4500, dtype=int), np.arange(1, 501)]
    assert univariate_auc(X, y, groups=code).table["direction"][0] == "too_few"


def _few_customers_with_most_yes(rng, large):
    """1,000 customers with two rows, and ``large`` ones with 100 yes rows each."""
    code = np.repeat(np.arange(1000 + large), np.r_[np.full(1000, 2), [100] * large])
    y = np.where(code >= 1000, True, rng.random(len(code)) < 0.02)
    silent = {f"x{i}": rng.normal(size=code[-1] + 1)[code] for i in range(4)}
    return pd.DataFrame(silent), y, code


def test_yes_rows_of_three_customers_are_three_proofs():
    # without the rule, 17 of 80 such columns had a p-value below 0.05
    for seed in range(20):
        X, y, code = _few_customers_with_most_yes(np.random.default_rng(seed), 3)
        for target in (y, ~y):
            result = univariate_auc(X, target, groups=code)
            assert set(result.table["direction"]) == {"too_few"}


@pytest.mark.parametrize("min_events", [1, 5, 8])
def test_fewest_rows_for_the_groups_of_each_class(min_events):
    # yes: groups of 6, 2 and 2 rows; no: ten groups of one row
    codes = np.r_[np.repeat([0, 1, 2], [6, 2, 2]), np.arange(3, 13)]
    positive = np.arange(20) < 10
    groups = module._Groups(codes, 13, 1.0)
    # 100 / 44 groups of yes: a bucket needs min_events * 44 / 100 of all 20 rows
    expected = int(np.ceil(min_events * 20 * 44 / 100))
    assert module._fewest_for_events(positive, groups, min_events) == expected
    assert module._fewest_for_events(~positive, groups, min_events) == expected


def test_few_large_groups_of_yes_give_no_direction_by_luck():
    # eight customers with 60 yes rows each: 38 of 400 false with the normal distribution
    code = np.repeat(np.arange(2008), np.r_[np.full(2000, 2), np.full(8, 60)])
    false = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        y = np.where(code >= 2000, True, rng.random(len(code)) < 0.02)
        x = rng.normal(size=2008)[code]
        column = module._count(x, y)
        place = np.searchsorted(column.distinct, x)
        one = module._Cells(place, y, code, 2008, 1.0)
        false += module._rank_auc(column.yes, column.rows, 0.95, one)[3] < 0.05
    assert false <= 32  # 5% of 400 is 20; more than 32 by luck in 1 of 250


def test_the_degrees_follow_from_the_sizes_of_the_groups():
    rng = np.random.default_rng(1)
    # 12 yes groups and 12 no groups of 5 rows: the degrees are between 11 and 22
    code = np.repeat(np.arange(24), 5)
    y = code < 12
    x = rng.normal(size=24)[code] + rng.normal(size=120)
    column = module._count(x, y)
    one = module._Cells(np.searchsorted(column.distinct, x), y, code, 24, 5.0)
    no = column.rows - column.yes
    below = 2 * np.cumsum(no) - no
    above = 2 * y.sum() - 2 * np.cumsum(column.yes) + column.yes
    auc = float((column.yes * below).sum() / (2 * 60 * 60))
    variance, freedom = module._between_groups(below, above, auc, one)
    wins = (x[y][:, None] > x[~y][None, :]).astype(float)
    of_yes = wins.mean(axis=1).reshape(12, 5).mean(axis=1)
    of_no = wins.mean(axis=0).reshape(12, 5).mean(axis=1)
    a, b = of_yes.var(ddof=1) / 12, of_no.var(ddof=1) / 12
    assert variance == pytest.approx(a + b, rel=1e-12)
    assert freedom == pytest.approx((a + b) ** 2 / ((a**2 + b**2) / 11), rel=1e-12)


def test_large_groups_count_more_for_the_fewest_rows():
    # 200 customers with 1 row and 20 with 100: a row stands in a group of 91 rows
    code = np.repeat(np.arange(220), np.r_[np.full(200, 1), np.full(20, 100)])
    rng = np.random.default_rng(10)
    X, y = pd.DataFrame({"x": rng.normal(size=2200)}), rng.random(2200) < 0.5
    result = univariate_auc(X, y, groups=code)
    assert result.min_rows == int(np.ceil(30 * (200 + 20 * 100**2) / 2200))


def test_one_group_with_nearly_all_rows_has_a_finite_interval():
    code = np.r_[np.zeros(100_000, dtype=int), 1, 1, 2, 2]
    rng = np.random.default_rng(11)
    y = rng.random(len(code)) < 0.5
    y[-4:] = [True, False, True, False]
    X = pd.DataFrame({"x": rng.normal(size=len(code))})
    row = _row(univariate_auc(X, y, groups=code), "x")
    assert row["direction"] == "too_few"
    assert 0 <= row["auc_low"] <= row["auc"] <= row["auc_high"] <= 1


def test_groups_of_one_size_need_no_more_rows():
    X, y, code = _customers(np.random.default_rng(8))
    result = univariate_auc(X, y, groups=code)
    share = min(y.sum(), (~y).sum()) / len(y)
    assert result.min_rows == 10 * max(30, int(np.ceil(5 / share)))


def test_the_order_of_grouped_rows_does_not_matter():
    X, y, code = _customers(np.random.default_rng(6), effect=0.5, same_target=False)
    expected = univariate_auc(X, y, groups=code)
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(len(X))
        result = univariate_auc(X.iloc[order], y[order], groups=code[order])
        pd.testing.assert_frame_equal(result.table, expected.table, check_exact=True)
        pd.testing.assert_frame_equal(
            result.buckets, expected.buckets, check_exact=True
        )


def test_wrong_groups():
    X = pd.DataFrame({"x": np.arange(20.0), "a": [1, 2] * 10, "b": [1, 2] * 10})
    y = [0, 1] * 10
    for groups, message in (
        ([1, None] * 10, "10 of 20 rows have no group"),
        ([1] * 20, "two groups or more"),
        ([1, 2], "groups has 2 values for 20 rows"),
        (pd.Series([1, 2] * 10, index=range(5, 25)), "groups and X have different"),
    ):
        with pytest.raises(ValueError, match=message):
            univariate_auc(X, y, groups=groups)
    with pytest.raises(KeyError, match="nobody"):
        univariate_auc(X, y, groups="nobody")
    schema = profile_features(X, {"roles": {"group": ["a", "b"]}})
    with pytest.raises(ValueError, match="name one with groups"):
        univariate_auc(X, y, schema=schema)
    assert univariate_auc(X, y, schema=schema, groups="a").n_groups == 2


# --------------------------------------------------------------------------- #
# Input and output
# --------------------------------------------------------------------------- #


def test_the_order_of_the_rows_does_not_matter(known):
    X, y = known
    expected = univariate_auc(X, y)
    rng = np.random.default_rng(13)
    for order in (
        rng.permutation(len(X)),
        np.argsort(y, kind="stable"),
        np.argsort(~y, kind="stable"),
    ):
        result = univariate_auc(X.iloc[order], y[order])
        pd.testing.assert_frame_equal(result.table, expected.table, check_exact=True)
        pd.testing.assert_frame_equal(
            result.buckets, expected.buckets, check_exact=True
        )


def test_the_input_is_not_changed(known):
    X, y = known
    before = X.copy(deep=True), y.copy()
    univariate_auc(X, y)
    pd.testing.assert_frame_equal(X, before[0])
    np.testing.assert_array_equal(y, before[1])


@pytest.mark.parametrize(
    ("labels", "options"),
    [
        ([False, True], {}),
        ([0, 1], {}),
        ([0.0, 1.0], {}),
        ([-1, 1], {}),
        (["no", "yes"], {"pos_label": "yes"}),
        ([1, 2], {"pos_label": 2}),
    ],
)
def test_targets(labels, options):
    x = np.arange(400.0)
    y = pd.Series(np.where(x < 200, labels[0], labels[1]))
    if isinstance(labels[0], bool):
        y = x >= 200
    X = pd.DataFrame({"x": x})
    for target in (y, np.asarray(y), list(y)):
        result = univariate_auc(X, target, **options)
        assert _row(result, "x")["auc"] == 1.0
        assert result.base_rate == 0.5
    categorical = pd.Series(np.asarray(y)).astype("category")
    assert _row(univariate_auc(X, categorical, **options), "x")["auc"] == 1.0


@pytest.mark.parametrize(
    ("y", "options", "message"),
    [
        (["a", "b"] * 10, {}, "pos_label"),
        ([1, 2] * 10, {}, "pos_label"),
        ([0, 1] * 10, {"pos_label": 2}, "not one of the classes"),
        ([0, 1, 2, 1] * 5, {}, "two classes, got 3 in 20 rows"),
        (list(range(20)), {}, "for a number y > a_limit"),
        ([1] * 20, {}, "two classes, got 1 in 20 rows"),
        ([0, 1, None, 1] * 5, {}, "5 of 20 rows have no target"),
        ([0, 1] * 9, {}, "18 values for 20 rows"),
        ([[0, 1]] * 20, {}, "one value per row"),
        ([0, 1] * 10, {"ci": 1.0}, "ci must be"),
        ([0, 1] * 10, {"ci": 0}, "ci must be"),
        ([0, 1] * 10, {"min_effect": 0.5}, "min_effect must be"),
        ([0, 1] * 10, {"n_bins": 1}, "n_bins must be at least 2"),
        ([0, 1] * 10, {"min_count": 0}, "min_count must be at least 1"),
        ([0, 1] * 10, {"min_events": 0}, "min_events must be at least 1"),
    ],
)
def test_wrong_input(y, options, message):
    with pytest.raises(ValueError, match=message):
        univariate_auc(pd.DataFrame({"x": range(20)}), y, **options)


def test_wrong_types():
    X, y = pd.DataFrame({"x": range(20)}), [0, 1] * 10
    for options in (
        {"schema": {}},
        {"n_bins": 2.5},
        {"min_events": True},
        {"ci": "0.95"},
        {"min_effect": False},
    ):
        with pytest.raises(TypeError):
            univariate_auc(X, y, **options)
    with pytest.raises(TypeError):
        univariate_auc(X.to_numpy(), y)
    with pytest.raises(ValueError, match="no rows"):
        univariate_auc(X.iloc[:0], [])


def test_rows_are_never_matched_by_place():
    X = pd.DataFrame({"x": range(20)}, index=range(1, 21))
    with pytest.raises(ValueError, match="different indexes"):
        univariate_auc(X, pd.Series([0, 1] * 10))


def test_a_schema_that_does_not_fit():
    X = pd.DataFrame({"x": np.arange(100.0), "z": np.arange(100.0)})
    schema = profile_features(X)
    y = [0, 1] * 50
    with pytest.raises(KeyError, match="'z'"):
        univariate_auc(X[["x"]], y, schema=schema)
    with pytest.raises(ValueError, match="holds string values"):
        univariate_auc(X.assign(z=["a", "b"] * 50), y, schema=schema)


def test_the_policy_of_the_schema_counts():
    rng = np.random.default_rng(14)
    X = pd.DataFrame({"x": rng.normal(size=2000)})
    y = rng.random(2000) < 0.5
    schema = profile_features(X, {"drift": {"n_bins": 4, "min_count": 100}})
    result = univariate_auc(X, y, schema=schema)
    assert len(result.buckets) == 4 and result.min_rows == 100
    result = univariate_auc(X, y, schema=schema, n_bins=6, min_count=50)
    assert len(result.buckets) == 6 and result.min_rows == 50


def test_the_result(known):
    X, y = known
    result = univariate_auc(X, y, ci=0.9)
    assert isinstance(result, UnivariateAUCResult)
    assert (result.n_rows, result.n_positive, result.ci) == (6000, y.sum(), 0.9)
    assert "DataFrame" not in repr(result) and len(repr(result)) < 200
    again = pickle.loads(pickle.dumps(result))
    pd.testing.assert_frame_equal(again.table, result.table)
    wide = univariate_auc(X, y, ci=0.99).table
    assert (wide["auc_low"].dropna() < result.table["auc_low"].dropna()).all()
