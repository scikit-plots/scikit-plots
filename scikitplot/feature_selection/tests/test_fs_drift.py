# scikitplot/feature_selection/tests/test_fs_drift.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""ReferenceProfile: frozen buckets, statuses, metrics and persistence."""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import pytest

from scikitplot.feature_selection import (
    IncompatibleSchemaError,
    ReferenceProfile,
    profile_features,
)


def _train(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "c": rng.choice(list("abc"), n, p=[0.5, 0.3, 0.2]),
            "k": rng.integers(0, 5, n),
            "t": pd.date_range("2020", periods=n, freq="h"),
        }
    )


@pytest.fixture(scope="module")
def reference():
    return ReferenceProfile.fit(_train())


def _status(report):
    return report.set_index("feature")["status"].to_dict()


def test_the_same_distribution_is_stable(reference):
    report = reference.drift(_train(seed=1))
    assert _status(report) == {
        "x": "stable",
        "c": "stable",
        "k": "stable",
        "t": "not_applicable",
    }
    assert (report["psi"].dropna() < 0.1).all()


def test_the_training_data_itself_has_zero_psi(reference):
    report = reference.drift(_train()).set_index("feature")
    assert report.loc["x", "psi"] == pytest.approx(0.0, abs=1e-12)
    assert report.loc["c", "js_distance"] == pytest.approx(0.0, abs=1e-12)


def test_a_shift_is_drift(reference):
    later = _train(seed=2).assign(x=lambda d: d["x"] + 1.5)
    row = reference.drift(later).set_index("feature").loc["x"]
    assert row["status"] == "drift" and 0.0 < row["js_distance"] <= 1.0


def test_missingness_is_part_of_the_distribution(reference):
    later = _train(seed=3)
    later.loc[later.index[:400], "c"] = None
    row = reference.drift(later).set_index("feature").loc["c"]
    assert row["missing_delta"] == pytest.approx(0.4)
    assert row["status"] == "drift"


def test_unseen_categories_are_reported(reference):
    later = _train(seed=4)
    later.loc[later.index[:100], "c"] = "zzz"
    row = reference.drift(later).set_index("feature").loc["c"]
    assert row["unseen_ratio"] == pytest.approx(0.1)


def test_truncated_references_cannot_know_unseen_values():
    train = pd.DataFrame({"c": [f"v{i % 80}" for i in range(4000)]})
    ref = ReferenceProfile.fit(train, policy={"drift": {"max_categories": 10}})
    assert ref.features[0].truncated
    assert ref.drift(train).loc[0, "unseen_ratio"] is None


def test_integer_categories_survive_a_float_cast():
    train = pd.DataFrame({"k": np.arange(1000) % 4})
    later = pd.DataFrame({"k": (np.arange(1000) % 4).astype(float)})
    later.loc[0, "k"] = np.nan
    row = ReferenceProfile.fit(train).drift(later).loc[0]
    assert row["unseen_ratio"] == 0.0 and row["status"] == "stable"


def test_mixed_types_sharing_a_key_are_refused():
    train = pd.DataFrame({"c": pd.Series([1, "1", "a", "b"] * 20, dtype=object)})
    schema = profile_features(train, {"kinds": {"c": "categorical_nominal"}})
    with pytest.raises(ValueError, match="share the category key"):
        ReferenceProfile.fit(train, schema)


@pytest.mark.parametrize(
    ("later", "status"),
    [
        (lambda d: d.drop(columns=["x"]), "missing_column"),
        (lambda d: d.assign(x=d["x"].astype(str) + "!"), "type_changed"),
        (lambda d: d.head(10), "insufficient"),
    ],
)
def test_structural_statuses(reference, later, status):
    report = reference.drift(later(_train(seed=5)))
    assert _status(report)["x"] == status


def test_infinities_fall_in_the_end_buckets(reference):
    later = _train(seed=6)
    later.loc[later.index[:5], "x"] = np.inf
    report = reference.drift(later).set_index("feature")
    assert report.loc["x", "status"] in ("stable", "warn")


# --------------------------------------------------------------------------- #
# A column that has lost its values
# --------------------------------------------------------------------------- #


def _kinds(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "number": rng.gamma(2, 9, n),
            "count": rng.integers(0, 6, n),
            "text": rng.choice(list("abc"), n),
            "yes_no": rng.random(n) < 0.4,
        }
    )


def _share_filled(rows, filled):
    """``rows`` rows of a number, the first ``filled`` of them with a value."""
    values = np.arange(float(rows))
    return pd.DataFrame({"x": np.where(values < filled, values, np.nan)})


def _psi_by_hand(before, now, epsilon=1e-4):
    pairs = [(max(b, epsilon), max(n, epsilon)) for b, n in zip(before, now)]
    return sum((n - b) * math.log(n / b) for b, n in pairs)


@pytest.fixture(scope="module")
def full():
    return ReferenceProfile.fit(_kinds(5000))


@pytest.mark.parametrize("empty", [np.nan, None, pd.NA], ids=["NaN", "None", "NA"])
@pytest.mark.parametrize("left", [40, 29, 1, 0])
@pytest.mark.parametrize("feature", ["number", "count", "text", "yes_no"])
def test_a_column_that_lost_its_values_is_drift(full, feature, left, empty):
    later = _kinds(4000, seed=1)
    later[feature] = later[feature].astype(object)
    later.loc[later.index >= left, feature] = empty
    report = full.drift(later).set_index("feature")
    row = report.loc[feature]
    assert row["status"] == "drift"
    assert row["missing_current"] == (4000 - left) / 4000
    buckets = next(f for f in full.features if f.name == feature)
    now = buckets.bucket_counts(later[feature]) / 4000
    psi = _psi_by_hand(buckets.proportions, now)
    if left < 30:
        psi = max(psi, _psi_by_hand([1, 0], [left / 4000, 1 - left / 4000]))
    assert row["psi"] == pytest.approx(psi, rel=1e-12) and psi > 13
    assert 0.9 < row["js_distance"] < 1 + 1e-9
    assert set(report["status"].drop(feature)) == {"stable"}


@pytest.mark.parametrize("dtype", ["Float64", "Int64", "string", "category", "boolean"])
def test_a_column_with_a_type_of_pandas_lost_its_values(full, dtype):
    kinds = {"Float64": "number", "Int64": "count", "boolean": "yes_no"}
    feature = kinds.get(dtype, "text")
    later = _kinds(4000, seed=1)
    column = later[feature].astype(dtype)
    for left in (29, 0):
        later[feature] = column.where(later.index < left)
        report = full.drift(later).set_index("feature")
        assert report.loc[feature, "status"] == "drift"


@pytest.mark.parametrize(
    ("before", "rows", "filled", "status"),
    [
        (5000, 20, 0, "insufficient"),  # few rows, not a loss
        (5000, 29, 0, "insufficient"),
        (5000, 30, 0, "drift"),
        (5000, 31, 29, "drift"),  # two of 31 are missing, none of 5,000 was
        (5000, 30, 29, "insufficient"),  # one of 30: a PSI of 0.19
        (50, 40, 0, "insufficient"),  # 99% empty in the training too
        (50, 4000, 29, "insufficient"),
        (50, 45, 29, "insufficient"),  # values came, none was lost
        (50, 45, 40, "drift"),
        (250, 30, 0, "insufficient"),  # 95% empty: such a table is common
        (250, 599, 0, "insufficient"),
        (250, 600, 0, "drift"),  # 30 values were to be expected
    ],
)
def test_few_values_are_a_loss_only_where_enough_were_expected(
    before, rows, filled, status
):
    own = ReferenceProfile.fit(_share_filled(5000, before))
    row = own.drift(_share_filled(rows, filled)).loc[0]
    assert row["status"] == status
    assert pd.isna(row["psi"]) == (status == "insufficient")
    assert row["missing_current"] == (rows - filled) / rows


def test_the_same_data_does_not_lose_its_values_by_chance():
    rng = np.random.default_rng(0)
    for missing in (0.0, 0.1, 0.6, 0.95):
        own = ReferenceProfile.fit(_share_filled(5000, round(5000 * (1 - missing))))
        for rows in (30, 34, 40, 75, 600):
            for _ in range(200):
                filled = int(rng.binomial(rows, 1 - missing))
                if filled < 30:
                    status = own.drift(_share_filled(rows, filled)).loc[0, "status"]
                    assert status == "insufficient", (missing, rows, filled)


def test_the_number_agrees_with_the_status():
    """The floor ``epsilon`` can hide a loss in many small buckets."""
    train = pd.DataFrame({"c": [f"v{i}" for i in range(10)] * 30 + [None] * 700})
    policy = {"drift": {"epsilon": 0.05}, "kinds": {"c": "categorical_nominal"}}
    own = ReferenceProfile.fit(train, policy=policy)
    later = pd.DataFrame({"c": pd.Series([None] * 200, dtype=object)})
    row = own.drift(later).loc[0]
    all_buckets = _psi_by_hand([0.03] * 10 + [0.7], [0] * 10 + [1], epsilon=0.05)
    two_buckets = _psi_by_hand([0.3, 0.7], [0, 1], epsilon=0.05)
    assert all_buckets < 0.25 < two_buckets
    assert row["status"] == "drift"
    assert row["psi"] == pytest.approx(two_buckets, rel=1e-12)


def test_enough_values_are_judged_by_all_buckets_alone():
    """30 values are enough: the PSI of two buckets, which is larger, stays out."""
    train = pd.DataFrame({"c": [f"v{i}" for i in range(10)] * 30 + [None] * 700})
    policy = {"drift": {"epsilon": 0.05}, "kinds": {"c": "categorical_nominal"}}
    own = ReferenceProfile.fit(train, policy=policy)
    later = pd.DataFrame({"c": [f"v{i}" for i in range(10)] * 3 + [None] * 970})
    row = own.drift(later).loc[0]
    all_buckets = _psi_by_hand([0.03] * 10 + [0.7], [0.003] * 10 + [0.97], 0.05)
    assert all_buckets < _psi_by_hand([0.3, 0.7], [0.03, 0.97], 0.05)
    assert row["psi"] == pytest.approx(all_buckets, rel=1e-12)
    assert row["status"] == "stable"


def test_a_column_that_was_empty_in_the_training_is_not_compared():
    own = ReferenceProfile.fit(_share_filled(5000, 0))
    assert own.drift(_share_filled(4000, 4000)).loc[0, "status"] == "not_applicable"


def test_a_week_that_lost_its_values_is_drift(full):
    later = _kinds(5 * 168, seed=2)
    later["day"] = pd.date_range("2026-01-05", periods=len(later), freq="h")
    third = later["day"].dt.isocalendar().week.to_numpy() == 4
    assert third.sum() == 168
    later["number"] = later["number"].mask(third)
    report = full.drift_over_time(later, "day", freq="W")
    status = report[report["feature"] == "number"]["status"].tolist()
    assert status == ["stable", "stable", "drift", "stable", "stable"]
    assert set(report[report["feature"] != "number"]["status"]) == {"stable"}


def test_thresholds_come_from_the_policy():
    strict = ReferenceProfile.fit(
        _train(), policy={"drift": {"psi_warn": 0.0, "psi_alert": 0.001}}
    )
    assert _status(strict.drift(_train(seed=7)))["x"] == "drift"


def _claims(zeros, scale=1, seed=0, n=5000):
    """Amounts of money, most of them 0: a claim, a refund, a late fee."""
    rng = np.random.default_rng([seed, int(zeros * 100), scale, n])
    amount = rng.lognormal(6, 1, n) * scale
    amount[rng.random(n) < zeros] = 0
    return pd.DataFrame({"claim": amount})


def _often(value, share, others, seed=0):
    """``others``, where a share of the rows holds ``value``."""
    values = np.array(others, dtype=float)
    rng = np.random.default_rng(seed)
    values[rng.random(len(values)) < share] = value
    return pd.DataFrame({"x": values})


def _as_number(column, **drift):
    """A policy that compares ``column`` as a number, also in a small table."""
    return {
        "kinds": {column: "numeric_continuous"},
        "overrides": {column: {"identifier_like": False}},
        "drift": drift,
    }


def _normal(mean=0.0, n=5000, seed=0):
    return np.random.default_rng(seed).normal(mean, 1.0, n)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("zeros", [0.5, 0.8, 0.9, 0.92, 0.95])
def test_a_number_that_is_mostly_zero_drifts(zeros, seed):
    own = ReferenceProfile.fit(_claims(zeros, seed=seed))
    again = own.drift(_claims(zeros, seed=seed + 100)).iloc[0]
    fewer_zeros = own.drift(_claims(0.10, seed=seed)).iloc[0]
    larger = own.drift(_claims(zeros, 20, seed=seed)).iloc[0]
    assert again["status"] == "stable" and again["psi"] < 0.02
    assert fewer_zeros["status"] == "drift" and fewer_zeros["psi"] > 0.7
    # with 95% zeros only 5% of the rows have changed
    assert larger["status"] == ("warn" if zeros == 0.95 else "drift")


@pytest.mark.parametrize(("zeros", "borders"), [(0.5, 6), (0.8, 4), (0.95, 4)])
def test_chance_does_not_choose_the_buckets(zeros, borders):
    found = {
        len(ReferenceProfile.fit(_claims(zeros, seed=seed)).features[0].cuts)
        for seed in range(20)
    }
    assert found == {borders}


@pytest.mark.parametrize("n", [5, 9, 77, 500, 5000])
@pytest.mark.parametrize("n_bins", [1, 2, 10, 10_000])
@pytest.mark.parametrize("draw", ["normal", "lognormal", "rounded", "whole"])
def test_a_number_without_a_frequent_value_has_plain_quantiles(draw, n_bins, n):
    rng = np.random.default_rng(n)
    values = {
        "normal": lambda: rng.normal(size=n),
        "lognormal": lambda: rng.lognormal(3, 2, n),
        # each value stands twice at most: never more rows than a bucket
        "rounded": lambda: np.round(np.linspace(-3, 3, n), 3),
        "whole": lambda: rng.permutation(n) * 1000,
    }[draw]()
    train = pd.DataFrame({"x": values})
    ref = ReferenceProfile.fit(train, policy=_as_number("x", n_bins=n_bins)).features[0]
    points = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    assert ref.cuts == tuple(np.unique(np.quantile(values, points)))


@pytest.mark.parametrize(
    ("value", "others"),
    [
        (0.0, np.random.default_rng(3).lognormal(6, 1, 5000)),
        (-0.0, np.random.default_rng(3).lognormal(6, 1, 5000)),
        (0.0, _normal()),
        (0.1, _normal()),
        (100.0, np.random.default_rng(3).uniform(0, 100, 5000)),
        (sys.float_info.max, _normal()),
        (-sys.float_info.max, _normal()),
    ],
    ids=["low", "minus-zero", "middle", "fraction", "high", "largest", "smallest"],
)
@pytest.mark.parametrize("share", [0.15, 0.5, 0.94, 0.99])
def test_a_frequent_value_has_a_bucket_of_its_own(value, others, share):
    train = _often(value, share, others)
    # before NumPy 2, profiling stops at the largest number
    schema = profile_features(_often(1.5, share, others))
    ref = ReferenceProfile.fit(train, schema).features[0]
    own = ref.bucket_counts(pd.Series([value]))
    beside = ref.bucket_counts(train.loc[train["x"] != value, "x"])
    assert not (own.astype(bool) & beside.astype(bool)).any()
    assert np.dot(own, ref.proportions) == pytest.approx((train["x"] == value).mean())
    assert np.isfinite(ref.cuts).all()


def test_two_frequent_values_and_what_lies_between():
    def table(middle, seed):
        values = _often(0, 0.45, _normal(middle, seed=seed), seed)["x"]
        return _often(99, 0.45, values, seed + 50)

    own = ReferenceProfile.fit(table(50, 0))
    assert {0.0, 99.0} < set(own.features[0].cuts)
    assert _status(own.drift(table(50, 1))) == {"x": "stable"}
    assert _status(own.drift(table(70, 2))) == {"x": "drift"}


def test_values_around_a_frequent_one_in_the_middle_are_seen():
    own = ReferenceProfile.fit(_often(0, 0.9, _normal()))
    assert _status(own.drift(_often(0, 0.9, _normal(seed=1), 1))) == {"x": "stable"}
    assert _status(own.drift(_often(0, 0.9, _normal(50), 1))) == {"x": "drift"}
    assert _status(own.drift(_often(0, 0.9, _normal(-50), 1))) == {"x": "drift"}


def test_a_limit_that_moves_is_seen():
    amounts = np.random.default_rng(3).uniform(0, 100, 5000)
    own = ReferenceProfile.fit(_often(100, 0.92, amounts))
    assert _status(own.drift(_often(100, 0.92, amounts, 1))) == {"x": "stable"}
    assert _status(own.drift(_often(200, 0.92, amounts, 1))) == {"x": "drift"}


@pytest.mark.parametrize("n", [40, 100, 500, 5000])
@pytest.mark.parametrize("zeros", [0.2, 0.5, 0.8, 0.95, 0.99])
def test_the_other_buckets_are_few_and_hold_enough_values(zeros, n):
    train = _claims(zeros, n=n)
    ref = ReferenceProfile.fit(train, policy=_as_number("claim")).features[0]
    counts = np.rint(np.asarray(ref.proportions) * n)[2:-1]  # above 0
    assert len(ref.proportions) - 3 <= max(3, round(10 * (1 - zeros)) + 1)
    assert len(counts) == 1 or counts.min() >= min(30, n // 10) - 1


@pytest.mark.parametrize(
    ("zeros", "policy", "borders"),
    [
        (2500, {"n_bins": 20}, 2 + 9),
        (2500, {"n_bins": 4}, 2 + 2),
        (2500, {"n_bins": 2}, 1),  # half of the rows are not more than a bucket
        (4750, {"n_bins": 2}, 2),
        (4750, {"n_bins": 3}, 2 + 1),
        (4750, {"min_count": 83}, 2 + 2),
        (4750, {"min_count": 84}, 2 + 1),
        (4750, {"min_count": 126}, 2),
        (2500, {"min_count": 5000}, 2 + 4),  # an even bucket has only 500
    ],
)
def test_the_buckets_of_the_others_follow_the_policy(zeros, policy, borders):
    amounts = np.arange(1.0, 5001.0 - zeros)
    train = pd.DataFrame({"x": np.append(np.zeros(zeros), amounts)})
    own = ReferenceProfile.fit(train, policy={"drift": policy})
    assert len(own.features[0].cuts) == borders


def test_missing_and_infinite_values_beside_a_frequent_one():
    train = _claims(0.92)
    train.loc[:199, "claim"] = np.nan
    train.loc[200:209, "claim"] = np.inf
    train.loc[210:219, "claim"] = -np.inf
    own = ReferenceProfile.fit(train)
    ref = own.features[0]
    assert np.isfinite(ref.cuts).all() and ref.proportions[-1] == 0.04
    assert ref.proportions[0] == 10 / 5000  # only minus infinity is below 0
    assert own.drift(train).loc[0, "psi"] == 0


def test_the_border_above_zero_is_a_normal_number():
    # a library built with -ffast-math can make the processor read smaller ones as 0
    cuts = ReferenceProfile.fit(_claims(0.92)).features[0].cuts
    assert cuts[:2] == (0.0, sys.float_info.min)


@pytest.mark.parametrize("dtype", ["int64", "float32", "Int64", "Float64"])
def test_whole_numbers_that_are_mostly_zero_drift(dtype):
    def table(scale, seed):
        amounts = np.rint(_claims(0.92, scale, seed)["claim"])
        return pd.DataFrame({"claim": amounts.astype(dtype)})

    own = ReferenceProfile.fit(table(1, 0))
    assert own.features[0].method == "numeric"
    assert _status(own.drift(table(1, 1))) == {"claim": "stable"}
    assert _status(own.drift(table(20, 2))) == {"claim": "drift"}


def test_a_reference_from_before_is_read_and_compared_as_before():
    old = ReferenceProfile.fit(_claims(0.92)).to_dict()
    old["features"][0].update(cuts=[0.0], proportions=[0.0, 1.0, 0.0])
    report = ReferenceProfile.from_dict(old).drift(_claims(0.92, 20))
    assert report.loc[0, ["psi", "status"]].tolist() == [0.0, "stable"]


@pytest.mark.parametrize("fmt", ["json", "yaml", "toml"])
def test_a_frequent_value_survives_storage(fmt):
    pytest.importorskip("yaml") if fmt == "yaml" else None
    pytest.importorskip("tomli_w") if fmt == "toml" else None
    own = ReferenceProfile.fit(_claims(0.92))
    assert ReferenceProfile.loads(own.dumps(fmt), fmt) == own


@pytest.mark.parametrize("fmt", ["json", "yaml", "toml"])
def test_reference_round_trips(reference, fmt, tmp_path):
    pytest.importorskip("yaml") if fmt == "yaml" else None
    pytest.importorskip("tomli_w") if fmt == "toml" else None
    assert ReferenceProfile.loads(reference.dumps(fmt), fmt) == reference
    path = reference.save(tmp_path / f"ref.{fmt}")
    later = _train(seed=8)
    pd.testing.assert_frame_equal(
        ReferenceProfile.load(path).drift(later), reference.drift(later)
    )


def test_reference_documents_are_checked(reference):
    data = reference.to_dict()
    with pytest.raises(IncompatibleSchemaError):
        ReferenceProfile.from_dict({**data, "schema_version": 2})
    with pytest.raises(ValueError):
        ReferenceProfile.from_dict({**data, "colour": 1})
    broken = dict(data, features=[dict(data["features"][0], method="magic")])
    with pytest.raises(ValueError, match="method"):
        ReferenceProfile.from_dict(broken)


def test_explicit_columns_and_missing_names():
    train = _train()
    ref = ReferenceProfile.fit(train, columns=["k"])
    assert ref.names == ["k"]
    with pytest.raises(KeyError):
        ReferenceProfile.fit(train, columns=["nope"])


def test_identifiers_are_not_compared():
    train = _train().assign(code=[f"id{i}" for i in range(1000)])
    report = ReferenceProfile.fit(train).drift(train.assign(code="x"))
    assert _status(report)["code"] == "not_applicable"


# --------------------------------------------------------------------------- #
# drift_over_time
# --------------------------------------------------------------------------- #


def _dated(days, seed=9):
    """``len(days)`` rows with a date each, in a shuffled order and with odd labels."""
    X = _train(len(days), seed=seed).assign(day=pd.DatetimeIndex(days))
    order = np.random.default_rng(seed).permutation(len(X))
    X = X.iloc[order]
    X.index = np.arange(len(X)) * 7 + 3
    return X


def test_each_window_is_the_drift_of_its_rows(reference):
    X = _dated(pd.date_range("2026-01-05", periods=21 * 24, freq="h"))
    kept = X.copy()
    report = reference.drift_over_time(X, "day", freq="W")
    weeks = pd.period_range("2026-01-05", periods=3, freq="W")
    assert list(report.columns)[0] == "window"
    assert list(dict.fromkeys(report["window"])) == list(weeks)
    for week in weeks:
        rows = X[(X["day"] >= week.start_time) & (X["day"] <= week.end_time)]
        assert len(rows) == 7 * 24
        part = report[report["window"] == week].drop(columns="window")
        pd.testing.assert_frame_equal(
            part.reset_index(drop=True), reference.drift(rows), check_dtype=False
        )
    pd.testing.assert_frame_equal(X, kept)


def test_a_window_without_rows_is_in_the_report(reference):
    days = np.repeat(pd.to_datetime(["2026-01-31", "2026-04-01"]), 40)
    report = reference.drift_over_time(_dated(days), "day", freq="M")
    x = report[report["feature"] == "x"]
    assert x["window"].astype(str).tolist() == [
        "2026-01",
        "2026-02",
        "2026-03",
        "2026-04",
    ]
    assert x["n_current"].tolist() == [40, 0, 0, 40]
    assert x["status"].tolist()[1:3] == ["insufficient"] * 2
    assert x["psi"].isna().tolist() == [False, True, True, False]


def test_a_time_zone_cuts_the_days_of_its_own_calendar(reference):
    late = pd.DatetimeIndex(["2026-01-01 22:30"] * 40, tz="UTC")  # 01:30 in Istanbul
    X = _train(40)
    for zone, day in (("UTC", "2026-01-01"), ("Europe/Istanbul", "2026-01-02")):
        report = reference.drift_over_time(X, late.tz_convert(zone), freq="D")
        assert set(report["window"].astype(str)) == {day}


@pytest.mark.parametrize(
    ("windows", "expected"),
    [
        ([10, 9, 2] * 30, [2, 9, 10]),
        (
            pd.Categorical(["new", "old", "mid"] * 30, categories=["old", "mid", "new"]),
            ["old", "mid", "new"],
        ),
        (
            pd.PeriodIndex(["2026Q3", "2026Q1", "2026Q3"] * 30, freq="Q"),
            list(pd.period_range("2026Q1", "2026Q3", freq="Q")),
        ),
    ],
)
def test_ready_windows_are_used_in_their_order(reference, windows, expected):
    report = reference.drift_over_time(_train(90), windows)
    assert list(dict.fromkeys(report["window"])) == expected
    n = report[report["feature"] == "x"].set_index("window")["n_current"]
    assert n.sum() == 90 and n[expected[-1]] >= 30


def test_a_series_is_matched_by_its_index(reference):
    X = _dated(pd.date_range("2026-01-05", periods=90, freq="D"))
    day = X["day"]
    assert len(reference.drift_over_time(X, day, freq="M")) == 4 * 4
    with pytest.raises(ValueError, match="different indexes"):
        reference.drift_over_time(X, day.reset_index(drop=True), freq="M")


@pytest.mark.parametrize(
    ("time", "freq", "error", "message"),
    [
        ("nope", "D", KeyError, "is not in X"),
        ("day", None, ValueError, "name the length of a window with freq"),
        ("k", "D", ValueError, "freq needs dates"),
        ("c", "D", ValueError, "pd.to_datetime"),
        ("day", "2D", ValueError, "overlap"),
        ("day", "banana", ValueError, "banana"),
        ("day", "min", ValueError, "makes 125224 windows, more than 1000"),
        (range(90), None, ValueError, None),
        (range(89), None, ValueError, "89 values for 90 rows"),
        ([None, *range(89)], None, ValueError, "1 of 90 rows have no time"),
    ],
)
def test_a_time_that_makes_no_windows_is_refused(
    reference, time, freq, error, message
):
    X = _dated(pd.date_range("2026-01-05 01:00", periods=90, freq="1407min"))
    if message is None:  # one window per row is allowed, only up to a limit
        assert len(reference.drift_over_time(X, time)) == 90 * 4
        X, time = pd.concat([X] * 12), range(1080)
        message = "makes 1080 windows"
    with pytest.raises(error, match=message):
        reference.drift_over_time(X, time, freq=freq)


def test_no_rows_make_no_window(reference):
    with pytest.raises(ValueError, match="no rows"):
        reference.drift_over_time(_train().head(0), "k")
