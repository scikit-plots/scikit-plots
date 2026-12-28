# scikitplot/feature_selection/tests/test__drift_plots.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The drift charts: every value is read back from the picture."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from scikitplot.feature_selection import (
    ReferenceProfile,
    plot_drift,
    plot_drift_over_time,
    plot_feature_drift,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")


def _table(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "calm": rng.normal(size=n),
            "pay": rng.gamma(2.0, 9.0, n),
            "city": rng.choice(["ankara", "izmir", "van"], n, p=[0.5, 0.3, 0.2]),
            "code": [f"id{seed}-{i}" for i in range(n)],
        }
    )


def _moved(seed=1):
    """``pay`` moves a lot, ``city`` a little."""
    later = _table(seed=seed)
    later["pay"] *= 3
    later.loc[later.index[:120], "city"] = "bursa"
    return later


@pytest.fixture(scope="module")
def reference():
    return ReferenceProfile.fit(_table())


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _names(axis):
    return [label.get_text() for label in axis.get_ticklabels()]


def _written(ax):
    return [text.get_text() for text in ax.texts]


def _dashed(ax, coordinate):
    """Places of the threshold lines (every other line of these charts is solid)."""
    lines = [line for line in ax.lines if line.get_linestyle() == "--"]
    return [float(getattr(line, f"get_{coordinate}data")()[0]) for line in lines]


def _legend(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


# --------------------------------------------------------------------------- #
# plot_drift
# --------------------------------------------------------------------------- #


def test_the_drifted_feature_is_first_and_the_thresholds_are_there(reference):
    report = reference.drift(_moved())
    psi = report.set_index("feature")["psi"].astype(float)
    ax = plot_drift(reference, report)
    assert _names(ax.yaxis) == ["pay", "city", "calm"]
    assert ax.yaxis_inverted()  # the first name is on top
    assert [bar.get_width() for bar in ax.patches] == pytest.approx(
        list(psi[["pay", "city", "calm"]])
    )
    assert _dashed(ax, "x") == [0.1, 0.25]
    assert _written(ax)[:2] == ["warn", "alert"]
    assert {0.0, 0.1, 0.25} <= set(ax.get_xticks())


def test_a_bar_has_the_color_of_its_status(reference):
    report = reference.drift(_moved())
    ax = plot_drift(reference, report)
    colors = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in ax.patches]
    status = report.set_index("feature")["status"]
    assert list(status[["pay", "calm"]]) == ["drift", "stable"]
    assert colors[0] == "#dc3c3d" and colors[2] == "#8a94a0"


def test_the_thresholds_are_those_of_the_reference():
    policy = {"drift": {"psi_warn": 0.03, "psi_alert": 0.5}}
    own = ReferenceProfile.fit(_table(), policy=policy)
    ax = plot_drift(own, own.drift(_moved()))
    assert _dashed(ax, "x") == [0.03, 0.5]
    ax.figure.canvas.draw()  # old Matplotlib writes the texts only now
    assert {"0.03", "0.5"} <= set(_names(ax.xaxis))


@pytest.mark.parametrize("alert", [0.0, 0.25, 5.0])
def test_a_huge_psi_does_not_hide_the_thresholds(alert):
    policy = {"drift": {"psi_warn": 0.0, "psi_alert": alert}}
    own = ReferenceProfile.fit(_table(), policy=policy)
    report = own.drift(_table().assign(calm=1e6))
    ax = plot_drift(own, report)
    assert report["psi"].astype(float).max() > 8
    left, right = ax.get_xlim()
    assert left == 0 and right > report["psi"].astype(float).max()
    ax.figure.canvas.draw()
    place = ax.transAxes.inverted().transform(ax.transData.transform((alert, 0)))[0]
    assert place == 0 if alert == 0 else 0.3 < place < 0.9


def test_a_broken_column_stands_on_top_and_says_why(reference):
    later = _moved().drop(columns="calm")
    later["city"] = np.arange(len(later))
    ax = plot_drift(reference, reference.drift(later))
    assert _names(ax.yaxis) == ["calm", "city", "pay"]
    assert _written(ax)[2:4] == ["column is missing", "type has changed"]
    assert [bar.get_width() for bar in ax.patches][:2] == [0.0, 0.0]


def test_too_few_values_stand_below_and_draw_no_bar():
    """``rare`` has 20 values in the training and 20 later: a small sample."""
    later = _moved().assign(rare=np.arange(1200.0))
    later["rare"] = later["rare"].where(later["rare"] < 20)
    own = ReferenceProfile.fit(_table().assign(rare=later["rare"]))
    ax = plot_drift(own, own.drift(later))
    assert _names(ax.yaxis) == ["pay", "city", "calm", "rare"]
    assert _written(ax)[-1] == "too few values"
    assert ax.patches[-1].get_width() == 0


def test_too_few_values_stand_below_a_feature_without_any_drift():
    train = pd.DataFrame({name: np.arange(300.0) for name in ("few", "same")})
    train["few"] = train["few"].where(train["few"] < 5)
    own = ReferenceProfile.fit(train)
    report = own.drift(train)
    assert report["psi"].tolist()[1] == 0
    assert _names(plot_drift(own, report).yaxis) == ["same", "few"]


@pytest.mark.parametrize("left", [0, 1, 29])
@pytest.mark.parametrize("feature", ["calm", "city"])
def test_a_column_that_lost_its_values_stands_on_top(reference, feature, left):
    later = _moved()
    later[feature] = later[feature].astype(object).where(later.index < left, None)
    if feature == "calm":
        later[feature] = later[feature].astype(float)
    report = reference.drift(later)
    assert report.set_index("feature")["status"][feature] == "drift"
    ax = plot_drift(reference, report, max_features=1)
    assert _names(ax.yaxis) == [feature]
    assert _written(ax)[-1] == "values are missing"
    ax = plot_feature_drift(reference, later, feature)
    assert ax.get_title(loc="left") == f"{feature}: values are missing"


@pytest.mark.parametrize("rows", [1200, 37])  # 37 * (1 - 7 / 37) is below 30
def test_a_column_with_enough_values_left_keeps_its_bar(reference, rows):
    later = _table(rows, seed=1)
    later["calm"] = later["calm"].where(later.index < 30)
    report = reference.drift(later)
    psi = report.set_index("feature")["psi"]["calm"]
    ax = plot_drift(reference, report, max_features=1)
    assert _names(ax.yaxis) == ["calm"]
    assert ax.patches[0].get_width() == psi > 1
    assert _written(ax)[-1] == f"{psi:.2f}"
    ax = plot_feature_drift(reference, later, "calm")
    assert ax.get_title(loc="left") == f"calm: PSI {psi:.2f}, drift"


@pytest.mark.parametrize("rows", [40, 25])
def test_few_values_as_in_the_training_are_no_loss(rows):
    """A column that is 99% empty in the training is empty in most small tables."""
    train = pd.DataFrame({"calm": np.arange(5000.0), "rare": np.arange(5000.0)})
    train.loc[50:, "rare"] = np.nan
    own = ReferenceProfile.fit(train)
    later = train.tail(rows).assign(calm=0.0)
    ax = plot_drift(own, own.drift(later))
    assert _names(ax.yaxis)[-1] == "rare"
    assert _written(ax)[-1] == "too few values"


def test_values_that_came_are_not_called_missing():
    """``rare`` was 99% empty in the training, and has 29 values in 45 rows now."""
    train = pd.DataFrame({"calm": np.arange(5000.0), "rare": np.arange(5000.0)})
    train.loc[50:, "rare"] = np.nan
    own = ReferenceProfile.fit(train)
    later = train.head(45)
    later = later.assign(rare=later["rare"].where(later.index < 29))
    ax = plot_drift(own, own.drift(later))
    assert _written(ax)[-1] == "too few values"
    ax = plot_feature_drift(own, later, "rare")
    assert ax.get_title(loc="left") == "rare: too few values"


def test_a_missing_value_in_a_few_rows_is_no_loss(reference):
    later = _table(25)
    later["calm"] = later["calm"].where(later.index >= 5)  # 5 of 25 are missing
    ax = plot_drift(reference, reference.drift(later))
    assert _written(ax)[2:] == ["too few values"] * 3


def test_a_stored_report_without_the_missing_shares_is_drawn(reference):
    report = reference.drift(_moved().assign(calm=np.nan))
    ax = plot_drift(reference, report[["feature", "psi", "status"]])
    psi = report["psi"].astype(float).max()
    assert _names(ax.yaxis)[0] == "calm" and _written(ax)[2] == f"{psi:.2f}"
    ax = plot_drift(reference, pd.read_csv(io.StringIO(report.to_csv())))
    assert _written(ax)[2] == "values are missing"


def test_what_is_not_drawn_is_told(reference):
    report = reference.drift(_moved())
    rest = report["psi"].astype(float).nsmallest(2).max()
    ax = plot_drift(reference, report, max_features=1)
    assert _names(ax.yaxis) == ["pay"]
    assert ax.get_xlabel().split("\n")[1:] == [
        f"2 more, not shown: PSI up to {rest:.3f}",
        "1 never compared (identifiers, dates, text)",
    ]
    lost = reference.drift(_moved().drop(columns=["calm", "city"]))
    top = lost["psi"].astype(float).max()
    ax = plot_drift(reference, lost, max_features=1)
    text = f"2 more, not shown: PSI up to {top:.2f}, 1 without a PSI"
    assert text in ax.get_xlabel()
    few = reference.drift(_table(20))
    ax = plot_drift(reference, few, max_features=1)
    assert "2 more, not shown: without a PSI" in ax.get_xlabel()


def test_equal_values_keep_the_order_of_the_report():
    train = pd.DataFrame({name: np.arange(300.0) for name in "cab"})
    own = ReferenceProfile.fit(train)
    assert _names(plot_drift(own, own.drift(train)).yaxis) == ["c", "a", "b"]


def test_names_are_shown_as_they_are(reference):
    names = ["_hidden", "$a$ and $b$", "x" * 60, " two\nlines "]
    train = pd.DataFrame({name: np.arange(300.0) for name in names})
    own = ReferenceProfile.fit(train)
    report = own.drift(train)
    shown = ["_hidden", r"\$a\$ and \$b\$", "x" * 37 + "...", "two lines"]
    ax = plot_drift(own, report)
    ax.figure.canvas.draw()
    assert _names(ax.yaxis) == shown
    ax = plot_drift_over_time(own, report.assign(window=1))
    ax.figure.canvas.draw()
    assert _legend(ax) == shown


# --------------------------------------------------------------------------- #
# plot_drift_over_time
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def weekly(reference):
    """Five weeks: ``pay`` moves from the third on, the fourth has 9 rows."""
    weeks = []
    for week, size in enumerate([400, 400, 400, 9, 400]):
        rows = _table(size, seed=10 + week)
        rows["pay"] *= 1 if week < 2 else week
        rows["day"] = pd.Timestamp("2026-01-05") + pd.Timedelta(days=7 * week)
        weeks.append(rows)
    later = pd.concat(weeks, ignore_index=True)
    return reference.drift_over_time(later, "day", freq="W")


def test_the_lines_are_the_values_of_the_table(reference, weekly):
    ax = plot_drift_over_time(reference, weekly)
    table = weekly.pivot(index="window", columns="feature", values="psi").astype(float)
    assert _legend(ax)[0] == "pay" and set(_legend(ax)[:3]) == {"pay", "city", "calm"}
    for line, name in zip(ax.lines, _legend(ax)[:3]):
        np.testing.assert_array_equal(line.get_ydata(), table[name].to_numpy())
    assert _dashed(ax, "y") == [0.1, 0.25]
    assert _names(ax.xaxis) == [
        "2026-01-05",
        "2026-01-12",
        "2026-01-19",
        "2026-01-26",
        "2026-02-02",
    ]


def test_a_window_with_few_samples_is_a_marked_gap(reference, weekly):
    ax = plot_drift_over_time(reference, weekly)
    assert all(np.isnan(line.get_ydata()[3]) for line in ax.lines[:3])
    mark = ax.lines[3]
    assert mark.get_marker() == "x"
    assert list(mark.get_xdata()) == [3] and list(mark.get_ydata()) == [0]
    assert _legend(ax)[3] == "no PSI:\ntoo few values"


def test_without_a_gap_there_is_no_mark(reference, weekly):
    full = weekly[weekly["n_current"] > 9]
    assert len(_legend(plot_drift_over_time(reference, full))) == 3


def test_every_reason_of_a_gap_is_told(reference):
    first = reference.drift(_table(seed=1)).assign(window=1)
    second = reference.drift(_table(seed=2).drop(columns="calm")).assign(window=2)
    report = pd.concat([first, second[second["feature"] != "city"]])
    ax = plot_drift_over_time(reference, report)
    assert _legend(ax)[0] == "calm"  # its column is missing in one window
    assert _legend(ax)[-2:] == [
        "no PSI:\ncolumn is missing",
        "no PSI:\nnot in the report",
    ]
    third = reference.drift(_table(seed=3).assign(calm=np.nan)).assign(window=3)
    ax = plot_drift_over_time(reference, pd.concat([report, third]))
    assert _legend(ax)[-2] == "no PSI:\ncolumn is missing,\nvalues are missing"


def test_a_week_that_lost_its_values_is_not_a_week_without_rows(reference):
    lost = reference.drift(_moved().assign(calm=np.nan)).assign(window=2)
    full = reference.drift(_moved()).assign(window=1)
    none = reference.drift(_moved().head(0)).assign(window=3)
    ax = plot_drift_over_time(reference, pd.concat([full, lost]), max_features=1)
    assert _legend(ax) == ["calm", "no PSI:\nvalues are missing"]
    ax = plot_drift_over_time(reference, pd.concat([full, none]), max_features=1)
    assert _legend(ax) == ["pay", "no PSI:\ntoo few values"]
    ax = plot_drift_over_time(reference, pd.concat([full, lost, none]), max_features=1)
    assert _legend(ax)[1:] == ["no PSI:\nvalues are missing", "no PSI:\ntoo few values"]
    red, gray = ax.lines[1:3]
    assert list(red.get_xdata()) == [1] and list(gray.get_xdata()) == [2]
    assert (red.get_marker(), gray.get_marker()) == ("X", "x")
    assert red.get_color() == "#dc3c3d" != gray.get_color()


def test_a_broken_column_is_chosen_before_the_largest_psi(reference):
    first = reference.drift(_moved()).assign(window=1)
    second = reference.drift(_moved().drop(columns="calm")).assign(window=2)
    report = pd.concat([first, second])
    ax = plot_drift_over_time(reference, report, max_features=1)
    assert _legend(ax) == ["calm", "no PSI:\ncolumn is missing"]


def test_features_can_be_chosen(reference, weekly):
    ax = plot_drift_over_time(reference, weekly, features=["calm", "city", "calm"])
    assert _legend(ax)[:2] == ["calm", "city"] and len(_legend(ax)) == 3
    top = weekly.loc[weekly["feature"] == "pay", "psi"].astype(float).max()
    assert ax.get_xlabel() == f"1 more, not shown: PSI up to {top:.2f}"
    ax = plot_drift_over_time(reference, weekly, features="city", max_features=1)
    assert _legend(ax)[0] == "city"
    ax = plot_drift_over_time(reference, weekly, max_features=1)
    assert _legend(ax)[0] == "pay"


@pytest.mark.parametrize("features", [["nope"], ["code"], []])
def test_a_feature_that_is_not_compared_cannot_be_chosen(reference, weekly, features):
    with pytest.raises(ValueError, match="not compared in this report"):
        plot_drift_over_time(reference, weekly, features=features)


def test_stored_reports_can_be_drawn_without_data(reference):
    days = ["2026-01-02", "2026-01-01", "2026/01/03"]
    stored = pd.concat(
        [reference.drift(_table(seed=i)).assign(window=d) for i, d in enumerate(days)]
    )
    text = stored.round(2).to_csv(index=False)
    ax = plot_drift_over_time(reference, pd.read_csv(io.StringIO(text)))
    assert _names(ax.xaxis) == days
    stamps = stored.assign(
        window=pd.to_datetime(stored["window"].str.replace("/", "-"))
    )
    ax = plot_drift_over_time(reference, stamps)
    assert _names(ax.xaxis) == ["2026-01-02", "2026-01-01", "2026-01-03"]


def test_many_windows_and_many_features_stay_readable():
    names = [f"f{i}" for i in range(9)]
    train = pd.DataFrame({name: np.arange(300.0) for name in names})
    own = ReferenceProfile.fit(train)
    report = own.drift(train)
    report = pd.concat([report.assign(window=i) for i in range(100)])
    ax = plot_drift_over_time(own, report, max_features=9)
    assert len(ax.get_xticks()) <= 12
    looks = {(line.get_color(), line.get_marker()) for line in ax.lines[:9]}
    assert len(looks) == 9


# --------------------------------------------------------------------------- #
# plot_feature_drift
# --------------------------------------------------------------------------- #


def _pairs(ax):
    """Bars of the chart: name -> (training, current)."""
    before, now = ([bar.get_width() for bar in side] for side in ax.containers)
    return dict(zip(_names(ax.yaxis), zip(before, now)))


def test_categories_are_shares_of_the_rows(reference):
    train, later = _table(), _moved()
    later.loc[later.index[-60:], "city"] = None
    ax = plot_feature_drift(reference, later, "city")
    pairs = _pairs(ax)
    assert list(pairs) == ["ankara", "izmir", "van", "(any other value)", "(missing)"]
    for city in ("ankara", "izmir", "van"):
        expected = [(frame["city"] == city).mean() for frame in (train, later)]
        assert pairs[city] == pytest.approx(expected)
    assert pairs["(any other value)"] == pytest.approx([0, 120 / 1200])
    assert pairs["(missing)"] == pytest.approx([0, 60 / 1200])
    assert _legend(ax) == ["training (1,200 rows)", "current (1,200 rows)"]
    row = reference.drift(later).set_index("feature").loc["city"]
    assert row["psi"] > 1 and row["status"] == "drift"
    assert ax.get_title(loc="left") == f"city: PSI {row['psi']:.2f}, drift"
    calm = plot_feature_drift(reference, train, "city")
    assert calm.get_title(loc="left") == "city: PSI 0.000, stable"


def test_number_buckets_are_named_by_their_borders():
    own = ReferenceProfile.fit(
        pd.DataFrame({"x": np.arange(1000.0)}), policy={"drift": {"n_bins": 4}}
    )
    later = pd.DataFrame({"x": np.append(np.full(50, -5.0), np.full(50, 600.0))})
    pairs = _pairs(plot_feature_drift(own, later, "x"))
    names = ["below 249.8", "249.8 to 499.5", "499.5 to 749.2", "749.2 and more"]
    assert list(pairs) == names
    assert [pair[0] for pair in pairs.values()] == pytest.approx([0.25] * 4)
    assert [pair[1] for pair in pairs.values()] == pytest.approx([0.5, 0, 0.5, 0])


@pytest.mark.parametrize(
    ("low", "step", "first"),
    [
        (1e6, 1e-3, "below 1000000.2"),
        (1e20, 1e18, "below 3."),
        (-3.0, 0.01, "below -0.5"),
    ],
)
def test_borders_that_are_near_or_huge_stay_apart(low, step, first):
    train = pd.DataFrame({"x": low + step * np.arange(1000.0)})
    own = ReferenceProfile.fit(train, policy={"drift": {"n_bins": 4}})
    names = list(_pairs(plot_feature_drift(own, train, "x")))
    assert len(set(names)) == 4 and names[0].startswith(first)
    assert max(map(len, names)) < 40


def test_empty_buckets_are_left_out():
    train = pd.DataFrame({"x": np.append(np.zeros(950), np.linspace(1, 2, 50))})
    own = ReferenceProfile.fit(train)
    assert list(_pairs(plot_feature_drift(own, train, "x"))) == ["0", "above 0"]


@pytest.mark.parametrize(
    ("often", "low", "high", "names"),
    [
        (0, 1, 4, ["0", "above 0 to 2", "2 to 3", "3 and more"]),
        (5, 1, 4, ["below 2", "2 to 3", "3 to 5", "5"]),
        (0, -3, 3, ["below -1.505", "-1.505 to 0", "0", "above 0 to 1.505"]),
        (0.1, 1, 4, ["0.1", "above 0.1 to 2", "2 to 3", "3 and more"]),
        (-1e-9, 1, 4, ["-1e-09", "above -1e-09 to 2", "2 to 3", "3 and more"]),
    ],
)
def test_a_frequent_value_is_named_alone(often, low, high, names):
    others = np.linspace(low, high, 601)
    train = pd.DataFrame({"x": np.append(np.full(5400, float(often)), others)})
    own = ReferenceProfile.fit(train)
    pairs = _pairs(plot_feature_drift(own, train, "x"))
    assert list(pairs)[: len(names)] == names
    assert pairs[f"{often:g}"][0] == pytest.approx(0.9, abs=0.001)


def test_two_frequent_values_side_by_side_are_named():
    train = pd.DataFrame({"x": np.repeat([0.0, 5.0, 7.5], [2000, 2000, 1])})
    own = ReferenceProfile.fit(train, policy={"kinds": {"x": "numeric_continuous"}})
    pairs = _pairs(plot_feature_drift(own, train, "x"))
    assert list(pairs) == ["0", "5", "above 5"]


def test_many_levels_show_what_changed_and_sum_the_rest():
    train = pd.DataFrame({"c": [f"v{i % 40:02d}" for i in range(4000)]})
    later = train.copy()
    later.loc[later["c"] == "v33", "c"] = "v07"
    own = ReferenceProfile.fit(train)
    pairs = _pairs(plot_feature_drift(own, later, "c", max_buckets=3))
    assert list(pairs) == ["v07", "v33", "(38 more, changed less)"]
    assert pairs["v07"] == pytest.approx([0.025, 0.05])
    assert pairs["v33"] == pytest.approx([0.025, 0.0])
    for side in (0, 1):
        assert sum(pair[side] for pair in pairs.values()) == pytest.approx(1.0)
    assert len(_pairs(plot_feature_drift(own, later, "c", max_buckets=40))) == 40
    assert len(_pairs(plot_feature_drift(own, later, "c", max_buckets=39))) == 39


def test_an_empty_text_has_a_name():
    train = pd.DataFrame({"c": ["", "a", " "] * 100})
    ax = plot_feature_drift(ReferenceProfile.fit(train), train, "c")
    assert sorted(_names(ax.yaxis)) == ["' '", "''", "a"]


def test_few_rows_are_drawn_and_not_judged(reference):
    ax = plot_feature_drift(reference, _table(9), "pay")
    assert ax.get_title(loc="left") == "pay: too few values"


@pytest.mark.parametrize(
    ("feature", "change", "error", "message"),
    [
        ("nope", lambda d: d, KeyError, "reference does not know"),
        ("pay", lambda d: d.drop(columns="pay"), KeyError, "is not in X"),
        ("code", lambda d: d, ValueError, r"kind is not compared \(identifier_like\)"),
        ("pay", lambda d: d.assign(pay="a"), ValueError, "type has changed"),
        ("pay", lambda d: d.head(0), ValueError, "no rows"),
        ("pay", lambda d: d.to_numpy(), TypeError, "DataFrame"),
    ],
)
def test_what_cannot_be_drawn_is_refused(reference, feature, change, error, message):
    with pytest.raises(error, match=message):
        plot_feature_drift(reference, change(_table()), feature)


# --------------------------------------------------------------------------- #
# All three
# --------------------------------------------------------------------------- #


def _draw_all(reference, weekly, **options):
    yield plot_drift(reference, reference.drift(_moved()), **options)
    yield plot_drift_over_time(reference, weekly, **options)
    yield plot_feature_drift(reference, _moved(), "city", **options)


def test_the_given_axes_are_used_and_nothing_else_is_touched(reference, weekly):
    _, ax = plt.subplots()
    current = plt.figure()
    before = dict(matplotlib.rcParams)
    for drawn in _draw_all(reference, weekly, ax=ax):
        assert drawn is ax
    assert plt.gcf() is current and len(plt.get_fignums()) == 2
    assert dict(matplotlib.rcParams) == before


def test_nothing_is_changed_in_the_data(reference, weekly):
    report, later = reference.drift(_moved()), _moved()
    copies = report.copy(), weekly.copy(), later.copy()
    plot_drift(reference, report)
    plot_drift_over_time(reference, weekly)
    plot_feature_drift(reference, later, "city")
    for now, then in zip((report, weekly, later), copies):
        pd.testing.assert_frame_equal(now, then)


def test_the_same_input_gives_the_same_picture(reference, weekly):
    def pictures():
        for ax in _draw_all(reference, weekly):
            with io.BytesIO() as file:
                ax.figure.savefig(file, format="png", metadata={"Software": None})
                yield file.getvalue()

    assert list(pictures()) == list(pictures())


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (lambda r: r.to_dict(), TypeError, "table of ReferenceProfile"),
        (lambda r: r.drop(columns="psi"), ValueError, r"no column \['psi'\]"),
        (
            lambda r: r.assign(feature="zz"),
            ValueError,
            r"not know the features \['zz'\]",
        ),
        (lambda r: r.assign(feature=None), ValueError, "not know the features"),
        (lambda r: pd.concat([r, r]), ValueError, "two rows for one"),
        (lambda r: r.assign(status="odd"), ValueError, "unknown status 'odd'"),
        (lambda r: r.assign(status="drift"), ValueError, "pass the reference"),
        (lambda r: r.assign(psi=np.nan), ValueError, "without a PSI"),
        (lambda r: r.iloc[:0], ValueError, "no feature that can be compared"),
        (lambda r: r[r["feature"] == "code"], ValueError, "no feature that can be"),
    ],
)
@pytest.mark.parametrize("draw", [plot_drift, plot_drift_over_time])
def test_a_report_that_does_not_fit_is_refused(reference, draw, change, error, message):
    report = reference.drift(_table(seed=1)).assign(window=1)
    with pytest.raises(error, match=message):
        draw(reference, change(report))


def test_a_report_without_windows_is_refused(reference):
    report = reference.drift(_table(seed=1))
    with pytest.raises(
        ValueError, match="make it with ReferenceProfile.drift_over_time"
    ):
        plot_drift_over_time(reference, report)
    with pytest.raises(ValueError, match="a row without window"):
        plot_drift_over_time(reference, report.assign(window=None))


def test_a_report_of_other_thresholds_is_refused(reference):
    strict = ReferenceProfile.fit(
        _table(), policy={"drift": {"psi_warn": 0.001, "psi_alert": 0.002}}
    )
    report = strict.drift(_moved())
    plot_drift(strict, report)
    with pytest.raises(ValueError, match="pass the reference that made the report"):
        plot_drift(reference, report)


@pytest.mark.parametrize(
    ("psi", "status", "fits"),
    [
        (0.25, "warn", True),  # was 0.2487 before it was rounded to two decimals
        (0.1, "stable", True),
        (0.1, "warn", True),
        (0.26, "warn", False),
        (0.09, "warn", False),
        (0.24, "drift", False),
    ],
)
def test_a_rounded_report_fits(reference, psi, status, fits):
    report = reference.drift(_table(seed=1)).assign(psi=psi, status=status)
    if fits:
        assert plot_drift(reference, report).patches[0].get_width() == psi
    else:
        with pytest.raises(ValueError, match="pass the reference"):
            plot_drift(reference, report)


@pytest.mark.parametrize(
    ("value", "error"), [(0, ValueError), (True, TypeError), (2.0, TypeError)]
)
def test_limits_are_checked(reference, weekly, value, error):
    with pytest.raises(error, match="max_features"):
        plot_drift(reference, reference.drift(_table()), max_features=value)
    with pytest.raises(error, match="max_features"):
        plot_drift_over_time(reference, weekly, max_features=value)
    with pytest.raises(error, match="max_buckets"):
        plot_feature_drift(reference, _table(), "city", max_buckets=value)


def test_a_wrong_reference_is_refused(reference, weekly):
    with pytest.raises(TypeError, match="must be a ReferenceProfile"):
        plot_drift(reference.policy, weekly)
    with pytest.raises(TypeError, match="must be a ReferenceProfile"):
        plot_feature_drift(None, _table(), "city")
