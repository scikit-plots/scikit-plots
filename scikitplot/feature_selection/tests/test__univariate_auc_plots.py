# scikitplot/feature_selection/tests/test__univariate_auc_plots.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The chart of ``univariate_auc``: every value is read back from the picture."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scikitplot.feature_selection import (
    plot_univariate_auc,
    profile_features,
    univariate_auc,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")

GRAY, BLUE, ORANGE = "#8a94a0", "#257de0", "#f47230"


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.random(n) < 0.2
    X = pd.DataFrame(
        {
            "debt": rng.normal(size=n) + 1.5 * y,
            "both_ends": rng.normal(size=n) * (1 + 1.6 * y),
            "empty_tells": np.where(
                rng.random(n) < 0.1 + 0.4 * y, np.nan, rng.normal(size=n)
            ),
            "town": np.where(
                rng.random(n) < 0.05 + 0.2 * y, "ankara", rng.choice(list("bcd"), n)
            ),
            "flag": rng.random(n) < 0.3 + 0.2 * y,
            "size": pd.Categorical(
                np.where(y, rng.integers(1, 3, n), rng.integers(0, 3, n)).astype(str),
                ["0", "1", "2"],
                ordered=True,
            ),
            "noise": rng.normal(size=n),
            "same": 1,
        }
    )
    X.loc[:4, "noise"] = np.nan
    return univariate_auc(X, y)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _part(result, name):
    frame = result.buckets
    return frame[frame["feature"] == name]


def _points(ax):
    """Places and rates of the filled points, and of the hollow one."""
    filled, hollow = ax.collections[1], ax.collections[3:4]
    return (
        np.asarray(filled.get_offsets()),
        np.asarray(hollow[0].get_offsets()) if hollow else None,
    )


def _color(ax):
    return matplotlib.colors.to_hex(ax.collections[1].get_facecolor()[0])


def _curves(ax):
    """Lines that join points; the dashed line of all rows is not one of them."""
    return [line for line in ax.lines if line.get_linestyle() == "-"]


def _ticks(ax):
    return [label.get_text() for label in ax.get_xticklabels()]


def test_the_picture_shows_the_buckets(result):
    axes = plot_univariate_auc(result)
    names = result.table["feature"].tolist()
    assert len(axes) == len(names) == 7
    for ax, name in zip(axes, names):
        assert ax.get_title(loc="left").split("\n")[0] == name
        part = _part(result, name)
        values, empty = part[~part["missing"]], part[part["missing"]]
        filled, hollow = _points(ax)
        np.testing.assert_allclose(filled[:, 0], np.arange(len(values)))
        np.testing.assert_allclose(filled[:, 1], values["rate"])
        spans = [path.vertices[:, 1] for path in ax.collections[0].get_paths()]
        np.testing.assert_allclose(spans, values[["rate_low", "rate_high"]])
        if len(empty):
            np.testing.assert_allclose(
                hollow, [[len(values) + 0.5, empty["rate"].iloc[0]]]
            )
            assert _ticks(ax)[-1] == "(empty)"
        else:
            assert hollow is None


def test_one_scale_and_one_gray_line(result):
    axes = plot_univariate_auc(result)
    assert len({ax.get_ylim() for ax in axes}) == 1
    low, high = axes[0].get_ylim()
    large = result.buckets[result.buckets["n"] >= result.min_rows]
    assert low < 0 and large["rate_high"].max() < high
    for ax in axes:
        (base,) = [line for line in ax.lines if line.get_linestyle() == "--"]
        assert set(base.get_ydata()) == {result.base_rate}


def test_the_words_come_from_the_result(result):
    axes = plot_univariate_auc(result)
    titles = {}
    for ax in axes:
        name, *rest = ax.get_title(loc="left").split("\n")
        titles[name] = (rest, _color(ax))
    rows = result.table.set_index("feature")
    auc, by_buckets = rows["auc"], rows["auc_buckets"]
    assert titles["debt"] == ([f"AUC {auc['debt']:.2f}, rises"], BLUE)
    assert titles["both_ends"] == (
        [
            f"AUC {auc['both_ends']:.2f}, by buckets"
            f" {by_buckets['both_ends']:.2f}, turns"
        ],
        BLUE,
    )
    assert titles["town"] == ([f"by buckets {by_buckets['town']:.2f}, differs"], BLUE)
    assert titles["noise"] == ([f"AUC {auc['noise']:.2f}, nothing shown"], GRAY)
    assert titles["empty_tells"] == (
        [f"AUC {auc['empty_tells']:.2f}, nothing shown", "empty cells tell"],
        GRAY,
    )


def test_the_color_of_empty_cells_follows_their_word(result):
    tells, silent = plot_univariate_auc(result, features=["empty_tells", "noise"])
    for ax, color in ((tells, ORANGE), (silent, GRAY)):
        edge = ax.collections[3].get_edgecolor()[0]
        assert matplotlib.colors.to_hex(edge) == color


def test_only_values_with_an_order_are_joined(result):
    axes = plot_univariate_auc(result)
    lines = {
        ax.get_title(loc="left").split("\n")[0]: len(_curves(ax)) for ax in axes
    }
    assert lines == {
        "debt": 1,
        "both_ends": 1,
        "empty_tells": 1,
        "noise": 1,
        "size": 1,
        "town": 0,
        "flag": 0,
    }


def test_an_order_that_is_not_known_has_no_line():
    X = pd.DataFrame({"size": np.tile(["S", "M", "L"], 100)})
    schema = profile_features(X, {"kinds": {"size": "categorical_ordinal"}})
    (ax,) = plot_univariate_auc(univariate_auc(X, [0, 1] * 150, schema=schema))
    assert not _curves(ax)


def test_what_stands_below_the_points(result):
    debt, town, flag = plot_univariate_auc(result, features=["debt", "town", "flag"])
    typical = _part(result, "debt")["typical"]
    np.testing.assert_allclose([float(t) for t in _ticks(debt)], typical, rtol=1e-3)
    assert _ticks(town) == _part(result, "town")["label"].tolist()
    assert _ticks(flag) == ["False", "True"]


def test_joined_whole_numbers_say_so():
    x = np.repeat([0, 1, 2, 9], [300, 300, 290, 10])
    (ax,) = plot_univariate_auc(
        univariate_auc(pd.DataFrame({"x": x}), np.arange(900) % 3 == 0)
    )
    assert _ticks(ax) == ["0", "1", "2 and more"]


def test_many_words_keep_the_names_apart():
    x = np.repeat([f"word{i:02d}" for i in range(40)], 50)
    (ax,) = plot_univariate_auc(
        univariate_auc(pd.DataFrame({"x": x}), np.arange(2000) % 5 == 0)
    )
    assert len(_points(ax)[0]) == 40
    assert 5 <= len(_ticks(ax)) <= 12


def test_few_empty_cells_do_not_press_the_others_flat():
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    x[0] = np.nan
    y = rng.random(5000) < 0.02
    y[0] = False
    result = univariate_auc(pd.DataFrame({"x": x}), y)
    assert result.buckets["rate_high"].iloc[-1] > 0.7
    (ax,) = plot_univariate_auc(result)
    assert ax.get_ylim()[1] < 0.1


def test_which_columns_are_drawn(result):
    def names(**options):
        axes = plot_univariate_auc(result, **options)
        return [ax.get_title(loc="left").split("\n")[0] for ax in axes]

    ranked = result.table["feature"].tolist()
    assert names(max_features=2) == ranked[:2]
    assert names(features=["noise", "debt", "noise"], max_features=1) == [
        "noise",
        "debt",
    ]
    assert names(features="flag") == ["flag"]


def test_the_line_below_says_what_is_not_drawn(result):
    (ax,) = plot_univariate_auc(result, max_features=1)
    first, second = ax.get_xlabel().split("\n")
    assert first == "share of yes in each bucket, with its 95% interval"
    share = f"{100 * result.base_rate:.3g}%"
    assert second == f"dashed: all 4,000 rows ({share}); 6 more not drawn; 1 left out"


def test_the_line_below_names_the_groups():
    code = np.repeat(np.arange(200), 5)
    X = pd.DataFrame({"x": np.sin(code)})
    (ax,) = plot_univariate_auc(univariate_auc(X, code % 4 == 0, groups=code))
    assert ax.get_xlabel().endswith("dashed: all 1,000 rows of 200 groups (25%)")


@pytest.mark.parametrize(
    ("n", "ncols", "shape"),
    [
        (1, None, (1, 1)),
        (3, None, (1, 3)),
        (4, None, (2, 2)),
        (7, None, (3, 3)),
        (7, 2, (4, 2)),
        (2, 9, (1, 2)),
    ],
)
def test_the_grid(result, n, ncols, shape):
    axes = plot_univariate_auc(result, max_features=n, ncols=ncols)
    assert isinstance(axes, np.ndarray) and axes.shape == (n,)
    assert axes[0].get_subplotspec().get_gridspec().get_geometry() == shape
    assert len(axes[0].figure.axes) == n


def test_ax_is_used_and_nothing_else_is_touched(result):
    before = dict(matplotlib.rcParams)
    figure, (left, right) = plt.subplots(1, 2)
    other = plt.figure()
    axes = plot_univariate_auc(result, features="debt", ax=right)
    assert axes.shape == (1,) and axes[0] is right
    assert not left.collections and not other.axes
    assert plt.gcf() is other and len(plt.get_fignums()) == 2
    assert dict(matplotlib.rcParams) == before
    with pytest.raises(ValueError, match="ax is for one column, but 7"):
        plot_univariate_auc(result, ax=right)
    assert figure is right.figure


def test_names_are_shown_as_they_are():
    long = "a_$x$_" + "very_" * 30
    X = pd.DataFrame({long: np.tile(["$a$ b", "_c"], 200)})
    (ax,) = plot_univariate_auc(univariate_auc(X, np.arange(400) % 3 == 0))
    title = ax.get_title(loc="left").split("\n")[0]
    assert title.startswith(r"a_\$x\$_very") and title.endswith("...")
    assert set(_ticks(ax)) == {r"\$a\$ b", "_c"}
    ax.figure.canvas.draw()


def test_titles_do_not_run_into_each_other(result):
    axes = plot_univariate_auc(result, features=["both_ends", "empty_tells", "debt"])
    figure = axes[0].figure
    figure.canvas.draw()
    boxes = [ax._left_title.get_window_extent() for ax in axes]
    for a, b in zip(boxes, boxes[1:]):
        assert a.x1 < b.x0


def test_one_value_and_too_few():
    X = pd.DataFrame({"x": [1.0, np.nan] * 200, "z": np.arange(400) == 1})
    result = univariate_auc(X, np.arange(400) % 4 == 0)
    axes = plot_univariate_auc(result, features=["x", "z"])
    lines = [ax.get_title(loc="left").split("\n")[1:] for ax in axes]
    assert lines == [["one value only", "empty cells tell"], ["AUC 0.50, too few rows"]]


def test_wrong_input(result):
    with pytest.raises(TypeError, match="UnivariateAUCResult"):
        plot_univariate_auc(result.table)
    with pytest.raises(KeyError, match="nobody"):
        plot_univariate_auc(result, features=["nobody"])
    with pytest.raises(ValueError, match="left out .constant"):
        plot_univariate_auc(result, features="same")
    with pytest.raises(ValueError, match="features is empty"):
        plot_univariate_auc(result, features=[])
    for options in ({"max_features": 0}, {"ncols": 0}):
        with pytest.raises(ValueError, match="at least 1"):
            plot_univariate_auc(result, **options)
    nothing = univariate_auc(pd.DataFrame({"x": [1] * 10}), [0, 1] * 5)
    with pytest.raises(ValueError, match="no column to draw"):
        plot_univariate_auc(nothing)
