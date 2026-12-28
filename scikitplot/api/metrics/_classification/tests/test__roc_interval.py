"""Tests of the interval of a ROC AUC and of the band of its curve.

Expected values come from scikit-learn, from every draw that is possible, or from
a known world. None is a copy of what the functions returned.
"""

from __future__ import annotations

import itertools
import math
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from sklearn.metrics import roc_auc_score, roc_curve

from scikitplot.api.metrics import plot_roc
from scikitplot.stats import bootstrap_interval

from .. import _roc_interval as ri

SETTINGS = {"ci": 0.95, "n_boot": 200, "seed": 0, "groups": None}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def world(n_rows, distance=0.6, classes=2, seed=0):
    """Return labels and a column of scores for each class."""
    rng = np.random.default_rng(seed)
    label = rng.permutation(np.arange(n_rows) % classes)
    score = rng.normal(size=(n_rows, classes))
    score[np.arange(n_rows), label] += distance
    return label, 1 / (1 + np.exp(-score))


def picture(*args, **options):
    """Draw, and return the axes, the bands and the texts of the legend."""
    ax = plot_roc(*args, **options)
    ax.figure.canvas.draw()
    bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
    legend = ax.get_legend()
    return ax, bands, [text.get_text() for text in legend.get_texts()]


def ends(band):
    """Return the lower and the upper end of a band at each place on the x axis."""
    x, y = band.get_paths()[0].vertices.T
    places = np.unique(x)
    low = np.array([y[x == place].min() for place in places])
    high = np.array([y[x == place].max() for place in places])
    return places, low, high


# --- one draw -----------------------------------------------------------------


@pytest.mark.parametrize("scores", ["different", "with equal ones", "float32", "int"])
def test_a_draw_gives_the_curve_and_the_area_of_scikit_learn(scores):
    label, table = world(80)
    score = table[:, 1]
    if scores == "with equal ones":
        score = np.round(score, 1)
    elif scores == "float32":
        score = score.astype(np.float32)
    elif scores == "int":
        score = (score * 5).astype(np.uint8)
    rng = np.random.default_rng(1)
    curve = ri._curve_of_draw(label, score)
    for _ in range(20):
        times = rng.multinomial(80, np.full(80, 1 / 80))
        area, *heights = curve(times)
        assert area == pytest.approx(
            roc_auc_score(label, score, sample_weight=times), abs=1e-12
        )
        x, y, _ = roc_curve(label, score, sample_weight=times, drop_intermediate=False)
        np.testing.assert_allclose(heights, np.interp(ri.BAND_X, x, y), atol=1e-12)


def test_the_table_is_the_micro_average():
    label, table = world(60, classes=3)
    truth = np.eye(3, dtype=int)[label]
    times = np.random.default_rng(0).multinomial(60, np.full(60, 1 / 60))
    area = ri._curve_of_draw(truth, table)(times)[0]
    expected = roc_auc_score(
        truth.ravel(), table.ravel(), sample_weight=np.repeat(times, 3)
    )
    assert area == pytest.approx(expected, abs=1e-12)


def test_a_step_stays_a_step():
    # Two of each: the curve goes up to 0.5, right to 0.5, up to 1, right to 1.
    curve = ri._curve_of_draw(np.array([1, 0, 1, 0]), np.array([0.9, 0.7, 0.5, 0.3]))
    heights = curve(np.ones(4, int))[1:]
    assert set(heights[ri.BAND_X < 0.5]) == {0.5}
    assert set(heights[ri.BAND_X >= 0.5]) == {1.0}


def test_equal_scores_are_a_slanted_line():
    curve = ri._curve_of_draw(np.array([1, 0, 1, 0]), np.full(4, 0.5))
    area, *heights = curve(np.ones(4, int))
    assert area == 0.5
    np.testing.assert_allclose(heights, ri.BAND_X)


@pytest.mark.parametrize("missing", [0, 1])
def test_a_draw_without_a_class_has_no_value(missing):
    label = np.array([0, 0, 1, 1])
    times = np.where(label == missing, 0, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is divided by zero
        assert np.isnan(ri._curve_of_draw(label, np.arange(4.0))(times)).all()


def test_the_places_of_a_band_are_about_a_pixel_apart():
    assert (ri.BAND_X[0], ri.BAND_X[-1]) == (0, 1)
    ax = plot_roc(*world(20))
    left, right = ax.transData.transform([(0, 0), (1, 0)])[:, 0]
    assert np.diff(ri.BAND_X).max() * (right - left) < 1.5


# --- the interval -------------------------------------------------------------


def test_the_ends_are_those_of_all_possible_draws():
    label = np.array([1, 1, 1, 0, 0, 0])
    score = np.array([0.9, 0.6, 0.3, 0.7, 0.4, 0.1])
    draws = itertools.product(itertools.product(range(3), repeat=3), repeat=2)
    areas = [
        np.mean([score[p] > score[3 + n] for p in ones for n in zeros])
        for ones, zeros in draws
    ]
    truth = np.c_[1 - label, label]
    found = ri.roc_interval(
        truth, np.c_[1 - score, score], [1], ci=0.8, n_boot=20_000, seed=0, groups=None
    )
    low, high = np.quantile(areas, [0.1, 0.9])
    assert (found.low[0], found.high[0]) == pytest.approx((low, high), abs=1e-12)


def test_the_true_area_is_inside_in_about_95_of_100_test_sets():
    true = 0.5 * (1 + math.erf(0.6 / 2))  # two normal worlds, 0.6 apart
    rng = np.random.default_rng(3)
    inside = 0
    for seed in range(200):
        label = np.arange(100) % 2
        score = label * 0.6 + rng.normal(size=100)
        found = ri.roc_interval(
            np.c_[1 - label, label],
            np.c_[-score, score],
            [1],
            **{**SETTINGS, "seed": seed},
        )
        inside += found.low[0] <= true <= found.high[0]
    assert 0.89 <= inside / 200 <= 0.99


def test_the_mean_of_the_classes_uses_the_same_draw_for_all():
    label, table = world(90, classes=3)
    truth = np.eye(3, dtype=int)[label]
    found = ri.roc_interval(truth, table, [0, 1, 2], **SETTINGS)
    curves = [ri._curve_of_draw(truth[:, c], table[:, c]) for c in range(3)]
    expected = bootstrap_interval(
        lambda times: sum(curve(times) for curve in curves) / 3,
        90,
        strata=label,
        n_boot=200,
    )
    np.testing.assert_allclose(found.low, expected.low)
    np.testing.assert_allclose(found.high, expected.high)


def test_a_rare_class_is_never_missing():
    label = np.repeat([0, 1], [40, 2])
    score = np.random.default_rng(0).random(42)
    found = ri.roc_interval(
        np.c_[1 - label, label], np.c_[1 - score, score], [1], **SETTINGS
    )
    assert found.n_left_out == 0
    assert found.smallest == 2


def test_rows_with_several_classes_are_drawn_from_all():
    truth = np.array([[1, 1], [0, 1], [1, 0], [0, 0], [1, 1], [0, 1]])
    score = np.random.default_rng(0).random((6, 2))
    found = ri.roc_interval(truth, score, [0], **SETTINGS)
    from_all = bootstrap_interval(
        ri._curve_of_draw(truth[:, 0], score[:, 0]), 6, n_boot=200
    )
    assert found.n_left_out == from_all.n_left_out > 0
    np.testing.assert_array_equal(found.low, from_all.low)
    np.testing.assert_array_equal(found.high, from_all.high)


def test_groups_are_counted_and_not_rows():
    label = np.repeat([0, 1, 0, 1], [10, 20, 30, 40])
    groups = np.repeat(list("abcd"), [10, 20, 30, 40])
    score = np.random.default_rng(0).random(100)
    table = np.c_[1 - label, label], np.c_[1 - score, score]
    assert ri.roc_interval(*table, [1], **SETTINGS).smallest == 40
    found = ri.roc_interval(*table, [1], **{**SETTINGS, "groups": groups})
    assert found.smallest == 2


# --- the plot -----------------------------------------------------------------


@pytest.mark.parametrize("extra", [{}, {"plot_macro": True}, {"class_index": 1}])
def test_without_ci_nothing_is_added(extra):
    ax, bands, texts = picture(*world(60, classes=3), **extra)
    assert len(ax.collections) == len(bands) == 0
    assert ax.get_legend().get_title().get_text() == "ROC AUC"
    for text in texts[:-1]:
        assert re.fullmatch(r"[\w -]+ \(area = \d\.\d{4}\)", text), text


def test_the_lines_are_the_same_with_and_without():
    data = world(60, classes=3)
    without, with_it = (
        [
            (line.get_xydata().tolist(), line.get_color(), line.get_linestyle())
            for line in picture(*data, plot_macro=True, **options)[0].get_lines()
        ]
        for options in ({}, {"ci": 0.9, "n_boot": 20})
    )
    assert without == with_it


def test_the_legend_shows_the_area_and_its_interval():
    label, table = world(60, classes=3)
    truth = np.eye(3, dtype=int)[label]
    ax, _, texts = picture(label, table, ci=0.95, n_boot=200, digits=2, plot_macro=True)
    assert ax.get_legend().get_title().get_text() == "ROC AUC, 95% interval"
    names = ["Class 0", "Class 1", "Class 2", "micro-average", "macro-average"]
    curves = [[0], [1], [2], [slice(None)], [0, 1, 2]]
    for name, text, columns in zip(names, texts, curves):
        found = ri.roc_interval(truth, table, columns, **SETTINGS)
        ends_ = f"({found.low[0]:.2f} to {found.high[0]:.2f})"
        assert re.fullmatch(rf"{name}: area \d\.\d\d {re.escape(ends_)}", text), text
    assert f"{roc_auc_score(truth[:, 0], table[:, 0]):.2f} (" in texts[0]


def test_each_curve_has_a_pale_band_of_its_color():
    label, table = world(90, classes=3)
    truth = np.eye(3, dtype=int)[label]
    ax, bands, _ = picture(label, table, ci=0.8, n_boot=200, plot_macro=True)
    curves = [[0], [1], [2], [slice(None)], [0, 1, 2]]
    assert len(bands) == len(curves)
    for band, line, columns in zip(bands, ax.get_lines(), curves):
        color = to_rgba(line.get_color())
        assert tuple(band.get_facecolor()[0]) == (*color[:3], 0.15)
        assert band.get_zorder() < line.get_zorder()
        found = ri.roc_interval(truth, table, columns, **{**SETTINGS, "ci": 0.8})
        places, low, high = ends(band)
        np.testing.assert_allclose(places, ri.BAND_X)
        np.testing.assert_allclose(low, found.low[1:])
        np.testing.assert_allclose(high, found.high[1:])


def test_only_the_curves_that_are_shown_have_a_band():
    _, bands, texts = picture(
        *world(90, classes=3),
        ci=0.95,
        n_boot=20,
        to_plot_class_index=[1],
        plot_micro=False,
    )
    assert len(bands) == 1
    assert [text.split(":")[0] for text in texts[:-1]] == ["Class 1"]


def test_the_same_call_twice_gives_the_same_numbers():
    data = world(60)
    np.random.seed(1)
    first = picture(*data, ci=0.95, n_boot=100)[2]
    np.random.seed(2)
    assert picture(*data, ci=0.95, n_boot=100)[2] == first
    assert picture(*data, ci=0.95, n_boot=100, seed=1)[2] != first


def test_rows_that_belong_together_give_a_wider_interval():
    rng = np.random.default_rng(0)
    patient = np.repeat(np.arange(40), 5)
    sick = np.arange(40) % 2
    score = sick[patient] + rng.normal(size=40)[patient] + rng.normal(size=200) / 5
    # The index of the table says nothing about the order of its rows.
    names = pd.Series(patient, index=patient[::-1]).map("patient {}".format)

    def width(**options):
        text = picture(sick[patient], score, ci=0.95, n_boot=300, **options)[2][1]
        low, high = re.findall(r"\((.+) to (.+)\)", text)[0]
        return float(high) - float(low)

    assert width(groups=names) > 1.6 * width()
    assert width(groups=names) == width(groups=patient)


def test_groups_need_ci():
    with pytest.raises(ValueError, match="needs ci too, such as ci=0.95"):
        plot_roc(*world(20), groups=np.arange(20))


@pytest.mark.parametrize(
    ("options", "error", "words"),
    [
        ({"ci": 95}, ValueError, "ci must be between 0 and 1"),
        ({"ci": 0.95, "n_boot": 0}, ValueError, "n_boot must be at least 1"),
        ({"ci": 0.95, "seed": "a"}, TypeError, "seed must be an int"),
        ({"ci": 0.95, "groups": [1, 2]}, ValueError, "groups has 2 values for 20"),
    ],
)
def test_a_wrong_option_is_told(options, error, words):
    with pytest.raises(error, match=words):
        plot_roc(*world(20), **options)


def test_no_interval_for_two_curves_that_are_upside_down():
    label, table = world(60, distance=3)
    table[:, 0] = 1 - table[:, 1]
    with pytest.raises(ValueError, match="Leave class_index out"):
        plot_roc(label, table, class_index=0, ci=0.95)
    # The way that the message names is right, and so are the other cases.
    area = roc_auc_score(label == 0, table[:, 0])
    assert area > 0.9
    for options in ({"to_plot_class_index": [0]}, {"class_index": 1}):
        text = picture(label, table, ci=0.95, n_boot=20, **options)[2][0]
        assert text.startswith(f"Class 0: area {area:.4f} (")
    label, table = world(60, classes=3)
    assert picture(label, table, class_index=0, ci=0.95, n_boot=20)[2][1].startswith(
        f"Class 0: area {roc_auc_score(label == 0, table[:, 0]):.4f} ("
    )
    plot_roc(*world(60), class_index=0)  # without an interval as before


# --- the warnings -------------------------------------------------------------


def told(*args, **options):
    """Return what the plot warns about, and check whose line it names."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        plot_roc(*args, ci=0.95, n_boot=100, **options)
    mine = [w for w in seen if str(w.message).startswith("plot_roc: ")]
    assert {w.filename for w in mine} <= {__file__}
    assert {w.category for w in mine} <= {UserWarning}
    return [str(w.message) for w in mine]


def test_enough_rows_give_no_warning():
    assert told(*world(30, classes=3)) == []


def test_few_rows_in_a_class_are_told_with_their_number():
    rng = np.random.default_rng(0)
    label = np.repeat([0, 1], [40, 9])
    messages = told(label, rng.random(49), plot_micro=False)
    assert len(messages) == 1
    assert "fewer than 10 rows" in messages[0]
    assert messages[0].endswith(": Class 0 (9), Class 1 (9).")
    assert told(np.repeat([0, 1], [40, 10]), rng.random(50)) == []


def test_few_groups_are_told():
    label = np.repeat([0, 1], 30)
    groups = np.repeat(np.arange(20), 3) + label * 100
    score = np.random.default_rng(0).random(60)
    assert told(label, score, groups=groups) == []
    messages = told(label, score, groups=groups // 2)
    assert len(messages) == 1
    assert "fewer than 10 groups" in messages[0]


def test_an_interval_without_width_is_told():
    label = np.repeat([0, 1], 20)
    messages = told(label, label * 0.5 + np.linspace(0, 0.4, 40), plot_micro=False)
    assert len(messages) == 1
    assert "no width" in messages[0]
    assert messages[0].endswith(": Class 0 (1), Class 1 (1).")


def test_draws_without_a_class_are_told_with_their_number():
    # Each document has questions of both kinds, but one: no class to draw in.
    groups = np.repeat(np.arange(12), 5)
    label = np.zeros(60, int)
    label[:2] = 1
    score = np.random.default_rng(0).random(60)
    messages = told(label, score, groups=groups, plot_micro=False)
    found = re.search(r"some of the 100 draws.*Class 0 \((\d+)\)", messages[-1])
    share = int(found.group(1)) / 100
    assert share == pytest.approx((11 / 12) ** 12, abs=0.15)


def test_a_warning_names_five_curves_at_most():
    label, table = world(16, classes=8)
    message = told(label, table, plot_micro=False)[0]
    assert message.endswith("Class 4 (2) and 3 more.")
