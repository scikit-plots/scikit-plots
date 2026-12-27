# scikitplot/api/metrics/_retrieval/tests/test__difference.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The plot of the difference between two systems, query by query."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from .....corpus import evaluate_retrieval, ndcg_at_k, recall_at_k
from .._difference import plot_retrieval_difference
from .test__at_k import evaluation, legend_of

# recall@2 of new: 1, 0, 1, 0.5 and 0; of old: 0, 1, 1, 0 and 0.5
RELEVANT = {"up": ["a"], "down": ["a"], "same": ["a"], "bit": ["a", "b"], "half": ["a", "b"]}
FOUND = {
    "old": {"up": ["x"], "down": ["a"], "same": ["a"], "bit": ["x"], "half": ["b", "x"]},
    "new": {"up": ["a"], "down": ["x"], "same": ["x", "a"], "bit": ["b"], "half": ["x"]},
}


@pytest.fixture(autouse=True)
def no_figure_stays_open():
    yield
    plt.close("all")


def draw(relevant=RELEVANT, found=FOUND, **options):
    settings = {"system": "new", "baseline": "old", "metric": "recall", "k": 2}
    return plot_retrieval_difference(relevant, found, **{**settings, **options})


def bars_of(ax):
    """Return {place: height} of the bars, read from the corners that are drawn."""
    bars = {}
    for shape in ax.collections:
        for path in shape.get_paths():
            for corner, height in path.vertices:
                if height:
                    side = round(corner - round(corner), 6)
                    bars.setdefault(round(corner), {})[side] = height
    for corners in bars.values():
        # Two upper corners of the same height, or it is no bar.
        assert sorted(corners) == [-0.4, 0.4]
        assert len(set(corners.values())) == 1
    return {place: corners[0.4] for place, corners in sorted(bars.items())}


def test_the_bars_are_the_differences_from_best_to_worst():
    ax = draw()
    # Place 2 is the query where both are equal: no bar.
    assert bars_of(ax) == {0: 1.0, 1: 0.5, 3: -0.5, 4: -1.0}
    assert ax.get_xlabel() == "5 queries, best to worst"
    assert ax.get_ylabel() == "Difference in Recall@2"
    assert ax.get_xlim() == (-1, 5)


def test_the_cutoff_is_used():
    ax = draw(k=1)
    assert bars_of(ax) == {0: 1.0, 1: 0.5, 2: -0.5, 3: -1.0, 4: -1.0}
    assert ax.get_ylabel() == "Difference in Recall@1"


def test_the_legend_counts_and_shows_the_mean():
    ax = draw()
    assert legend_of(ax) == ["new better: 2", "old better: 2", "same: 1", "mean: +0.000"]
    assert ax.lines[-1].get_ydata()[0] == 0


def test_the_other_way_round_turns_the_bars():
    turned = bars_of(draw(system="old", baseline="new"))
    assert turned == {0: 1.0, 1: 0.5, 3: -0.5, 4: -1.0}
    assert "old lost most:\nup (-1.000)\nbit (-0.500)" in [
        text.get_text() for text in draw(system="old", baseline="new").texts
    ]


def test_the_values_are_those_of_the_metrics_and_of_the_report():
    relevant, found = evaluation()
    ax = plot_retrieval_difference(relevant, found, system="strong", baseline="weak")
    each = [ndcg_at_k(relevant, found[name], k=10, average=None) for name in found]
    expected = np.sort(each[1] - each[0])[::-1]
    drawn = bars_of(ax)
    np.testing.assert_allclose(
        [drawn.get(place, 0) for place in range(30)], expected, rtol=1e-12
    )

    reports = {
        name: evaluate_retrieval(run.get, {q: q for q in relevant}, relevant)
        for name, run in found.items()
    }
    numbers = {
        row.metric: row for row in reports["strong"].compare(reports["weak"]).metrics
    }["ndcg@10"]
    assert legend_of(ax) == [
        f"strong better: {numbers.wins}",
        f"weak better: {numbers.losses}",
        f"same: {numbers.ties}",
        f"mean: {numbers.delta:+.3f}",
    ]
    assert ax.lines[-1].get_ydata()[0] == pytest.approx(numbers.delta, rel=1e-12)


def test_the_mean_is_the_difference_of_the_means():
    found = {name: {**run, "down": ["a"]} for name, run in FOUND.items()}
    mean = draw(found=found).lines[-1].get_ydata()[0]
    expected = [recall_at_k(RELEVANT, found[name], k=2) for name in ("new", "old")]
    assert mean == pytest.approx(expected[0] - expected[1])


# --- the queries that lost most --------------------------------------------------


def worst_of(ax):
    return [text.get_text().split("\n") for text in ax.texts]


def test_the_queries_that_lost_most_are_named_worst_first():
    assert worst_of(draw()) == [["new lost most:", "down (-1.000)", "half (-0.500)"]]
    assert worst_of(draw(n_worst=1, digits=1)) == [["new lost most:", "down (-1.0)"]]
    assert worst_of(draw(n_worst=0)) == []


def test_nobody_is_named_when_no_query_lost():
    assert worst_of(draw(found={**FOUND, "old": {q: [] for q in RELEVANT}})) == []


def test_queries_without_a_name_are_called_by_their_position():
    found = {name: list(run.values()) for name, run in FOUND.items()}
    ax = draw(list(RELEVANT.values()), found)
    assert worst_of(ax) == [["new lost most:", "1 (-1.000)", "4 (-0.500)"]]


def test_a_query_left_out_does_not_move_the_names():
    relevant = {"none": [], **RELEVANT}
    found = {name: {"none": ["a"], **run} for name, run in FOUND.items()}
    ax = draw(relevant, found, zero_division=np.nan)
    assert worst_of(ax) == worst_of(draw())
    assert bars_of(ax) == bars_of(draw())
    assert ax.get_xlabel() == "5 queries, best to worst"


def test_a_long_query_is_cut_and_a_dollar_is_drawn():
    query = "how much is\n$5 and $6 in a currency that nobody uses any more"
    ax = draw({query: ["a"]}, {"old": {query: ["a"]}, "new": {query: ["x"]}})
    ax.figure.canvas.draw()
    assert worst_of(ax) == [["new lost most:", r"how much is \$5 and \$6 in a... (-1.000)"]]


# --- edges ------------------------------------------------------------------------


def test_two_equal_systems():
    ax = draw(found={"old": FOUND["old"], "new": FOUND["old"]})
    ax.figure.canvas.draw()
    assert bars_of(ax) == {}
    assert legend_of(ax) == ["new better: 0", "old better: 0", "same: 5", "mean: +0.000"]


def test_a_third_system_is_not_read():
    # Its rankings are wrong, and nobody asked for it.
    assert bars_of(draw(found={**FOUND, "third": None})) == bars_of(draw())


def test_many_queries_are_one_shape_for_each_side():
    relevant = [[0]] * 9000
    found = {"old": [[0], [1], [0]] * 3000, "new": [[1], [0], [0]] * 3000}
    ax = draw(relevant, found)
    assert len(ax.collections) == 2
    assert not ax.patches
    assert legend_of(ax)[:3] == ["new better: 3000", "old better: 3000", "same: 3000"]


@pytest.mark.parametrize(
    ("queries", "losing"), [(100, 100), (101, 101), (595, 127), (2000, 60)]
)
def test_every_bar_is_seen_on_the_screen(queries, losing):
    # recall@2 of new is 0.5 less for the losing queries, and 1 less for the last.
    relevant = [["a", "b"]] * queries
    found = {
        "old": [["a", "b"]] * queries,
        "new": [["a", "b"]] * (queries - losing) + [["a"]] * (losing - 1) + [["x"]],
    }
    ax = draw(relevant, found, n_worst=0, show_labels=False, show_fig=False)
    for line in ax.spines.values():
        # The frame touches the outer bars, and could be taken for one.
        line.set_visible(False)
    colour = (255 * ax.collections[1].get_facecolor()[0, :3]).round()

    for tenth in range(10):
        # Where a bar falls on the pixels decides if it can be lost. The layout
        # depends on the fonts of the computer, so the place is set here, and
        # moved over one pixel in ten steps.
        left = 0.1 + tenth / 10 / ax.figure.bbox.width
        ax.set_position([left, 0.1, 0.8, 0.8])
        ax.figure.canvas.draw()
        pixels = np.asarray(ax.figure.canvas.buffer_rgba())[..., :3].astype(int)

        # No grid line is at the heights -0.33 and -0.77.
        (first, y), (last, _) = ax.transData.transform(
            [(queries - losing - 0.4, -0.33), (queries - 0.6, -0.33)]
        )
        # Agg paints a shape half a pixel to the right of its place. Only pixels
        # that the bars cover as a whole are read.
        bars = pixels[len(pixels) - 1 - int(y), int(first) + 2 : int(last)]
        full = np.abs(bars - colour).max(axis=1) <= 2
        if queries <= 100:
            assert 0.5 < full.mean() < 0.9, "the bars have gaps"
        else:
            assert full.all(), "no gap, and no bar that is missing"

        x, y = ax.transData.transform((queries - 1, -0.77))
        around = pixels[len(pixels) - 1 - int(y), int(x) - 1 : int(x) + 3]
        assert np.abs(around - 255).max() > 40, "the longest bar is there"


@pytest.mark.parametrize(
    ("options", "error", "words"),
    [
        ({"system": "third"}, ValueError, "system='third' is not in y_pred, which has"),
        ({"baseline": "third"}, ValueError, "baseline='third' is not in y_pred"),
        ({"baseline": "new"}, ValueError, "both 'new'"),
        ({"k": 0}, ValueError, "k must be at least 1"),
        ({"k": None}, TypeError, "k must be an int"),
        ({"k": [1]}, TypeError, "k must be an int"),
        ({"n_worst": -1}, ValueError, "n_worst must be at least 0"),
    ],
)
def test_a_wrong_option_is_named_and_leaves_no_figure(options, error, words):
    with pytest.raises(error, match=words):
        draw(**options)
    assert plt.get_fignums() == []
