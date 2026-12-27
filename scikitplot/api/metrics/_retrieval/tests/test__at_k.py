# scikitplot/api/metrics/_retrieval/tests/test__at_k.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The plot of a retrieval metric over k."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from .....corpus import (
    hit_rate_at_k,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from .. import _at_k
from .._at_k import plot_retrieval_at_k

METRICS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "ndcg": ndcg_at_k,
    "mrr": mean_reciprocal_rank,
    "hit_rate": hit_rate_at_k,
    "map": mean_average_precision,
}


@pytest.fixture(autouse=True)
def no_figure_stays_open():
    yield
    plt.close("all")


def evaluation(queries=30, results=12):
    """Return graded relevance and the rankings of two systems, always the same."""
    generator = np.random.default_rng(0)
    relevant, found = {}, {"weak": {}, "strong": {}}
    for number in range(queries):
        query = f"q{number}"
        chosen = generator.choice(40, generator.integers(1, 6), replace=False)
        relevant[query] = {int(d): int(generator.integers(1, 4)) for d in chosen}
        for name, skill in (("weak", 0.5), ("strong", 2.0)):
            score = generator.normal(size=40)
            score[chosen] += skill
            found[name][query] = np.argsort(-score)[:results].tolist()
    return relevant, found


def data_of(line):
    return np.asarray(line.get_xdata()).tolist(), np.asarray(line.get_ydata())


def legend_of(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


@pytest.mark.parametrize("metric", sorted(METRICS))
def test_the_lines_show_what_the_metric_functions_return(metric):
    relevant, found = evaluation()
    ax = plot_retrieval_at_k(relevant, found, metric=metric, k_values=[12, 1, 5])
    assert len(ax.lines) == 2
    for line, run in zip(ax.lines, found.values()):
        places, heights = data_of(line)
        assert places == [1, 5, 12]
        expected = [METRICS[metric](relevant, run, k=k) for k in places]
        np.testing.assert_allclose(heights, expected, rtol=1e-12)


def test_the_text_of_the_plot():
    relevant, found = [["a", "b"]], {"one": [["a", "x"]], "two": [["a", "b"]]}
    ax = plot_retrieval_at_k(relevant, found, metric="ndcg", k_values=[1, 2], digits=2)
    assert legend_of(ax) == ["one (nDCG@2 = 0.61)", "two (nDCG@2 = 1.00)"]
    assert ax.get_ylabel() == "nDCG@k"
    assert ax.get_legend().get_title().get_text() in ("", "None")
    assert not ax.collections


def test_the_default_is_1_to_10():
    ax = plot_retrieval_at_k(*evaluation())
    assert data_of(ax.lines[0])[0] == list(range(1, 11))


def test_two_systems_differ_in_more_than_the_colour():
    first, second = plot_retrieval_at_k(*evaluation()).lines
    assert first.get_marker() != second.get_marker()
    assert first.get_color() != second.get_color()


def test_more_systems_than_markers():
    relevant, found = evaluation(queries=2)
    many = {f"s{number}": found["weak"] for number in range(11)}
    assert len(plot_retrieval_at_k(relevant, many).lines) == 11


# --- a system that has fewer results than k ------------------------------------


def test_a_line_is_dotted_where_the_system_has_no_more_results():
    relevant, found = evaluation()
    found["weak"] = {query: ids[:3] for query, ids in found["weak"].items()}
    ax = plot_retrieval_at_k(relevant, found, k_values=[1, 3, 5, 8])
    solid, dotted, other, sign = ax.lines
    assert data_of(solid)[0] == [1, 3]
    assert (solid.get_linestyle(), dotted.get_linestyle()) == ("-", ":")
    places, heights = data_of(dotted)
    assert places == [3, 5, 8]
    np.testing.assert_allclose(
        heights, [recall_at_k(relevant, found["weak"], k=k) for k in places]
    )
    # The point at 3 has its marker already, on the solid part.
    assert dotted.get_markevery() == slice(1, None)
    assert data_of(other)[0] == [1, 3, 5, 8]
    assert legend_of(ax)[-1] == sign.get_label() == "no more results"
    assert len(legend_of(ax)) == 3


def test_one_long_ranking_is_enough_for_a_solid_line():
    ax = plot_retrieval_at_k(
        [["a"], ["b"]], {"s": [["a"], ["x", "y", "b"]]}, k_values=[1, 2, 3]
    )
    assert [line.get_linestyle() for line in ax.lines] == ["-"]


def test_a_system_without_any_result_is_drawn_and_named():
    ax = plot_retrieval_at_k([["a"], ["b"]], {"empty": [[], []]}, k_values=[1, 2])
    _, dotted, _ = ax.lines
    assert data_of(dotted)[0] == [1, 2]
    assert dotted.get_markevery() == slice(0, None)
    assert legend_of(ax)[0] == "empty (Recall@2 = 0.000)"


# --- the band ------------------------------------------------------------------


def band_of(ax, number=0):
    """Return the lower and the upper end of a band for each k."""
    corners = ax.collections[number].get_paths()[0].vertices
    places = sorted(set(corners[:, 0]))
    ends = [corners[corners[:, 0] == place, 1] for place in places]
    return np.array([[end.min() for end in ends], [end.max() for end in ends]])


def test_the_band_is_the_interval_of_the_means_of_drawn_queries():
    relevant, found = evaluation()
    ax = plot_retrieval_at_k(
        relevant, found, k_values=[1, 5], ci=0.9, n_boot=300, seed=4
    )
    assert len(ax.collections) == 2
    for number, run in enumerate(found.values()):
        table = np.column_stack(
            [recall_at_k(relevant, run, k=k, average=None) for k in (1, 5)]
        )
        generator = np.random.default_rng(4)
        means = [
            np.average(
                table, axis=0, weights=generator.multinomial(30, np.full(30, 1 / 30))
            )
            for _ in range(300)
        ]
        expected = np.quantile(means, [0.05, 0.95], axis=0)
        np.testing.assert_allclose(band_of(ax, number), expected, rtol=1e-12)
    assert ax.get_legend().get_title().get_text() == "Band: 90% over queries"


def test_the_band_of_a_single_cutoff_is_seen():
    relevant, found = evaluation()
    pictures = []
    for ci in (None, 0.95):
        ax = plot_retrieval_at_k(
            relevant, found, k_values=[5], ci=ci, show_labels=False, show_fig=False
        )
        ax.set_position([0.1, 0.1, 0.8, 0.8])
        ax.figure.canvas.draw()
        pictures.append(np.asarray(ax.figure.canvas.buffer_rgba()).copy())
    assert (pictures[0] != pictures[1]).any(), "an area over one place has no width"
    # It shows the interval that the plot of several cutoffs has at this place.
    several = plot_retrieval_at_k(relevant, found, k_values=[1, 5], ci=0.95)
    for number, lines in enumerate(ax.collections):
        (segment,) = lines.get_segments()
        expected = [[5, end] for end in band_of(several, number)[:, 1]]
        np.testing.assert_allclose(segment, expected, rtol=1e-12)


def test_the_seed_decides_the_band():
    relevant, found = evaluation()
    first, again, other = (
        band_of(plot_retrieval_at_k(relevant, found, ci=0.95, seed=seed))
        for seed in (0, 0, 1)
    )
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_drawing_in_parts_gives_the_same_band(monkeypatch):
    table = np.random.default_rng(0).random((20, 3))
    at_once = _at_k._band(table, 0.95, 50, 0)
    monkeypatch.setattr(_at_k, "_DRAWN_AT_ONCE", 20 * 7)
    # Not bit by bit: how a matrix product rounds depends on the processor.
    np.testing.assert_allclose(
        _at_k._band(table, 0.95, 50, 0), at_once, rtol=1e-12, atol=0
    )


def test_the_band_covers_the_true_mean_as_often_as_it_says():
    generator = np.random.default_rng(1)
    hits = 0
    for number in range(400):
        table = (generator.random((60, 1)) < 0.5).astype(float)
        low, high = _at_k._band(table, 0.95, 400, number)
        hits += low[0] <= 0.5 <= high[0]
    assert 0.91 <= hits / 400 <= 0.98


def test_a_query_left_out_is_in_neither_the_mean_nor_the_band():
    relevant, found = evaluation(queries=10)
    all_answered = plot_retrieval_at_k(relevant, found, ci=0.95)
    relevant = {**relevant, "none": []}
    found = {name: {**run, "none": [1, 2]} for name, run in found.items()}
    left_out = plot_retrieval_at_k(relevant, found, ci=0.95, zero_division=np.nan)
    np.testing.assert_allclose(
        data_of(left_out.lines[0])[1], data_of(all_answered.lines[0])[1]
    )
    np.testing.assert_allclose(band_of(left_out), band_of(all_answered))


def test_one_query_has_no_band():
    with pytest.raises(ValueError, match="at least 2 queries"):
        plot_retrieval_at_k([["a"]], {"s": [["a"]]}, ci=0.95)
    assert plt.get_fignums() == []


# --- wrong options and a large range -------------------------------------------


@pytest.mark.parametrize(
    ("options", "error", "words"),
    [
        ({"k_values": 10}, TypeError, r"such as \[1, 5, 10\], got int"),
        ({"k_values": "10"}, TypeError, "got str"),
        ({"k_values": {1: 2}}, TypeError, "got dict"),
        ({"k_values": [1, 2.0]}, TypeError, "a k in k_values must be an int"),
        ({"k_values": [True]}, TypeError, "got bool"),
        ({"k_values": [0, 1]}, ValueError, "at least 1, got 0"),
        ({"k_values": []}, ValueError, "no cutoff"),
        ({"k_values": [1, 1]}, ValueError, "k_values has a cutoff twice"),
        ({"ci": 95}, ValueError, "such as 0.95, got 95"),
        ({"ci": 0}, ValueError, "between 0 and 1"),
        ({"ci": 1.0}, ValueError, "between 0 and 1"),
        ({"ci": float("nan")}, ValueError, "between 0 and 1"),
        ({"ci": True}, TypeError, "ci must be a number"),
        ({"ci": "0.95"}, TypeError, "ci must be a number"),
        ({"n_boot": 0}, ValueError, "n_boot must be at least 1"),
        ({"seed": -1}, ValueError, "seed must be at least 0"),
        ({"seed": None}, TypeError, "seed must be an int"),
    ],
)
def test_a_wrong_option_is_named_and_leaves_no_figure(options, error, words):
    with pytest.raises(error, match=words):
        plot_retrieval_at_k(*evaluation(queries=3), **options)
    assert plt.get_fignums() == []


def test_a_large_range_on_a_log_axis():
    documents = list(range(1000))
    figure, axes = plt.subplots()
    axes.set_xscale("log")
    cutoffs = np.array([1, 10, 100, 1000])
    ax = plot_retrieval_at_k([[999], [0]], {"s": [documents] * 2}, k_values=cutoffs, ax=axes)
    assert ax.get_xscale() == "log"
    assert data_of(ax.lines[0])[1].tolist() == [0.5, 0.5, 0.5, 1.0]
    figure.canvas.draw()
    assert "$\\mathdefault{10^{2}}$" in [text.get_text() for text in ax.get_xticklabels()]


@pytest.mark.parametrize("cutoffs", [[1, 2], [5], [1, 100]])
def test_the_numbers_below_the_axis_are_whole(cutoffs):
    ax = plot_retrieval_at_k([["a"]], {"s": [["a", "b"]]}, k_values=cutoffs)
    low, high = ax.get_xlim()
    ticks = [float(tick) for tick in ax.get_xticks() if low <= tick <= high]
    assert ticks
    assert all(tick.is_integer() for tick in ticks)
