# scikitplot/api/metrics/_retrieval/tests/test__shared.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""What both retrieval plots share: input, values, options and names."""

import inspect
import sys
import types
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from .... import metrics
from .....corpus import UndefinedMetricWarning, ranking_metrics
from .....corpus._metrics._ranking import METRIC_NAMES
from ...._utils.validation import _SHARED_OPTIONS
from .. import _shared

RELEVANT = {"q1": {"a": 3, "b": 1}, "q2": ["c"], "q3": ["d", "e"]}
FOUND = {
    "old": {"q1": ["x", "a", "b"], "q2": ["y", "z", "c"], "q3": ["d", "x", "y"]},
    "new": {"q1": ["a", "b", "x"], "q2": ["c", "y", "z"], "q3": ["x", "y", "z"]},
}


def draw_at_k(relevant=RELEVANT, found=FOUND, **options):
    return metrics.plot_retrieval_at_k(
        relevant, found, **{"k_values": [1, 2, 3], **options}
    )


def draw_difference(relevant=RELEVANT, found=FOUND, **options):
    return metrics.plot_retrieval_difference(
        relevant, found, **{"system": "new", "baseline": "old", "k": 3, **options}
    )


both = pytest.mark.parametrize("draw", [draw_at_k, draw_difference])


@pytest.fixture(autouse=True)
def no_figure_stays_open():
    plt.close("all")
    yield
    plt.close("all")


def values(relevant=RELEVANT, found=FOUND, **options):
    settings = {
        "metric": "recall",
        "k_values": [1, 2, 3],
        "relevance_threshold": 1,
        "gain": "linear",
        "duplicates": "raise",
        "zero_division": "warn",
        "stacklevel": 2,
    }
    return _shared.query_values(relevant, found, **{**settings, **options})


def test_values_worked_out_by_hand():
    found = values()
    np.testing.assert_allclose(found["old"], [[0, 0.5, 1], [0, 0, 1], [0.5, 0.5, 0.5]])
    np.testing.assert_allclose(found["new"], [[0.5, 1, 1], [1, 1, 1], [0, 0, 0]])


def test_every_metric_with_a_cutoff_can_be_drawn():
    assert {*_shared.METRIC_LABELS, "r_precision"} == set(METRIC_NAMES)


@both
@pytest.mark.parametrize(
    "option", ["relevance_threshold", "gain", "duplicates", "zero_division"]
)
def test_the_defaults_are_those_of_the_metrics(draw, option):
    plot = {
        draw_at_k: metrics.plot_retrieval_at_k,
        draw_difference: metrics.plot_retrieval_difference,
    }[draw]
    theirs = inspect.signature(ranking_metrics).parameters[option].default
    assert inspect.signature(plot).parameters[option].default == theirs


# --- a query without a relevant document ------------------------------------

UNANSWERED = {**RELEVANT, "q3": []}


@both
def test_an_unanswered_query_counts_as_0_and_one_warning_says_so(draw):
    with pytest.warns(UndefinedMetricWarning) as caught:
        draw(UNANSWERED, metric="recall")
    assert len(caught) == 1
    assert "recall is undefined for 1 of 3 queries" in str(caught[0].message)
    assert caught[0].filename == __file__


def test_an_unanswered_query_counts_as_0_in_the_values():
    with pytest.warns(UndefinedMetricWarning):
        assert values(UNANSWERED)["new"][2].tolist() == [0, 0, 0]


@pytest.mark.parametrize("chosen", [0.0, 1.0, np.nan])
def test_a_chosen_value_for_an_unanswered_query_warns_nobody(chosen):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = values(UNANSWERED, zero_division=chosen)
    np.testing.assert_array_equal(found["new"][2], [chosen] * 3)


@both
def test_only_unanswered_queries_left_out_are_an_error_without_a_figure(draw):
    with pytest.raises(ValueError, match="no query has a value for recall"):
        draw({q: [] for q in RELEVANT}, metric="recall", zero_division=np.nan)
    assert plt.get_fignums() == []


# --- wrong input -------------------------------------------------------------


@both
@pytest.mark.parametrize(
    ("options", "error", "words"),
    [
        ({"figsice": (3, 3)}, TypeError, "unknown option: figsice"),
        ({"metric": "accuracy"}, ValueError, "metric must be one of"),
        ({"metric": "recall@5"}, ValueError, "metric must be one of"),
        ({"metric": "r_precision"}, ValueError, "metric must be one of"),
        ({"metric": ["recall"]}, ValueError, "metric must be one of"),
        ({"digits": -1}, ValueError, "digits must be at least 0"),
        ({"digits": 2.0}, TypeError, "digits must be an int"),
        ({"ncols": 2}, ValueError, "one plot"),
        ({"nrows": 2}, ValueError, "one plot"),
        ({"ax": [1]}, ValueError, "ax must be one Axes, got list"),
        ({"gain": "log"}, ValueError, "gain must be one of"),
        ({"relevance_threshold": 0}, ValueError, "relevance_threshold must be"),
        ({"zero_division": "0"}, ValueError, "zero_division must be"),
        ({"duplicates": "last"}, ValueError, "duplicates must be one of"),
        ({"found": {}}, ValueError, "y_pred has no system"),
        ({"found": [["a"]]}, TypeError, "one system as"),
        ({"relevant": {"q1": ["a"]}}, ValueError, "same query identifiers"),
    ],
)
def test_a_wrong_input_is_named_and_leaves_no_figure(draw, options, error, words):
    with pytest.raises(error, match=words):
        draw(**options)
    assert plt.get_fignums() == []


def test_the_options_of_the_other_plots_are_known():
    one_plot = {"nrows": 1, "ncols": 1}
    assert _shared.check_options({**dict.fromkeys(_SHARED_OPTIONS), **one_plot}) is None


def test_the_message_names_the_system():
    found = {**FOUND, "new": {**FOUND["new"], "q2": ["c", "c"]}}
    with pytest.raises(ValueError, match=r"y_pred\['new'\]: query 'q2': 'c' appears"):
        values(found=found)
    first = values(found=found, duplicates="first")
    assert first["new"][1].tolist() == [1, 1, 1]


@pytest.mark.parametrize(
    ("relevant", "found", "words"),
    [
        ({q: iter(d) for q, d in RELEVANT.items()}, FOUND, "An entry of y_true"),
        (iter([["a"]]), {"new": [["a"]]}, "y_true can be read only once"),
        ([["a"]], {"new": iter([["a"]])}, r"y_pred\['new'\] can be read only once"),
        ([["a"]], {"new": [iter(["a"])]}, r"An entry of y_pred\['new'\]"),
    ],
)
def test_an_iterator_is_refused(relevant, found, words):
    # The second system would find it empty, and get wrong values in silence.
    with pytest.raises(TypeError, match=words):
        values(relevant, found)


class CorpusThatDoesNotRun(types.ModuleType):
    """Stops as the corpus does on Python 3.8: with a TypeError."""

    def __getattr__(self, name):
        raise TypeError("'type' object is not subscriptable")


@pytest.mark.parametrize(
    ("corpus", "words"),
    [
        (None, "ModuleNotFoundError"),
        (CorpusThatDoesNotRun("corpus"), "TypeError: 'type' object"),
    ],
)
def test_a_corpus_that_does_not_import_is_named(monkeypatch, corpus, words):
    package = _shared.__name__.split(".", maxsplit=1)[0]
    monkeypatch.setitem(sys.modules, f"{package}.corpus", corpus)
    with pytest.raises(ImportError, match=f"metrics of scikitplot.corpus.*{words}"):
        draw_at_k()
    assert plt.get_fignums() == []


# --- the forms of the input, options and names --------------------------------


def test_lists_arrays_and_mappings_give_the_same_values():
    in_order = {name: list(run.values()) for name, run in FOUND.items()}
    arrays = {name: np.array(run) for name, run in in_order.items()}
    expected = values()
    for found in (in_order, arrays):
        got = values(list(RELEVANT.values()), found)
        for name in FOUND:
            np.testing.assert_array_equal(got[name], expected[name])


def test_graded_relevance_and_its_options_reach_the_metrics():
    relevant, found = {"q": {"a": 3, "b": 1}}, {"new": {"q": ["b", "x", "a"]}}
    for metric, options in (
        ("ndcg", {"gain": "linear"}),
        ("ndcg", {"gain": "exponential"}),
        ("recall", {"relevance_threshold": 2}),
        ("recall", {"relevance_threshold": 1}),
    ):
        got = values(relevant, found, metric=metric, **options)["new"][0]
        names = [f"{metric}@{k}" for k in (1, 2, 3)]
        expected = ranking_metrics(relevant, found["new"], metrics=names, **options)
        np.testing.assert_allclose(got, list(expected.values()))
    assert values(relevant, found, relevance_threshold=2)["new"][0].tolist() == [0, 0, 1]


def test_depth_counts_an_id_once():
    assert _shared.depth({"q1": ["a", "a", "b"], "q2": []}) == 2
    assert _shared.depth([[], []]) == 0


@pytest.mark.parametrize(
    ("name", "text"), [("a $5 b$", r"a \$5 b\$"), ("_new", " _new"), (7, "7")]
)
def test_a_name_is_drawn_as_it_is(name, text):
    assert _shared.text_of(name) == text


@both
def test_an_underscore_and_a_dollar_do_not_break_the_plot(draw):
    found = {"_a$x_$": FOUND["old"], "$^$": FOUND["new"]}
    options = {} if draw is draw_at_k else {"system": "$^$", "baseline": "_a$x_$"}
    ax = draw(found=found, **options)
    ax.figure.canvas.draw()
    texts = " ".join(text.get_text() for text in ax.get_legend().get_texts())
    assert r"_a\$x_\$" in texts
    assert r"\$^\$" in texts


@both
def test_the_axes_of_the_caller_are_used(draw):
    figure, axes = plt.subplots(1, 2)
    assert draw(ax=axes[1]) is axes[1]
    assert not axes[0].lines
    assert plt.get_fignums() == [figure.number]


@both
def test_text_options(draw):
    ax = draw(title="My title", show_labels=False, figsize=(5, 4))
    assert ax.get_title() == "My title"
    assert ax.get_legend() is None
    assert ax.figure.get_size_inches().tolist() == [5, 4]


@both
def test_the_plot_can_be_saved(draw, tmp_path):
    draw(save_fig=True, save_fig_filename=str(tmp_path / "plot.png"))
    assert (tmp_path / "plot.png").stat().st_size > 0


def test_a_system_has_the_same_colour_in_both_plots():
    lines = draw_at_k(cmap="plasma").lines
    colours = [plt.get_cmap("plasma")(place) for place in (0.0, 0.5)]
    assert [line.get_color() for line in lines] == colours
    bars = draw_difference(cmap="plasma").collections
    # In the second plot the system comes first, whatever its place in y_pred.
    np.testing.assert_allclose(bars[0].get_facecolor()[0], lines[1].get_color())
    np.testing.assert_allclose(bars[1].get_facecolor()[0], lines[0].get_color())
