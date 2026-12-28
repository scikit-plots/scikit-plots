# scikitplot/api/metrics/tests/test__critical_difference.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The diagram of mean ranks: read back what is drawn, and compare it with the test."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from ....stats import friedman_posthoc_test
from .. import _critical_difference as cd
from .._critical_difference import plot_critical_difference

NAMES = [
    "gradient boosting",
    "random forest",
    "extra trees",
    "neural network",
    "SVM",
    "logistic regression",
    "nearest neighbours",
    "naive Bayes",
]


@pytest.fixture(autouse=True)
def no_figure_stays_open():
    yield
    plt.close("all")


def table_of(n_models, seed=0, step=0.12, n_datasets=24):
    rng = np.random.default_rng(seed)
    skill = step * rng.permutation(n_models)
    return rng.normal(size=(n_datasets, n_models)) * 0.8 + skill


def eight_models():
    """Random forest and neural network have the same mean rank."""
    rng = np.random.default_rng(2)
    skill = [0.0, -0.02, -0.025, -0.03, -0.035, -0.06, -0.065, -0.12]
    noise = [0.012, 0.012, 0.012, 0.05, 0.03, 0.02, 0.03, 0.04]
    scores = 0.86 + rng.normal(scale=0.06, size=(20, 1)) + skill
    return np.clip(scores + rng.normal(size=(20, 8)) * noise, 0.4, 0.999).round(3)


def read(ax):
    """Return what a reader sees: {name: (mean rank, place of its line)}, and the bars.

    A bar is (the names with a ring, the names whose line passes a gap).
    """
    text_at = {round(text.get_position()[1], 6): [] for text in ax.texts}
    for text in ax.texts:
        text_at[round(text.get_position()[1], 6)].append(text)
    models = {}
    for line in ax.lines:
        if len(line.get_xdata()) == 4 and line.get_color() == "gray":
            (rank, place, _, end), row = line.get_xdata(), line.get_ydata()[-1]
            near = min(text_at[round(row, 6)], key=lambda t: abs(t.get_position()[0] - end))
            models[near.get_text()] = (rank, place)
    names = {}
    for label, seen in models.items():
        number, name = (
            label.split("  ") if label[0].isdigit() else reversed(label.split("  "))
        )
        assert float(number) == pytest.approx(seen[0], abs=0.0051)
        names[name] = seen
    bars = []
    lines = list(ax.lines)
    for bar, rings in zip(lines, lines[1:]):
        if bar.get_linewidth() != 4:
            continue
        members = {
            name
            for name, (_, place) in names.items()
            if np.isclose(rings.get_xdata(), place, atol=1e-9).any()
        }
        assert len(members) == len(rings.get_xdata())
        across = np.asarray(bar.get_xdata())
        breaks = np.flatnonzero(np.isnan(across))
        passed = {
            name
            for name, (_, place) in names.items()
            if any(across[i - 1] < place < across[i + 1] for i in breaks)
        }
        inside = {n for n, (_, x) in names.items() if across[0] <= x <= across[-1]}
        assert inside == members | passed
        assert not members & passed
        bars.append((members, passed))
    return names, bars


def boxes_of(ax):
    """Return the boxes of the texts, and the corners of the lines, in pixels."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    texts = [text.get_window_extent(renderer) for text in [*ax.texts, ax.title]]
    lines = [line.get_transform().transform(line.get_xydata()) for line in ax.lines]
    return texts, lines


def crosses(box, corners):
    """Say whether a line of level and upright pieces, or a short slope, meets a box."""
    for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
        if np.isnan([x0, y0, x1, y1]).any():
            continue
        steps = np.linspace(0, 1, 400)[:, None]
        points = [x0, y0] + steps * np.array([x1 - x0, y1 - y0])
        inside = (points > [box.x0, box.y0]) & (points < [box.x1, box.y1])
        if inside.all(axis=1).any():
            return True
    return False


# --- the truth of the bars ---------------------------------------------------------


@pytest.mark.parametrize("posthoc", ["wilcoxon", "nemenyi"])
@pytest.mark.parametrize("n_models", [3, 8, 15])
def test_joined_means_not_different(n_models, posthoc):
    passed_by = 0
    for seed in range(6):
        scores = table_of(n_models, seed)
        result = friedman_posthoc_test(scores, posthoc=posthoc)
        names, bars = read(plot_critical_difference(scores, posthoc=posthoc))
        assert len(names) == n_models
        joined = {
            frozenset(pair) for members, _ in bars for pair in combinations(members, 2)
        }
        expected = {
            frozenset((f"model {i}", f"model {j}"))
            for i, j in combinations(range(n_models), 2)
            if not result.different[i, j]
        }
        assert joined == expected
        for index, rank in enumerate(result.mean_ranks):
            assert names[f"model {index}"][0] == rank
        passed_by += sum(bool(passed) for _, passed in bars)
        plt.close("all")
    if posthoc == "nemenyi":
        assert passed_by == 0
    elif n_models == 15:
        assert passed_by


def test_models_with_the_same_mean_rank_can_be_told_apart():
    names, bars = read(plot_critical_difference(eight_models(), names=NAMES))
    forest, network = names["random forest"], names["neural network"]
    assert forest[0] == network[0]
    assert forest[1] < network[1]
    # Boosting is different from the forest, and not from the network.
    assert ({"gradient boosting", "neural network"}, {"random forest"}) in bars


def test_the_best_model_is_on_the_left():
    names, _ = read(plot_critical_difference(eight_models(), names=NAMES))
    assert min(names, key=lambda name: names[name][1]) == "gradient boosting"
    names, _ = read(
        plot_critical_difference(eight_models(), names=NAMES, higher_is_better=False)
    )
    assert min(names, key=lambda name: names[name][1]) == "naive Bayes"


def test_only_nemenyi_has_a_critical_difference():
    scores = eight_models()
    expected = friedman_posthoc_test(scores, posthoc="nemenyi").critical_difference
    ax = plot_critical_difference(scores, posthoc="nemenyi", digits=3)
    scales = [line for line in ax.lines if line.get_marker() == "|"]
    assert [np.ptp(line.get_xdata()) for line in scales] == pytest.approx([expected])
    assert f"critical difference {expected:.3f}" in [t.get_text() for t in ax.texts]
    ax = plot_critical_difference(scores)
    assert not [line for line in ax.lines if line.get_marker() == "|"]
    assert not [t for t in ax.texts if "critical difference" in t.get_text()]


# --- what the diagram says --------------------------------------------------------------


def facts_of(ax):
    return ax.texts[-1].get_text()


def test_the_test_the_data_sets_and_alpha_always_stand_in_the_plot():
    scores = eight_models()
    facts = facts_of(plot_critical_difference(scores, alpha=0.01, title=""))
    assert facts == (
        "Wilcoxon signed-rank test for each pair, Holm's correction\n"
        "20 data sets, alpha = 0.01, Friedman test: p < 0.001"
    )
    scores[4, 2] = np.nan
    ax = plot_critical_difference(scores, posthoc="nemenyi", missing="drop", title="Mine")
    assert facts_of(ax).startswith("Nemenyi test on the mean ranks\n19 of 20 data sets")
    assert ax.get_title() == "Mine"


def test_the_plot_says_when_nothing_was_found():
    scores = np.random.default_rng(1).normal(size=(20, 4))
    pvalue = friedman_posthoc_test(scores).pvalue
    assert pvalue > 0.05
    ax = plot_critical_difference(scores)
    assert facts_of(ax).endswith(f"p = {pvalue:.3g}, no difference found")
    assert [len(members) for members, _ in read(ax)[1]] == [4]


def test_the_plot_says_when_no_pair_was_found():
    scores = np.random.default_rng(15).normal(size=(20, 4))
    pvalue = friedman_posthoc_test(scores).pvalue
    assert pvalue <= 0.05
    ax = plot_critical_difference(scores)
    end = f"p = {pvalue:.3g}, but no pair is shown to be different"
    assert facts_of(ax).endswith(end)
    assert [len(members) for members, _ in read(ax)[1]] == [4]


# --- names and room ---------------------------------------------------------------------------


@pytest.mark.parametrize("posthoc", ["wilcoxon", "nemenyi"])
@pytest.mark.parametrize("n_models", [3, 8, 15, 30, cd._MOST_MODELS])
@pytest.mark.parametrize("length", [1, 45])
def test_each_name_can_be_read(n_models, posthoc, length):
    names = [f"{index} {'model' * length}"[: max(length, 2)] for index in range(n_models)]
    ax = plot_critical_difference(table_of(n_models), names=names, posthoc=posthoc)
    texts, lines = boxes_of(ax)
    figure = ax.figure.bbox
    for box in texts:
        assert box.x0 >= figure.x0
        assert box.x1 <= figure.x1
        assert box.y0 >= figure.y0
        assert box.y1 <= figure.y1
        assert not any(crosses(box, line) for line in lines)
    for one, other in combinations(texts, 2):
        assert not one.overlaps(other)


def test_each_name_can_be_read_in_given_axes():
    _, axes = plt.subplots(1, 2, figsize=(17, 5))
    for ax, posthoc in zip(axes, ("wilcoxon", "nemenyi")):
        drawn = plot_critical_difference(
            eight_models(), names=NAMES, posthoc=posthoc, ax=ax
        )
        assert drawn is ax
    for ax in axes:
        texts, lines = boxes_of(ax)
        assert not any(crosses(box, line) for box in texts for line in lines)
        assert not any(one.overlaps(other) for one, other in combinations(texts, 2))
    assert len(plt.get_fignums()) == 1


def test_a_given_size_is_kept():
    ax = plot_critical_difference(eight_models(), figsize=(11, 4))
    assert ax.figure.get_size_inches().tolist() == [11, 4]


def test_the_names_of_a_data_frame():
    scores = pd.DataFrame(table_of(3), columns=["a $x$ b", "two\nlines", 7])
    names, _ = read(plot_critical_difference(scores))
    assert set(names) == {r"a \$x\$ b", "two lines", "7"}
    names, _ = read(plot_critical_difference(scores, names=["A", "B", "C"]))
    assert set(names) == {"A", "B", "C"}


def test_the_colour_of_the_bars():
    ax = plot_critical_difference(eight_models(), color="crimson")
    bars = [line for line in ax.lines if line.get_linewidth() == 4]
    assert {line.get_color() for line in bars} == {"crimson"}


def test_the_text_follows_the_style():
    with plt.style.context("dark_background"):
        ax = plot_critical_difference(eight_models())
    assert ax.lines[0].get_color() == "white"


def test_the_place_of_close_lines():
    np.testing.assert_allclose(cd._apart(np.array([1, 2, 3.0]), 0.5, 1, 3), [1, 2, 3])
    # The two in the middle share the way; the ends stay inside.
    np.testing.assert_allclose(
        cd._apart(np.array([1, 2, 2, 3.0]), 0.5, 1, 3), [1, 1.75, 2.25, 3]
    )
    np.testing.assert_allclose(cd._apart(np.array([1, 1, 4.0]), 0.5, 1, 4), [1, 1.5, 4])
    np.testing.assert_allclose(cd._apart(np.array([2, 4, 4.0]), 0.5, 1, 4), [2, 3.5, 4])
    # No room for the gap: evenly over all there is.
    np.testing.assert_allclose(cd._apart(np.array([2, 2, 2.0]), 9, 1, 3), [1, 2, 3])


def test_bars_share_a_row_only_with_room_between():
    places = np.arange(6.0)
    assert cd._rows_of_bars([[0, 2], [1, 3], [3, 5]], places, 1.0) == [0, 1, 0]
    assert cd._rows_of_bars([[0, 2], [2, 4], [3, 5]], places, 1.0) == [0, 1, 0]
    assert cd._rows_of_bars([[0, 2], [3, 5]], places, 1.5) == [0, 1]
    assert cd._rows_of_bars([], places, 1.0) == []


# --- mistakes of the caller ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scores", "options", "error", "message"),
    [
        (table_of(4)[:5], {}, ValueError, "too few for 4 models"),
        (table_of(4)[:, :2], {}, ValueError, "At least three models"),
        (table_of(4), {"names": ["a", "b"]}, ValueError, "2 entries for 4 models"),
        (table_of(4), {"posthoc": "tukey"}, ValueError, "posthoc must be one of"),
        (table_of(4), {"digits": -1}, ValueError, "digits"),
        (table_of(4), {"higher_is_beter": False}, TypeError, "higher_is_beter"),
    ],
)
def test_a_mistake_makes_no_figure(scores, options, error, message):
    with pytest.raises(error, match=message):
        plot_critical_difference(scores, **options)
    assert plt.get_fignums() == []


def test_too_many_models_are_refused_before_anything_is_calculated(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("the test was run")

    monkeypatch.setattr(cd, "friedman_posthoc_test", never)
    scores = table_of(cd._MOST_MODELS + 1)
    for given in (scores, scores.tolist(), pd.DataFrame(scores)):
        with pytest.raises(ValueError, match=r"^51 models .* at most 50\."):
            plot_critical_difference(given)
    assert plt.get_fignums() == []


def test_the_name_is_public():
    import scikitplot as skplt

    assert skplt.metrics.plot_critical_difference is plot_critical_difference
    assert "plot_critical_difference" in skplt.api.__all__
