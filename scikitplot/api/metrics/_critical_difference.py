# scikitplot/api/metrics/_critical_difference.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The diagram that compares many models over many data sets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from ..._docstrings import _docstring
from ...stats._many_datasets import friedman_posthoc_test
from ...utils._matplotlib import save_plot_decorator
from ._retrieval import _shared

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...stats._many_datasets import FriedmanPosthocResult

__all__ = [
    "plot_critical_difference",
]

_TEST_NAMES = {
    "wilcoxon": "Wilcoxon signed-rank test for each pair, Holm's correction",
    "nemenyi": "Nemenyi test on the mean ranks",
}

# Heights are in rows, one for each name, and grow downwards from the axis at 0.
_BAR_ROWS = 0.6
_TICK = 0.2
#: Where the lines of close models have moved apart.
_APART = 0.45
#: Rows above the axis: its numbers, the scale of Nemenyi's test, the facts.
_ABOVE, _SCALE, _FACTS = 1.5, 1.0, 1.6

# Widths, and the height of a row, are in units of the font size.
_ROW_HEIGHT = 1.8
_STUB = 1.5
_GAP = 0.9
#: The axis of a figure of our own, for a few models and for each of many.
_SHORTEST_AXIS, _AXIS_PER_MODEL = 26, 2.4
#: The figure grows with each model: 200 of them gave one of 70 x 578 inches.
_MOST_MODELS = 50


def _names_of(scores: Any, names: Sequence[Any] | None, n_models: int) -> list[str]:
    """
    Return the text for each model.

    Raises
    ------
    ValueError
        If there is not one name for each model.
    """
    if names is None:
        names = getattr(scores, "columns", None)
    if names is None:
        names = [f"model {index}" for index in range(n_models)]
    names = [_shared.text_of(" ".join(str(name).split())) for name in names]
    if len(names) != n_models:
        raise ValueError(f"names has {len(names)} entries for {n_models} models")
    return names


def _width_of(text: str, font: FontProperties) -> float:
    """
    Return how wide a text is, in points.

    Notes
    -----
    **Developer notes.** ``Text.get_window_extent`` needs a renderer, and how to
    get one depends on the backend and on the Matplotlib. A path needs none.
    """
    return float(TextPath((0, 0), text, prop=font).get_extents().width)


def _apart(places: np.ndarray, gap: float, low: float, high: float) -> np.ndarray:
    """
    Move sorted places as little as possible, so that each keeps a gap to the next.

    Parameters
    ----------
    places : numpy.ndarray of float
        The places, sorted.
    gap : float
        The smallest distance. It gets smaller when there is no room for it.
    low, high : float
        No place goes below or above.

    Returns
    -------
    numpy.ndarray of float
        The new places, in the same order.

    Notes
    -----
    **Developer notes.** Without the gaps the new places only have to be sorted:
    places that are not are replaced by their mean, as in an isotonic regression.
    """
    count = len(places)
    gap = min(gap, (high - low) / (count - 1))
    steps = gap * np.arange(count)
    blocks: list[tuple[float, int]] = []
    for value in places - steps:
        mean, size = float(value), 1
        while blocks and blocks[-1][0] > mean:
            other, others = blocks.pop()
            mean = (mean * size + other * others) / (size + others)
            size += others
        blocks.append((mean, size))
    moved = np.repeat([mean for mean, _ in blocks], [size for _, size in blocks])
    return np.clip(moved, low, high - steps[-1]) + steps


def _rows_of_bars(
    groups: Sequence[Sequence[int]], places: np.ndarray, gap: float
) -> list[int]:
    """Return the row of each bar: the first one where it touches no other bar."""
    ends: list[float] = []
    rows = []
    for group in groups:
        start, stop = places[group[0]], places[group[-1]]
        free = [row for row, end in enumerate(ends) if end + gap <= start]
        row = free[0] if free else len(ends)
        ends[row : row + 1] = [stop]
        rows.append(row)
    return rows


def _facts(result: FriedmanPosthocResult) -> str:
    """Return the lines without which the diagram cannot be read."""
    data_sets = f"{result.n_datasets} data sets"
    if result.n_dropped:
        n_given = result.n_datasets + result.n_dropped
        data_sets = f"{result.n_datasets} of {n_given} data sets"
    friedman = f"p = {result.pvalue:.3g}"
    if result.pvalue < 0.001:  # noqa: PLR2004
        friedman = "p < 0.001"
    if result.pvalue > result.alpha:
        friedman += ", no difference found"
    elif not result.different.any():
        friedman += ", but no pair is shown to be different"
    return (
        f"{_TEST_NAMES[result.posthoc]}\n"
        f"{data_sets}, alpha = {result.alpha:g}, Friedman test: {friedman}"
    )


def _draw_axis(ax: mpl.axes.Axes, ranks: np.ndarray, step: int, fontsize: Any) -> None:
    """Draw the axis with a number at each *step*, and a dot for each mean rank."""
    ink = {"color": mpl.rcParams["text.color"], "zorder": 3}
    ax.plot([1, len(ranks)], [0, 0], linewidth=1.2, **ink)
    for tick in range(1, len(ranks) + 1, step):
        ax.plot([tick, tick], [-_TICK, 0], linewidth=1, **ink)
        ax.text(
            tick, -1.5 * _TICK, str(tick), ha="center", va="bottom", fontsize=fontsize
        )
    ax.plot(ranks, np.zeros(len(ranks)), "o", markersize=5, **ink)


def _draw_names(
    ax: mpl.axes.Axes,
    labels: Sequence[str],
    ranks: np.ndarray,
    places: np.ndarray,
    first_name: float,
    stub: float,
    fontsize: Any,
) -> None:
    """Draw a line from each mean rank to its name, half of them on each side."""
    n_models = len(labels)
    for index, label in enumerate(labels):
        on_left = index < (n_models + 1) // 2
        row = first_name + (index if on_left else n_models - 1 - index)
        side = -1 if on_left else 1
        end = 1 if on_left else n_models
        ax.plot(
            [ranks[index], places[index], places[index], end + side * stub / 2],
            [0, _APART, row, row],
            color="gray",
            linewidth=0.9,
            zorder=1,
        )
        ax.text(
            end + side * 0.8 * stub,
            row,
            label,
            ha="right" if on_left else "left",
            va="center",
            fontsize=fontsize,
        )


def _draw_bar(
    ax: mpl.axes.Axes,
    group: Sequence[int],
    places: np.ndarray,
    row: int,
    half: float,
    color: Any,
) -> None:
    """
    Draw the bar of a group: a ring for each member, a gap for each other model.

    *half* is half the width of a gap.
    """
    height = _APART + _BAR_ROWS * (row + 0.7)
    across = [places[group[0]]]
    for index in range(group[0] + 1, group[-1]):
        if index not in group:
            # NaN ends the line, and the next place begins it again.
            across += [places[index] - half, np.nan, places[index] + half]
    across.append(places[group[-1]])
    ax.plot(
        across,
        [height] * len(across),
        color=color,
        linewidth=4,
        solid_capstyle="butt",
        zorder=2,
    )
    ax.plot(
        places[list(group)],
        [height] * len(group),
        "o",
        markersize=5,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=1.4,
        zorder=4,
    )


@save_plot_decorator
@_docstring.interpd
def plot_critical_difference(
    scores: Any,
    *,
    names: Sequence[Any] | None = None,
    posthoc: str = "wilcoxon",
    alpha: float = 0.05,
    higher_is_better: bool = True,
    missing: str = "raise",
    ## plotting params
    title: str = "Critical Difference Diagram",
    title_fontsize: Any = "large",
    text_fontsize: Any = "medium",
    color: Any = "C0",
    digits: int = 2,
    ## additional params
    **kwargs: Any,
) -> mpl.axes.Axes:
    """
    Plot the mean ranks of models over many data sets, and which ones differ.

    The best model is on the left. A bar joins models that are not shown to be
    different.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    scores : array-like of shape (n_datasets, n_models)
        One score for each data set (row) and model (column): from 3 to 50
        models. A :class:`pandas.DataFrame` also gives the names of the models.

    names : sequence, optional, default=None
        The name of each model. ``None`` takes the names of the columns, or "model
        0", "model 1" and so on when there are none.

    posthoc : {'wilcoxon', 'nemenyi'}, optional, default='wilcoxon'
        How a pair of models is compared: with Wilcoxon's signed-rank test and
        Holm's correction, or with Nemenyi's test. Only Nemenyi's test has one
        critical difference for all pairs, and the diagram shows it as a scale.

    alpha : float, optional, default=0.05
        The level of the tests.

    higher_is_better : bool, optional, default=True
        ``False`` for errors and losses.

    missing : {'raise', 'drop'}, optional, default='raise'
        What to do with a data set that has no score for some model: stop, or
        leave the data set out.

    title : str, optional, default='Critical Difference Diagram'
        Title of the generated plot. The test, the number of data sets and `alpha`
        always stand below it.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    color : color, optional, default='C0'
        Colour of the bars.

    digits : int, optional, default=2
        Number of digits of the mean ranks.

    **kwargs : dict
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.

    Raises
    ------
    TypeError, ValueError
        If an input is wrong, if there are too few data sets for any pair to be
        different, or more models than one can read. No figure is made then.

    See Also
    --------
    scikitplot.stats.friedman_posthoc_test : The same as numbers, with the p-value
        of each pair.

    Notes
    -----
    **User notes.** "Not different" means "not shown to be different".

    A ring on a bar marks a model that belongs to it. Where the line of a model
    goes through a gap in a bar, the model is different from some model of that
    bar. Two models are joined by a bar exactly when they are not shown to be
    different.

    The dots on the axis are the mean ranks. Below them, the lines of models that
    are close are moved apart, so that each bar can be read.

    Without `ax`, `fig` and `figsize` the figure is as large as the names need. In
    axes of your own, make them wide enough for long names.

    **Developer notes.** The numbers are those of
    :func:`~scikitplot.stats.friedman_posthoc_test`; nothing is calculated here.

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: Mean ranks of six models over 20 data sets, with bars that join models
        that are not shown to be different

      >>> import numpy as np
      >>> import scikitplot as skplt
      >>> rng = np.random.default_rng(0)
      >>> names = ["boosting", "forest", "network", "linear", "neighbours", "bayes"]
      >>> skill = np.array([0.90, 0.89, 0.885, 0.86, 0.85, 0.80])
      >>> difficulty = rng.normal(scale=0.05, size=(20, 1))
      >>> auc = skill + difficulty + rng.normal(scale=0.02, size=(20, 6))
      >>> ax = skplt.metrics.plot_critical_difference(auc, names=names)

    """
    _shared.check_options(kwargs)
    _shared.check_count(digits, "digits", least=0)
    # Before the test: with hundreds of models that one takes long, too.
    shape = np.shape(scores)
    if len(shape) == 2 and shape[1] > _MOST_MODELS:  # noqa: PLR2004
        raise ValueError(
            f"{shape[1]} models (columns) are too many to be read in one diagram: it "
            f"holds at most {_MOST_MODELS}. Draw fewer, or take the numbers from "
            "scikitplot.stats.friedman_posthoc_test."
        )
    result = friedman_posthoc_test(
        scores,
        posthoc=posthoc,
        alpha=alpha,
        higher_is_better=higher_is_better,
        missing=missing,
    )
    n_models = len(result.mean_ranks)
    texts = _names_of(scores, names, n_models)
    order = np.argsort(result.mean_ranks, kind="stable")
    ranks = result.mean_ranks[order]
    position = {int(model): index for index, model in enumerate(order)}
    groups = [[position[model] for model in group] for group in result.groups]
    n_left = (n_models + 1) // 2
    labels = [
        (
            f"{texts[model]}  {rank:.{digits}f}"
            if index < n_left
            else f"{rank:.{digits}f}  {texts[model]}"
        )
        for index, (model, rank) in enumerate(zip(order, ranks))
    ]

    font = FontProperties(size=text_fontsize)
    size = font.get_size_in_points()
    widths = [_width_of(label, font) for label in labels]
    left = max(widths[:n_left]) + _STUB * size
    right = max(widths[n_left:]) + _STUB * size
    facts = _facts(result)

    # The figure gets the size that the names need, unless the caller has one.
    own = all(kwargs.get(option) is None for option in ("ax", "fig", "figsize"))
    if own:
        axis = max(_SHORTEST_AXIS, _AXIS_PER_MODEL * n_models) * size
        lines = [_width_of(line, font) for line in facts.split("\n")]
        room = max(left + axis + right, *lines)
    else:
        ax = _shared.make_axes(kwargs)
        room = ax.bbox.width * 72 / ax.figure.dpi
    # The mean ranks, from 1 to n_models, take what the names leave over.
    per_point = (n_models - 1) / max(room - left - right, room / 5)

    gap = _GAP * size * per_point
    places = _apart(ranks, gap, 1, n_models)
    gap = min(gap, float(np.diff(places).min()))
    rows = _rows_of_bars(groups, places, gap)
    first_name = _APART + _BAR_ROWS * (max(rows, default=-1) + 1) + 0.9
    lowest = first_name + n_left - 0.4
    highest = -(_ABOVE + _FACTS)
    if result.critical_difference is not None:
        highest -= _SCALE
    if own:
        # tight_layout, which the decorator calls, leaves this margin on each side.
        margin = 2 * 1.08 * mpl.rcParams["font.size"]
        title_size = FontProperties(size=title_fontsize).get_size_in_points()
        height = (lowest - highest) * _ROW_HEIGHT * size + margin
        height += mpl.rcParams["axes.titlepad"]
        height += 1.4 * title_size * len(title.split("\n"))
        kwargs["figsize"] = ((room + margin) / 72, height / 72)
        ax = _shared.make_axes(kwargs)

    step = int(np.ceil(1.8 * size * per_point))
    _draw_axis(ax, ranks, step, text_fontsize)
    stub = _STUB * size * per_point
    _draw_names(ax, labels, ranks, places, first_name, stub, text_fontsize)
    for group, row in zip(groups, rows):
        _draw_bar(ax, group, places, row, 0.4 * gap, color)
    if result.critical_difference is not None:
        ink = mpl.rcParams["text.color"]
        end = 1 + result.critical_difference
        above = -(_ABOVE + _SCALE / 2)
        ax.plot([1, end], [above, above], marker="|", markersize=8, color=ink)
        text = f"critical difference {result.critical_difference:.{digits}f}"
        ax.text(end + stub / 2, above, text, va="center", fontsize=text_fontsize)
    top = {"ha": "center", "va": "top", "transform": ax.transAxes}
    ax.text(0.5, 1, facts, fontsize=text_fontsize, **top)
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlim(1 - left * per_point, n_models + right * per_point)
    ax.set_ylim(lowest, highest)
    ax.set_axis_off()
    return ax
