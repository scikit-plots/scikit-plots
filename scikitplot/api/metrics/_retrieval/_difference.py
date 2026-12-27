# scikitplot/api/metrics/_retrieval/_difference.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The difference between two retrieval systems, query by query."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ...._docstrings import _docstring
from ....utils._matplotlib import save_plot_decorator
from . import _shared

if TYPE_CHECKING:
    import matplotlib as mpl

__all__ = [
    "plot_retrieval_difference",
]

#: A query is drawn with at most so many characters: its id can be its text.
_LONGEST_NAME = 30

#: With more queries than this the bars touch: a gap would be thinner than a pixel.
_WITH_GAPS = 100


def _bars(
    ax: mpl.axes.Axes,
    places: np.ndarray,
    heights: np.ndarray,
    half: float,
    **style: Any,
) -> mpl.collections.PolyCollection:
    """
    Draw bars as one shape, and return it.

    Notes
    -----
    **Developer notes.** *half* is half the width of a bar. ``ax.bar`` makes one
    object for each bar: 10,000 queries take 4.6 s, and 0.04 s as one shape.
    Matplotlib moves the edges of such a shape to whole pixels. With 600 queries
    a bar is about one pixel wide, and some bars were gone: ``snap=False``.
    """
    return ax.fill_between(
        np.repeat(places, 4) + np.tile([-half, -half, half, half], len(places)),
        np.repeat(heights, 4) * np.tile([0, 1, 1, 0], len(places)),
        linewidth=0,
        snap=False,
        **style,
    )


def _short(name: Any) -> str:
    """Return the id of a query, cut when it is long."""
    text = " ".join(str(name).split())
    if len(text) <= _LONGEST_NAME:
        return text
    return f"{text[: _LONGEST_NAME - 3].rstrip()}..."


@save_plot_decorator
@_docstring.interpd
def plot_retrieval_difference(
    y_true: Any,
    y_pred: Mapping[Any, Any],
    *,
    system: Any,
    baseline: Any,
    metric: str = "ndcg",
    k: int = 10,
    n_worst: int = 3,
    relevance_threshold: float = 1,
    gain: str = "linear",
    duplicates: str = "raise",
    zero_division: Any = "warn",
    ## plotting params
    title: str = "Retrieval Difference by Query",
    title_fontsize: Any = "large",
    text_fontsize: Any = "medium",
    cmap: Any = None,
    show_labels: bool = True,
    digits: int = 3,
    ## additional params
    **kwargs: Any,
) -> mpl.axes.Axes:
    """
    Plot how much better or worse a system is than another, query by query.

    A mean can go up while some queries get much worse. This plot shows one bar
    for each query, sorted, and names the queries that lost most.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    %(_retrieval_systems_doc)s

    system : object
        Name of a system in `y_pred`. A bar goes up where it is better.

    baseline : object
        Name of the system in `y_pred` that it is compared with.

    metric : {'recall', 'precision', 'ndcg', 'mrr', 'hit_rate', 'map'}, optional, \
default='ndcg'
        What is compared.

    k : int, optional, default=10
        The cutoff.

    n_worst : int, optional, default=3
        How many of the queries where `system` lost most are named. 0 names
        none.

    %(_retrieval_metric_options_doc)s

    title : str, optional, default='Retrieval Difference by Query'
        Title of the generated plot.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    cmap : None, str or matplotlib.colors.Colormap, optional, default=None
        Colormap used for plotting. A system has the same colour as in
        :func:`~scikitplot.api.metrics.plot_retrieval_at_k`.

    show_labels : bool, optional, default=True
        Whether to display the legend.

    digits : int, optional, default=3
        Number of digits of the values in the plot.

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
        If an input is wrong. No figure is made then.
    ImportError
        If :mod:`scikitplot.corpus`, which has the metrics, cannot be imported.

    See Also
    --------
    plot_retrieval_at_k : A metric over the number of results.
    scikitplot.corpus.RetrievalEvaluation.compare : The same comparison as
        numbers, with a p-value.

    Notes
    -----
    **User notes.** The dashed line is the mean of the bars, which is the
    difference of the two means. A query is called by its key when `y_true` is a
    mapping, else by its position, beginning with 0.

    **Developer notes.** The values are those of
    :func:`~scikitplot.corpus.ranking_metrics`. Better, worse and same are counted
    as in :meth:`~scikitplot.corpus.RetrievalEvaluation.compare`.

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: Difference in nDCG between two search systems for each query

      >>> import numpy as np
      >>> import scikitplot as skplt
      >>> rng = np.random.default_rng(0)
      >>> relevant = {f"q{i}": list(rng.choice(30, 3, replace=False)) for i in range(40)}
      >>> def search(query, skill):
      ...     score = rng.normal(size=30)
      ...     score[relevant[query]] += skill
      ...     return list(np.argsort(-score)[:10])
      >>> found = {
      ...     "old": {query: search(query, 1.0) for query in relevant},
      ...     "new": {query: search(query, 2.0) for query in relevant},
      ... }
      >>> ax = skplt.metrics.plot_retrieval_difference(
      ...     relevant, found, system="new", baseline="old"
      ... )

    """
    _shared.check_options(kwargs)
    _shared.check_metric(metric)
    cutoff = _shared.check_count(k, "k", least=1)
    _shared.check_count(n_worst, "n_worst", least=0)
    _shared.check_count(digits, "digits", least=0)
    systems = _shared.check_systems(y_pred)
    for option, name in (("system", system), ("baseline", baseline)):
        if name not in systems:
            raise ValueError(
                f"{option}={name!r} is not in y_pred, which has {list(systems)}"
            )
    if system == baseline:
        raise ValueError(f"system and baseline are both {system!r}")
    values = _shared.query_values(
        y_true,
        {name: systems[name] for name in (system, baseline)},
        metric=metric,
        k_values=[cutoff],
        relevance_threshold=relevance_threshold,
        gain=gain,
        duplicates=duplicates,
        zero_division=zero_division,
        stacklevel=4,
    )

    difference = (values[system] - values[baseline])[:, 0]
    counted = ~np.isnan(difference)
    if not counted.any():
        raise ValueError(
            f"no query has a value for {metric}: none has a relevant document"
        )
    names = list(y_true) if isinstance(y_true, Mapping) else range(len(difference))
    names = [name for name, keep in zip(names, counted) if keep]
    difference = difference[counted]
    order = np.argsort(-difference, kind="stable")
    heights = difference[order]
    places = np.arange(len(heights))

    ax = _shared.make_axes(kwargs)
    # Listed here, because the order in the legend depends on the Matplotlib.
    signs = [
        _bars(
            ax,
            places[side],
            heights[side],
            0.4 if len(heights) <= _WITH_GAPS else 0.5,
            color=_shared.color_of(name, systems, cmap),
            label=f"{_shared.text_of(name)} better: {int(side.sum())}",
        )
        for name, side in ((system, heights > 0), (baseline, heights < 0))
    ]
    signs += ax.plot([], [], " ", label=f"same: {int((heights == 0).sum())}")
    mean = difference.mean()
    ax.axhline(0, color="black", linewidth=0.8)
    signs.append(
        ax.axhline(
            mean,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"mean: {mean:+.{digits}f}",
        )
    )
    worst = [
        place
        for place in np.argsort(difference, kind="stable")[:n_worst]
        if difference[place] < 0
    ]
    if worst:
        lines = [f"{_short(names[p])} ({difference[p]:+.{digits}f})" for p in worst]
        ax.text(
            0.02,
            0.03,
            "\n".join([f"{system} lost most:", *lines]).replace("$", r"\$"),
            transform=ax.transAxes,
            fontsize=text_fontsize,
            verticalalignment="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )

    label = _shared.METRIC_LABELS[metric]
    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel(f"{len(heights)} queries, best to worst", fontsize=text_fontsize)
    ax.set_ylabel(f"Difference in {label}@{cutoff}", fontsize=text_fontsize)
    ax.tick_params(labelsize=text_fontsize)
    ax.set_xticks([])
    ax.set_xlim(-1, len(heights))
    ax.set_axisbelow(True)
    ax.grid(True, axis="y")
    if show_labels:
        ax.legend(handles=signs, loc="upper right", fontsize=text_fontsize)
    return ax
