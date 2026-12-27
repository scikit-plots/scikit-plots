# scikitplot/api/metrics/_retrieval/_at_k.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""A retrieval metric over the number of results, for several systems."""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib as mpl
import numpy as np

from ...._docstrings import _docstring
from ....utils._matplotlib import save_plot_decorator
from . import _shared

__all__ = [
    "plot_retrieval_at_k",
]

#: One marker for each system, so that the colour is not the only sign.
_MARKERS = "osD^vPX*"

#: How many numbers are drawn at once for a band (40 MB).
_DRAWN_AT_ONCE = 5_000_000


def _check_k_values(k_values: Any) -> list[int]:
    """
    Return the cutoffs in increasing order, 1 to 10 for ``None``.

    Raises
    ------
    TypeError
        If they are not a list of whole numbers.
    ValueError
        If there is none, one is below 1, or one is there twice.
    """
    if k_values is None:
        return list(range(1, 11))
    if isinstance(k_values, (str, bytes, Mapping)) or not isinstance(
        k_values, Iterable
    ):
        raise TypeError(
            "k_values must be a list of cutoffs such as [1, 5, 10], got "
            f"{type(k_values).__name__}"
        )
    cutoffs = [_shared.check_count(k, "a k in k_values", least=1) for k in k_values]
    if not cutoffs:
        raise ValueError("k_values has no cutoff")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError(f"k_values has a cutoff twice: {cutoffs}")
    return sorted(cutoffs)


def _check_ci(ci: Any) -> float | None:
    """
    Return the level of the band, or ``None`` for no band.

    Raises
    ------
    TypeError
        If it is not a number.
    ValueError
        If it is not between 0 and 1.
    """
    if ci is None:
        return None
    if isinstance(ci, bool) or not isinstance(ci, numbers.Real):
        raise TypeError(f"ci must be a number or None, got {type(ci).__name__}")
    if not 0 < ci < 1:
        raise ValueError(f"ci must be between 0 and 1, such as 0.95, got {ci}")
    return float(ci)


def _band(values: np.ndarray, ci: float, n_boot: int, seed: int) -> np.ndarray:
    """
    Return the lower and the upper end of the band for each cutoff.

    Parameters
    ----------
    values : numpy.ndarray of shape (n_queries, n_cutoffs)
        The metric for each query, without NaN.
    ci : float
        Level of the interval.
    n_boot : int
        How often the queries are drawn again.
    seed : int
        Seed of the draws.

    Returns
    -------
    numpy.ndarray of shape (2, n_cutoffs)

    Notes
    -----
    **Developer notes.** Percentile bootstrap over queries. How often each query
    is drawn is a multinomial count, so one matrix product gives the means of
    all cutoffs. The draws depend on the seed and on the number of queries
    alone: every system gets the same ones, and so does a run in parts. The
    means can differ in the last digit then, because the matrix product rounds
    by the size of its parts and by the processor.
    """
    size = len(values)
    generator = np.random.default_rng(seed)
    chances = np.full(size, 1 / size)
    part = max(1, _DRAWN_AT_ONCE // size)
    means = []
    for start in range(0, n_boot, part):
        counts = generator.multinomial(size, chances, size=min(part, n_boot - start))
        means.append(counts @ values / size)
    return np.quantile(np.concatenate(means), [(1 - ci) / 2, (1 + ci) / 2], axis=0)


@save_plot_decorator
@_docstring.interpd
def plot_retrieval_at_k(
    y_true: Any,
    y_pred: Mapping[Any, Any],
    *,
    metric: str = "recall",
    k_values: Iterable[int] | None = None,
    ci: float | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    relevance_threshold: float = 1,
    gain: str = "linear",
    duplicates: str = "raise",
    zero_division: Any = "warn",
    ## plotting params
    title: str = "Retrieval Quality at k",
    title_fontsize: Any = "large",
    text_fontsize: Any = "medium",
    cmap: Any = None,
    show_labels: bool = True,
    digits: int = 3,
    ## additional params
    **kwargs: Any,
) -> mpl.axes.Axes:
    """
    Plot a retrieval metric over the number of results, one line for each system.

    The plot answers two questions about search systems: from which `k` on more
    results do not help any more, and which system is better at the `k` that
    you use.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    %(_retrieval_systems_doc)s

    metric : {'recall', 'precision', 'ndcg', 'mrr', 'hit_rate', 'map'}, optional, \
default='recall'
        What is drawn.

    k_values : iterable of int, optional, default=None
        The cutoffs. If None, 1 to 10.

    ci : float, optional, default=None
        Level of a confidence band, such as 0.95. If None, no band is drawn.
        With a single cutoff the band is a broad line.

    n_boot : int, optional, default=1000
        How often the queries are drawn again for the band.

    seed : int, optional, default=0
        Seed of these draws. The same seed gives the same band.

    %(_retrieval_metric_options_doc)s

    title : str, optional, default='Retrieval Quality at k'
        Title of the generated plot.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    cmap : None, str or matplotlib.colors.Colormap, optional, default=None
        Colormap used for plotting.
        See Matplotlib Colormap documentation for available choices.

        - https://matplotlib.org/stable/users/explain/colors/index.html
        - plt.get_cmap()  # None == 'viridis'

    show_labels : bool, optional, default=True
        Whether to display the legend.

    digits : int, optional, default=3
        Number of digits of the values in the legend.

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
    plot_retrieval_difference : Two systems, query by query.
    scikitplot.corpus.ranking_metrics : The same values as numbers.
    scikitplot.corpus.evaluate_retrieval : Run a system and measure it.

    Notes
    -----
    **User notes.** A line is dotted where the system has no more results: its
    longest ranking is shorter than `k` there. More results could have made it
    better, so do not compare it with a longer line at that point.

    The band shows how much the mean could change with other queries of the
    same kind. Two bands that overlap do not say that two systems are equally
    good, because both answer the same queries. Use
    :func:`~scikitplot.api.metrics.plot_retrieval_difference` for that.

    For a large range give a few cutoffs, not all: ``k_values=[1, 2, 5, 10, 20,
    50, 100]``, and call ``ax.set_xscale("log")`` on the result. The time grows
    with the sum of the cutoffs.

    **Developer notes.** The values are those of
    :func:`~scikitplot.corpus.ranking_metrics`. The band is a percentile
    bootstrap over queries [1]_.

    References
    ----------
    .. [1] Sakai, T. (2006). "Evaluating evaluation metrics based on the
       bootstrap". Proceedings of the 29th Annual International ACM SIGIR
       Conference, 525-532.

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: Recall at k of two search systems

      >>> import numpy as np
      >>> import scikitplot as skplt
      >>> rng = np.random.default_rng(0)
      >>> relevant = {f"q{i}": list(rng.choice(30, 3, replace=False)) for i in range(40)}
      >>> def search(query, skill):
      ...     score = rng.normal(size=30)
      ...     score[relevant[query]] += skill
      ...     return list(np.argsort(-score)[:10])
      >>> found = {
      ...     "keywords": {query: search(query, 1.0) for query in relevant},
      ...     "keywords and vectors": {query: search(query, 2.0) for query in relevant},
      ... }
      >>> ax = skplt.metrics.plot_retrieval_at_k(relevant, found, metric="recall", ci=0.95)

    """
    _shared.check_options(kwargs)
    _shared.check_metric(metric)
    cutoffs = _check_k_values(k_values)
    level = _check_ci(ci)
    _shared.check_count(n_boot, "n_boot", least=1)
    _shared.check_count(seed, "seed", least=0)
    _shared.check_count(digits, "digits", least=0)
    systems = _shared.check_systems(y_pred)
    values = _shared.query_values(
        y_true,
        systems,
        metric=metric,
        k_values=cutoffs,
        relevance_threshold=relevance_threshold,
        gain=gain,
        duplicates=duplicates,
        zero_division=zero_division,
        stacklevel=4,
    )

    label = _shared.METRIC_LABELS[metric]
    # Every system has a value for the same queries: that depends on y_true alone.
    values = {name: table[~np.isnan(table[:, 0])] for name, table in values.items()}
    counted = min(len(table) for table in values.values())
    if counted == 0:
        raise ValueError(
            f"no query has a value for {metric}: none has a relevant document"
        )
    if level is not None and counted < 2:
        raise ValueError("a band needs at least 2 queries. Use ci=None")
    bands = (
        {}
        if level is None
        else {name: _band(table, level, n_boot, seed) for name, table in values.items()}
    )

    ax = _shared.make_axes(kwargs)
    some_end_early = False
    for number, (name, table) in enumerate(values.items()):
        means = table.mean(axis=0)
        inside = int(np.searchsorted(cutoffs, _shared.depth(systems[name]), "right"))
        style = {
            "color": _shared.color_of(name, systems, cmap),
            "marker": _MARKERS[number % len(_MARKERS)],
            "linewidth": 2,
        }
        ax.plot(
            cutoffs[:inside],
            means[:inside],
            label=(
                f"{_shared.text_of(name)} "
                f"({label}@{cutoffs[-1]} = {means[-1]:.{digits}f})"
            ),
            **style,
        )
        if inside < len(cutoffs):
            some_end_early = True
            first = max(inside - 1, 0)
            ax.plot(
                cutoffs[first:],
                means[first:],
                linestyle=":",
                markerfacecolor="none",
                markevery=slice(inside - first, None),
                **style,
            )
        if name in bands:
            low, high = bands[name]
            if len(cutoffs) == 1:
                # An area over a single place has no width, so nobody sees it.
                ax.vlines(
                    cutoffs, low, high, color=style["color"], alpha=0.3, linewidth=8
                )
            else:
                ax.fill_between(
                    cutoffs, low, high, color=style["color"], alpha=0.15, linewidth=0
                )
    if some_end_early:
        ax.plot(
            [], [], color="gray", linestyle=":", linewidth=2, label="no more results"
        )

    ax.set_title(title, fontsize=title_fontsize)
    ax.set_xlabel("k (number of results)", fontsize=text_fontsize)
    ax.set_ylabel(f"{label}@k", fontsize=text_fontsize)
    ax.tick_params(labelsize=text_fontsize)
    ax.set_ylim(0.0, 1.05)
    if ax.get_xscale() == "linear":
        # At least 1 tick: with 2, a single cutoff gets numbers such as 4.8.
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, min_n_ticks=1))
    ax.grid(True)
    if show_labels:
        ax.legend(
            loc="best",
            fontsize=text_fontsize,
            title=None if level is None else f"Band: {100 * level:g}% over queries",
        )
    return ax
