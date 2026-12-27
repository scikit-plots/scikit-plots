# scikitplot/api/metrics/_retrieval/_shared.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
What the retrieval plots share: their input, the values and the colours.

Notes
-----
**Developer notes.** The values come from
:func:`~scikitplot.corpus.ranking_metrics`, and only from there. A plot with a
formula of its own could show another number than ``recall_at_k`` returns.
``scikitplot.corpus`` is imported on the first call, so ``import scikitplot.api``
takes as long as before.
"""

from __future__ import annotations

import numbers
import warnings
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from ...._docstrings import _docstring
from ..._utils.validation import validate_plotting_kwargs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: The metrics that take a cutoff, and how a plot writes them.
METRIC_LABELS = {
    "recall": "Recall",
    "precision": "Precision",
    "ndcg": "nDCG",
    "mrr": "MRR",
    "hit_rate": "Hit rate",
    "map": "MAP",
}

#: The options that ``**kwargs`` of a retrieval plot may hold.
PLOT_OPTIONS = (
    "ax",
    "fig",
    "figsize",
    "nrows",
    "ncols",
    "plot_style",
    "show_fig",
    "save_fig",
    "save_fig_filename",
    "overwrite",
    "add_timestamp",
    "verbose",
    "ext",
    "file_path",
    "subfolder",
)

_docstring.interpd.register(
    _retrieval_systems_doc="""\
y_true : sequence or mapping
    What is relevant for each query: ``{doc_id: grade}``, or a list of the
    relevant ids (each has grade 1). Either one entry for each query in a
    list, or a mapping ``{query_id: ...}``.

y_pred : mapping
    ``{system name: rankings}``. The rankings of a system are the ids that it
    found for each query, best first, in the same form as `y_true`. One
    system alone is ``{"my system": rankings}``.\
""",
    _retrieval_metric_options_doc="""\
relevance_threshold : float, optional, default=1
    Grade from which a document counts as relevant. nDCG uses the grades
    themselves.

gain : {'linear', 'exponential'}, optional, default='linear'
    What a grade is worth in nDCG: ``grade`` or ``2 ** grade - 1``.

duplicates : {'raise', 'first'}, optional, default='raise'
    What to do with an id that is twice in a ranking: stop, or keep its best
    position.

zero_division : {'warn', 0.0, 1.0, np.nan}, optional, default='warn'
    Value of a query that has no relevant document, where the metric needs
    one. ``'warn'`` counts it as 0 and says so once, ``np.nan`` leaves the
    query out.\
""",
)


def _ranking_metrics() -> Callable[..., Any]:
    """
    Return the metric function of :mod:`scikitplot.corpus`.

    Raises
    ------
    ImportError
        If ``scikitplot.corpus`` is absent, or does not run here.
    """
    try:
        from ....corpus import ranking_metrics  # noqa: PLC0415
    except Exception as exc:
        # Python 3.8 stops with a TypeError inside corpus, not an ImportError.
        raise ImportError(
            "The retrieval plots use the metrics of scikitplot.corpus, which "
            f"cannot be imported here: {type(exc).__name__}: {exc}"
        ) from exc
    return ranking_metrics


def _refuse_iterator(value: Any, name: str) -> None:
    """Refuse *value* when it can be read only once."""
    if isinstance(value, Iterable) and iter(value) is value:
        raise TypeError(
            f"{name} can be read only once ({type(value).__name__}), but the plot "
            "reads it for every system. Make a list of it."
        )


def _rows(run: Any) -> Iterable[Any]:
    """Return the entries of the queries, for a mapping and for a list."""
    return run.values() if isinstance(run, Mapping) else run


def _check_readable_twice(run: Any, name: str) -> None:
    """Refuse iterators in *run*, which would be empty for the second system."""
    _refuse_iterator(run, name)
    if isinstance(run, Iterable) and not isinstance(run, (str, bytes)):
        for row in _rows(run):
            _refuse_iterator(row, f"An entry of {name}")


def check_metric(metric: Any) -> str:
    """
    Return *metric* when it can be drawn over a cutoff.

    Raises
    ------
    ValueError
        If it is not a key of :data:`METRIC_LABELS`.
    """
    if isinstance(metric, str) and metric in METRIC_LABELS:
        return metric
    raise ValueError(
        f"metric must be one of {tuple(METRIC_LABELS)}, got {metric!r}. "
        "The cutoff is an option of its own."
    )


def check_count(value: Any, name: str, *, least: int) -> int:
    """
    Return *value* as an ``int`` that is at least *least*.

    Raises
    ------
    TypeError
        If it is not a whole number (``bool`` included).
    ValueError
        If it is too small.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < least:
        raise ValueError(f"{name} must be at least {least}, got {value}")
    return int(value)


def check_systems(y_pred: Any) -> Mapping[Any, Any]:
    """
    Return *y_pred* when it is a mapping with one entry for each system.

    Raises
    ------
    TypeError
        If it is not a mapping.
    ValueError
        If it is empty.
    """
    if not isinstance(y_pred, Mapping):
        raise TypeError(
            "y_pred must be a mapping {system name: rankings}, got "
            f'{type(y_pred).__name__}. Write one system as {{"my system": rankings}}.'
        )
    if not y_pred:
        raise ValueError("y_pred has no system")
    return y_pred


def check_options(options: Mapping[str, Any]) -> None:
    """
    Check the options that a plot takes as ``**kwargs``.

    Raises
    ------
    TypeError
        If an option does not exist.
    ValueError
        If they ask for more than one plot.
    """
    unknown = sorted(set(options) - set(PLOT_OPTIONS))
    if unknown:
        raise TypeError(
            f"unknown option: {', '.join(unknown)}. "
            f"Besides its own, the plot takes {', '.join(PLOT_OPTIONS)}"
        )
    axes = options.get("ax")
    if axes is not None and not isinstance(axes, mpl.axes.Axes):
        raise ValueError(f"ax must be one Axes, got {type(axes).__name__}")
    if options.get("nrows", 1) != 1 or options.get("ncols", 1) != 1:
        raise ValueError(
            "this draws one plot, so nrows and ncols must be 1. For several "
            "plots make the axes first and give one of them as ax"
        )


def make_axes(options: Mapping[str, Any]) -> mpl.axes.Axes:
    """
    Return the axes to draw on, new ones when the caller gave none.

    Notes
    -----
    **Developer notes.** Called after everything is checked and computed: the
    decorator of the other plots makes the figure first, so a wrong input
    leaves an empty figure open.
    """
    return validate_plotting_kwargs(**options)[1]


def query_values(
    y_true: Any,
    y_pred: Mapping[Any, Any],
    *,
    metric: str,
    k_values: Sequence[int],
    relevance_threshold: Any,
    gain: Any,
    duplicates: Any,
    zero_division: Any,
    stacklevel: int,
) -> dict[Any, np.ndarray]:
    """
    Return the metric of each system for each query and each cutoff.

    Parameters
    ----------
    y_true : sequence or mapping
        What is relevant for each query.
    y_pred : mapping
        ``{system name: rankings}``, already checked.
    metric : str
        A key of :data:`METRIC_LABELS`.
    k_values : sequence of int
        The cutoffs.
    relevance_threshold, gain, duplicates, zero_division : object
        As in :func:`~scikitplot.corpus.ranking_metrics`, which checks them.
    stacklevel : int
        Frames from here to the call of the user, for the warning.

    Returns
    -------
    dict
        For each system an array with a row for each query, in the order of
        `y_true`, and a column for each cutoff. NaN only with
        ``zero_division=np.nan``.

    Raises
    ------
    TypeError, ValueError
        If an input is wrong. The message names the system and the query.
    ImportError
        If ``scikitplot.corpus`` cannot be imported.

    Notes
    -----
    **Developer notes.** ``ranking_metrics`` warns once for each cutoff, and it
    is called once for each system: 3 systems and 10 cutoffs would give 30
    warnings about the same queries. So it gets NaN here, and this function
    warns once. If a query has no value, that depends on `y_true` alone, so
    the number is the same for every system and every cutoff.
    """
    ranking_metrics = _ranking_metrics()
    _check_readable_twice(y_true, "y_true")
    warn = isinstance(zero_division, str) and zero_division == "warn"
    names = [f"{metric}@{k}" for k in k_values]
    values = {}
    undefined = 0
    for system, run in y_pred.items():
        _check_readable_twice(run, f"y_pred[{system!r}]")
        try:
            columns = ranking_metrics(
                y_true,
                run,
                metrics=names,
                relevance_threshold=relevance_threshold,
                duplicates=duplicates,
                zero_division=np.nan if warn else zero_division,
                gain=gain,
                average=None,
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"y_pred[{system!r}]: {exc}") from exc
        table = np.column_stack(list(columns.values()))
        if warn:
            undefined = int(np.isnan(table).any(axis=1).sum())
            table = np.nan_to_num(table, nan=0.0)
        values[system] = table
    if undefined:
        from ....corpus import UndefinedMetricWarning  # noqa: PLC0415

        warnings.warn(
            f"{metric} is undefined for {undefined} of {len(table)} queries (no "
            "relevant document), which count as 0. Set zero_division to choose "
            "the value, or np.nan to leave them out.",
            UndefinedMetricWarning,
            stacklevel=stacklevel,
        )
    return values


def depth(run: Any) -> int:
    """
    Return the length of the longest ranking of a system.

    Notes
    -----
    **Developer notes.** An id that is twice in a ranking counts once, as in
    the metrics. Call it after :func:`query_values`, which checks the ids.
    """
    return max(len(set(row)) for row in _rows(run))


def text_of(name: Any) -> str:
    """
    Return *name* as text that Matplotlib draws as it is.

    Notes
    -----
    **Developer notes.** Matplotlib takes the text between two dollar signs for
    a formula, and leaves a label that begins with an underscore out of the
    legend.
    """
    text = str(name).replace("$", r"\$")
    return f" {text}" if text.startswith("_") else text


def color_of(system: Any, y_pred: Mapping[Any, Any], cmap: Any) -> Any:
    """
    Return the colour of a system.

    Notes
    -----
    **Developer notes.** It depends on the place of the system in `y_pred`, so
    both plots draw a system in the same colour.
    """
    return plt.get_cmap(cmap)(list(y_pred).index(system) / len(y_pred))
