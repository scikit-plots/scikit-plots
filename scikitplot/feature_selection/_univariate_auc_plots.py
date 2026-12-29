# scikitplot/feature_selection/_univariate_auc_plots.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Chart of what each column alone tells about a yes/no target.

:func:`plot_univariate_auc` draws one small panel for each of the strongest
columns of a :class:`UnivariateAUCResult`: the target rate along its values.

Notes
-----
**User note.** All panels have one scale, so noise does not look as steep as a
strong column. The gray line is the rate of all rows.

**Developer note.** Matplotlib is imported inside the function, so importing the
package stays free of it. Every number and every word comes from the result: the
chart judges nothing itself.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ._drift_plots import _check_count, _cut_texts, _text
from ._types import FeatureKind
from ._univariate_auc import UnivariateAUCResult

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

__all__ = ["plot_univariate_auc"]

_SHOWN, _EMPTY, _NOTHING, _ALL = "#257de0", "#f47230", "#8a94a0", "0.45"
_WORDS = {"not_shown": "nothing shown", "too_few": "too few rows", "tiny": "tiny"}
_TELLS = ("rises", "falls")
_TITLE_LENGTH, _TICK_LENGTH = 32, 18  # a panel has no room for longer names
_TICKS = 12  # more names than this would cover each other
_GAP = 1.5  # the empty cells stand apart: they have no place among the values


def _choose(
    result: UnivariateAUCResult, features: Any, max_features: int
) -> pd.DataFrame:
    """Return the rows of the columns to draw."""
    table = result.table
    if features is None:
        return table.iloc[:max_features]
    names = [features] if isinstance(features, str) else list(dict.fromkeys(features))
    if not names:
        raise ValueError("features is empty; name a column, or leave it out")
    place = {name: i for i, name in enumerate(table["feature"])}
    for name in names:
        if name in result.left_out:
            raise ValueError(
                f"{name!r} cannot be drawn: it was left out ({result.left_out[name]})"
            )
        if name not in place:
            raise KeyError(f"result does not know the column {name!r}")
    return table.iloc[[place[name] for name in names]]


def _title(row: pd.Series) -> str:
    """Name the column, and say below it what its AUC is and what that means."""
    auc, by_buckets, word = row["auc"], row["auc_buckets"], row["direction"]
    parts = []
    if "one_value" in row["note"]:
        parts.append("one value only")
    else:
        if not np.isnan(auc):
            parts.append(f"AUC {auc:.2f}")
        needed = np.isnan(auc) or word in ("turns", "differs")
        if needed and not np.isnan(by_buckets):
            parts.append(f"by buckets {by_buckets:.2f}")
        parts.append(_WORDS.get(word, word))
    lines = [_text(row["feature"], _TITLE_LENGTH), ", ".join(parts)]
    if row["missing_direction"] in _TELLS:
        lines.append("empty cells tell")
    return "\n".join(lines)


def _tick_texts(row: pd.Series, values: pd.DataFrame) -> list[str]:
    """Return a typical value for each bucket of a long scale, else its name."""
    typical = values["typical"].to_numpy(dtype=float)
    if row["kind"] != FeatureKind.NUMERIC_CONTINUOUS.value or np.isnan(typical).any():
        return [_text(label, _TICK_LENGTH) for label in values["label"]]
    distinct = sorted(set(typical.tolist()))
    texts = dict(zip(distinct, _cut_texts(distinct)))
    return [texts[value] for value in typical]


def _has_line(row: pd.Series, values: pd.DataFrame) -> bool:
    """Only values with an order are joined, and two points are no line."""
    ordered = values["typical"].notna().all() or (
        row["kind"] == FeatureKind.CATEGORICAL_ORDINAL.value
        and "order_unknown" not in row["note"]
    )
    return bool(ordered and len(values) > 2)  # noqa: PLR2004


def _draw(
    ax: Axes, row: pd.Series, buckets: pd.DataFrame, result: UnivariateAUCResult
) -> None:
    """Draw the panel of one column."""
    missing = buckets["missing"].to_numpy(dtype=bool)
    values, empty = buckets[~missing], buckets[missing]
    places = np.arange(len(values), dtype=float)
    ax.axhline(
        result.base_rate, color=_ALL, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1
    )
    color = _NOTHING if row["direction"] in _WORDS else _SHOWN
    if _has_line(row, values):
        ax.plot(places, values["rate"], color=color, linewidth=1.5, zorder=2)
    ax.vlines(
        places, values["rate_low"], values["rate_high"], color=color, linewidth=1.2
    )
    ax.scatter(places, values["rate"], s=22, color=color, zorder=3)
    texts = _tick_texts(row, values)
    step = -(-len(places) // _TICKS)
    ticks, names = places[::step].tolist(), texts[::step]
    if len(empty):
        place = len(values) - 1 + _GAP
        tone = _EMPTY if row["missing_direction"] in _TELLS else _NOTHING
        ax.vlines(
            [place], empty["rate_low"], empty["rate_high"], color=tone, linewidth=1.2
        )
        ax.scatter(
            [place],
            empty["rate"],
            s=30,
            marker="D",
            facecolor=ax.get_facecolor(),
            edgecolor=tone,
            zorder=3,
        )
        ticks.append(place)
        names.append("(empty)")
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, (ticks[-1] if len(empty) else places[-1]) + 0.6)
    ax.set_title(_title(row), loc="left", fontsize="medium")
    ax.tick_params(labelsize="small")
    ax.yaxis.set_major_formatter(lambda value, _: f"{100 * value:g}%")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _caption(result: UnivariateAUCResult, n_hidden: int) -> str:
    """Say what the marks are, and what is not drawn."""
    rows = f"{result.n_rows:,} rows"
    if result.n_groups < result.n_rows:
        rows += f" of {result.n_groups:,} groups"
    rest = [f"dashed: all {rows} ({100 * result.base_rate:.3g}%)"]
    if n_hidden:
        rest.append(f"{n_hidden:,} more not drawn")
    if result.left_out:
        rest.append(f"{len(result.left_out):,} left out")
    return (
        f"share of yes in each bucket, with its {100 * result.ci:g}% interval\n"
        f"{'; '.join(rest)}"
    )


def plot_univariate_auc(
    result: UnivariateAUCResult,
    *,
    features: str | Sequence[str] | None = None,
    max_features: int = 10,
    ncols: int | None = None,
    ax: Axes | None = None,
) -> np.ndarray:
    """
    Draw the target rate along the values of the strongest columns.

    Parameters
    ----------
    result : UnivariateAUCResult
        Result of :func:`univariate_auc`.
    features : str, sequence of str or None, default=None
        Columns to draw, in this order. None takes the first ``max_features`` of
        ``result.table``.
    max_features : int, default=10
        Most columns to draw when ``features`` is None. A line below the figure
        says how many are not drawn.
    ncols : int or None, default=None
        Panels side by side; None chooses it from their number.
    ax : matplotlib.axes.Axes or None, default=None
        Axes for one column. For more, the function makes a figure.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        One axes per column that is drawn, in one dimension, also for one column.

    Raises
    ------
    TypeError
        If ``result`` is something else.
    KeyError
        If the result does not know a column.
    ValueError
        If a column was left out, there is nothing to draw, or ``ax`` is given for
        more than one column.

    See Also
    --------
    univariate_auc : The numbers, and the meaning of the words.
    plot_feature_drift : How one column has changed since the training.

    Notes
    -----
    **User note.** Each point is a bucket of rows, at even distances, so one outlier
    does not squeeze the others. Below a continuous number stands the median of the
    bucket; ``result.buckets`` has the borders. Empty cells are a hollow diamond at the
    right. A gray panel shows nothing beyond luck, which is not "no effect".

    The intervals are for one bucket each. In ten panels that say nothing, about 4
    of 100 miss the dashed line by luck: judge a column by the word above it.

    Words stand in the order of their rates, so they always go down. That is no
    trend, and there is no line between them.

    **Developer note.** The scale begins at 0 and is the same in all panels.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from scikitplot.feature_selection import plot_univariate_auc, univariate_auc
    >>> rng = np.random.default_rng(0)
    >>> yes = rng.random(2000) < 0.2
    >>> X = pd.DataFrame(
    ...     {"debt": rng.normal(size=2000) + yes, "age": rng.normal(size=2000)}
    ... )
    >>> axes = plot_univariate_auc(univariate_auc(X, yes))
    >>> [ax.get_title(loc="left").split()[0] for ax in axes]
    ['debt', 'age']
    """
    if not isinstance(result, UnivariateAUCResult):
        raise TypeError(
            f"result must be a UnivariateAUCResult, got {type(result).__name__}"
        )
    max_features = _check_count("max_features", max_features, 1)
    if ncols is not None:
        ncols = _check_count("ncols", ncols, 1)
    if not len(result.table):
        raise ValueError("the result has no column to draw; see result.left_out")
    chosen = _choose(result, features, max_features)
    n = len(chosen)
    caption = _caption(result, len(result.table) - n)
    if ax is not None:
        if n > 1:
            raise ValueError(
                f"ax is for one column, but {n} are to be drawn; name one with"
                " features, or leave ax out"
            )
        axes = np.array([ax], dtype=object)
        ax.set_xlabel(caption)
    else:
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if ncols is None:
            ncols = n if n <= 3 else math.ceil(math.sqrt(n))  # noqa: PLR2004
        ncols = min(ncols, n)
        nrows = -(-n // ncols)
        figure, grid = plt.subplots(
            nrows,
            ncols,
            figsize=(max(2.9 * ncols, 5.0), 2.5 * nrows + 0.7),
            sharey=True,
            squeeze=False,
            constrained_layout=True,
        )
        axes = grid.ravel()
        for unused in axes[n:]:
            unused.remove()
        axes = axes[:n]
        if n == 1:
            axes[0].set_xlabel(caption)
        else:
            figure.supxlabel(caption, fontsize="small")

    drawn = result.buckets[result.buckets["feature"].isin(chosen["feature"])]
    for panel, (_, row) in zip(axes, chosen.iterrows()):
        _draw(panel, row, drawn[drawn["feature"] == row["feature"]], result)
    # empty cells can be few: their wide interval must not press the others flat
    judged = drawn[~drawn["missing"] | (drawn["n"] >= result.min_rows)]
    top = max(judged["rate_high"].max(), drawn["rate"].max(), result.base_rate)
    for panel in axes:
        panel.set_ylim(-0.03 * top, 1.05 * top)
    return axes
