# scikitplot/feature_selection/_drift_plots.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Charts of the drift that a :class:`ReferenceProfile` measures.

:func:`plot_drift`
    Which features moved: one bar per feature, the largest PSI first.
:func:`plot_drift_over_time`
    When they moved: one line per feature over the time windows.
:func:`plot_feature_drift`
    How one feature moved: its buckets, training beside current data.

Notes
-----
**User note.** The first two draw a report that is already there, so a stored
report needs no data. Every function returns the Matplotlib axes; change or
save the chart from there (``ax.figure.savefig("drift.png")``).

The PSI axis is even up to the alert threshold and in powers of ten above it.
A PSI can be 0.02 for one feature and 9 for the next: on an even axis the
thresholds would vanish.

**Developer note.** Matplotlib is imported inside the functions, so importing
the package stays free of it. Statuses come from the report, thresholds from the
policy of the reference. One thing is added: a feature can be ``drift`` because its
values are missing, and that is the reason a reader needs (:func:`_lost_values`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ._drift import (
    FeatureReference,
    ReferenceProfile,
    _next_number,
    _psi_status,
    _psi_terms,
)
from ._schema import check_frame

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._policy import DriftPolicy

__all__ = ["plot_drift", "plot_drift_over_time", "plot_feature_drift"]

_STATUS_COLOR = {"stable": "#8a94a0", "warn": "#f2a600", "drift": "#dc3c3d"}
_LOST = "values_missing"  # not a status of a report, see _lost_values
_BROKEN = {
    "missing_column": "column is missing",
    "type_changed": "type has changed",
    _LOST: "values are missing",
}
_NO_PSI = {
    **_BROKEN,
    "insufficient": "too few values",
    "not_applicable": "kind is not compared",
}
_LINE_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
_LINE_MARKERS = ("o", "s", "D", "v", "P", "h")
_BEFORE, _NOW = "#8a94a0", "#257de0"
_QUIET = "0.45"  # thresholds and other marks that are no data

_EVEN = 0.25  # end of the even part of a PSI axis when the alert threshold is 0
_ROUNDED = 0.0051  # a stored report may be rounded to two decimals
_NAME_LENGTH = 40
_TIME_LABELS = 12


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #


def _text(value: Any, length: int = _NAME_LENGTH) -> str:
    """Return ``value`` as one short line that Matplotlib shows as it is."""
    text = " ".join(str(value).split()) or repr(str(value))
    if len(text) > length:
        text = text[: length - 3] + "..."
    return text.replace("$", r"\$")  # a pair of dollar signs would start a formula


def _window_text(window: Any) -> str:
    """Return a window by its first day, and anything else by its name."""
    text = str(window)
    if isinstance(window, pd.Period):
        text = text.split("/", maxsplit=1)[0]  # a week is written as first day/last day
    if text.endswith(" 00:00:00"):
        text = text[: -len(" 00:00:00")]
    return _text(text)


def _number(psi: float) -> str:
    return f"{psi:.2f}" if psi >= 1 else f"{psi:.3f}"


def _hidden_text(psi: Iterable[float]) -> str:
    """Say how many features are not drawn, and how large their PSI is."""
    values = np.asarray(list(psi), dtype=float)
    known = values[~np.isnan(values)]
    if not known.size:
        return f"{len(values)} more, not shown: without a PSI"
    text = f"{len(values)} more, not shown: PSI up to {_number(known.max())}"
    unknown = len(values) - len(known)
    return f"{text}, {unknown} without a PSI" if unknown else text


def _cut_texts(cuts: Sequence[float]) -> list[str]:
    """Write cut points with four digits, or as many as keep them apart."""
    size = np.abs([c for c in cuts if c])
    plain = not size.size or (size.min() >= 1e-4 and size.max() < 1e15)  # noqa: PLR2004
    texts: list[str] = []
    for digits in range(4, 18):  # 17 digits tell any two floats apart
        texts = [
            (
                np.format_float_positional(
                    c + 0.0, precision=digits, fractional=False, trim="-"
                )
                if plain
                else f"{c:.{digits}g}"
            )
            for c in cuts
        ]
        if len(set(texts)) == len(texts):
            break
    return texts


def _bucket_texts(ref: FeatureReference) -> list[str]:
    """Name every bucket, in the order of ``ref.proportions``."""
    if ref.method == "categorical":
        return [*map(_text, ref.categories), "(any other value)", "(missing)"]
    if not ref.cuts:
        return ["(any number)", "(missing)"]
    # two borders without a number between them hold one frequent value
    closing = {b for a, b in zip(ref.cuts, ref.cuts[1:]) if b == _next_number(a)}
    borders = [c for c in ref.cuts if c not in closing]
    texts = dict(zip(borders, _cut_texts(borders)))
    names, low = [f"below {texts[borders[0]]}"], texts[borders[0]]
    for cut in ref.cuts[1:]:
        if cut in closing:
            names.append(low)
            low = f"above {low}"
        else:
            names.append(f"{low} to {texts[cut]}")
            low = texts[cut]
    names.append(low if ref.cuts[-1] in closing else f"{low} and more")
    return [*names, "(missing)"]


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #


def _check_reference(reference: Any) -> None:
    if not isinstance(reference, ReferenceProfile):
        raise TypeError(
            f"reference must be a ReferenceProfile, got {type(reference).__name__}"
        )


def _check_count(name: str, value: Any, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < low:
        raise ValueError(f"{name} must be at least {low}, got {value}")
    return int(value)


def _check_row(feature: Any, psi: float, status: Any, policy: DriftPolicy) -> None:
    if status in _NO_PSI:
        return
    if status not in _STATUS_COLOR:
        raise ValueError(f"report has the unknown status {status!r} for {feature!r}")
    if not np.isfinite(psi):
        raise ValueError(f"report calls {feature!r} {status!r} without a PSI")
    near = {_psi_status(psi + d, policy) for d in (-_ROUNDED, 0.0, _ROUNDED)}
    if status not in near:
        raise ValueError(
            f"report calls the PSI {psi:g} of {feature!r} {status!r}, but this"
            f" reference calls it {_psi_status(psi, policy)!r}; pass the reference"
            " that made the report"
        )


def _lost_values(report: pd.DataFrame, policy: DriftPolicy) -> np.ndarray:
    """
    Tell which rows of ``report`` are drift because their values are missing.

    With fewer than ``min_count`` values left, a report says ``drift`` for this
    reason only (:meth:`ReferenceProfile.drift`). A stored report without these
    columns cannot tell, so nothing is found.
    """
    columns = ["n_current", "missing_current"]
    if not set(columns) <= set(report.columns):
        return np.zeros(len(report), dtype=bool)
    rows, missing = (
        pd.to_numeric(report[name]).astype(float).to_numpy() for name in columns
    )
    left = np.rint(rows * (1.0 - missing))
    return (report["status"] == "drift").to_numpy() & (left < policy.min_count)


def _check_report(reference: Any, report: Any, keys: Sequence[str]) -> pd.DataFrame:
    """Return the columns to draw, after checking that they fit ``reference``."""
    _check_reference(reference)
    if not isinstance(report, pd.DataFrame):
        raise TypeError(
            "report must be the table of ReferenceProfile.drift or drift_over_time,"
            f" got {type(report).__name__}"
        )
    columns = [*keys, "psi", "status"]
    missing = [c for c in columns if c not in report.columns]
    if missing:
        source = "drift_over_time" if "window" in keys else "drift"
        raise ValueError(
            f"report has no column {missing}; make it with ReferenceProfile.{source}"
        )
    frame = report.loc[:, columns].reset_index(drop=True)
    unknown = sorted(set(frame["feature"]) - set(reference.names), key=str)
    if unknown:
        raise ValueError(f"reference does not know the features {unknown[:5]!r}")
    if frame[list(keys)].isna().to_numpy().any():
        raise ValueError(f"report has a row without {' or '.join(keys)}")
    if frame.duplicated(list(keys)).any():
        hint = (
            ""
            if "window" in keys
            else "; draw several windows with plot_drift_over_time"
        )
        raise ValueError(f"report has two rows for one {' and '.join(keys)}{hint}")
    frame["psi"] = pd.to_numeric(frame["psi"]).astype(float)
    for feature, psi, status in zip(frame["feature"], frame["psi"], frame["status"]):
        _check_row(feature, psi, status, reference.policy)
    frame.loc[_lost_values(report, reference.policy), "status"] = _LOST
    frame.loc[frame["status"].isin(list(_NO_PSI)), "psi"] = np.nan
    frame = frame[frame["status"] != "not_applicable"]
    if frame.empty:
        raise ValueError("report has no feature that can be compared")
    return frame


# --------------------------------------------------------------------------- #
# Axes
# --------------------------------------------------------------------------- #


def _new_axes(ax: Axes | None, width: float, height: float) -> Axes:
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt  # noqa: PLC0415

    return plt.subplots(figsize=(width, height), constrained_layout=True)[1]


def _style(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", pad=20)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _rows(ax: Axes, names: Sequence[str]) -> np.ndarray:
    """Name one row per entry, the first on top, and return their places."""
    places = np.arange(len(names))
    ax.set_yticks(places)
    ax.set_yticklabels(names)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(names) - 0.4, -0.6)
    return places


def _psi_axis(ax: Axes, axis: str, policy: DriftPolicy, psi: np.ndarray) -> None:
    """Scale the ``axis`` ("x" or "y") for PSI values and draw the thresholds."""
    from matplotlib import ticker  # noqa: PLC0415

    even = policy.psi_alert or _EVEN
    largest = float(np.fmax.reduce(psi, axis=None, initial=0.0))  # NaN is passed over
    end = max(1.25 * largest, 4 * even)
    ticks = {0.0, policy.psi_warn, policy.psi_alert}
    ticks.update(t for t in (1.0, 3.0, 10.0, 30.0) if 2 * even < t <= end)
    getattr(ax, f"set_{axis}scale")("symlog", linthresh=even)
    getattr(ax, f"set_{axis}lim")(0.0, end)
    scale = getattr(ax, f"{axis}axis")
    scale.set_major_locator(ticker.FixedLocator(sorted(ticks)))
    scale.set_minor_locator(ticker.NullLocator())
    scale.set_major_formatter(lambda value, _: f"{value:g}")
    # the two names stand on opposite sides, so near thresholds stay readable
    if axis == "x":
        line, shared = ax.axvline, ax.get_xaxis_transform()
        warn = {"xytext": (3, 3), "ha": "right", "va": "bottom"}
        alert = {"xytext": (-3, 3), "ha": "left", "va": "bottom"}
    else:
        line, shared = ax.axhline, ax.get_yaxis_transform()
        warn = {"xytext": (-2, -2), "ha": "right", "va": "top"}
        alert = {"xytext": (-2, 2), "ha": "right", "va": "bottom"}
    for name, value, place in (
        ("warn", policy.psi_warn, warn),
        ("alert", policy.psi_alert, alert),
    ):
        line(value, color=_QUIET, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2.5)
        ax.annotate(
            name,
            (value, 1.0) if axis == "x" else (1.0, value),
            xycoords=shared,
            textcoords="offset points",
            fontsize="small",
            **place,
        )


def _legend(ax: Axes, handles: Sequence[Any], names: Sequence[str], **place) -> None:
    legend = ax.legend(
        handles,
        [str(i) for i in range(len(names))],
        frameon=False,
        fontsize="small",
        borderaxespad=0.2,
        **place,
    )
    # set afterwards: a legend leaves out every label that begins with "_"
    for text, name in zip(legend.get_texts(), names):
        text.set_text(name)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #


def plot_drift(
    reference: ReferenceProfile,
    report: pd.DataFrame,
    *,
    max_features: int = 20,
    ax: Axes | None = None,
) -> Axes:
    """
    Draw which features moved: one bar per feature, the largest PSI first.

    Parameters
    ----------
    reference : ReferenceProfile
        The reference that made the report. Its policy holds the thresholds.
    report : pandas.DataFrame
        Result of :meth:`ReferenceProfile.drift`.
    max_features : int, default=20
        Most features to draw. A line below the chart says how many are left
        out, and how large their PSI is.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on; a new figure when None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the chart.

    Raises
    ------
    TypeError
        If ``reference`` or ``report`` is something else.
    ValueError
        If the report does not fit the reference (an unknown feature, other
        thresholds), has a feature twice, or holds nothing to compare.

    See Also
    --------
    plot_drift_over_time : When the features moved.
    plot_feature_drift : How one feature moved.
    ReferenceProfile.drift : The numbers.

    Notes
    -----
    **User note.** A feature whose column is missing, whose type has changed or
    whose values are missing stands on top, with the reason in place of a PSI: its
    values cannot be compared any more. A feature with too few values, because few
    were to be expected, stands below the others. Identifiers, dates and text are
    never compared; the line below the chart counts them.

    **Developer note.** Features with the same PSI keep the order of the report.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from scikitplot.feature_selection import ReferenceProfile, plot_drift
    >>> rng = np.random.default_rng(0)
    >>> train = pd.DataFrame(
    ...     {"age": rng.normal(45, 9, 900), "pay": rng.gamma(2, 9, 900)}
    ... )
    >>> reference = ReferenceProfile.fit(train)
    >>> ax = plot_drift(reference, reference.drift(train.assign(pay=train["pay"] * 2)))
    >>> [label.get_text() for label in ax.get_yticklabels()]
    ['pay', 'age']
    """
    frame = _check_report(reference, report, ["feature"])
    max_features = _check_count("max_features", max_features, 1)
    group = np.select(
        [frame["status"].isin(list(_BROKEN)), frame["status"] == "insufficient"],
        [0, 2],
        default=1,
    )
    frame = frame.iloc[np.lexsort((-frame["psi"].fillna(0.0), group))]
    shown, hidden = frame.iloc[:max_features], frame.iloc[max_features:]
    psi = shown["psi"].to_numpy()

    ax = _new_axes(ax, 7.0, 1.5 + 0.32 * len(shown))
    places = _rows(ax, [_text(name) for name in shown["feature"]])
    colors = [_STATUS_COLOR.get(status, "none") for status in shown["status"]]
    ax.barh(places, np.nan_to_num(psi), height=0.62, color=colors, zorder=2)
    _psi_axis(ax, "x", reference.policy, psi)
    for place, value, status in zip(places, psi, shown["status"]):
        reason = _NO_PSI.get(status)
        ax.annotate(
            reason or _number(value),
            (0.0 if reason else value, place),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize="small",
            fontstyle="italic" if reason else "normal",
            bbox={"facecolor": ax.get_facecolor(), "edgecolor": "none", "pad": 0.8},
        )
    lines = ["PSI (population stability index)"]
    if len(hidden):
        lines.append(_hidden_text(hidden["psi"]))
    if len(report) > len(frame):
        lines.append(
            f"{len(report) - len(frame)} never compared (identifiers, dates, text)"
        )
    ax.set_xlabel("\n".join(lines))
    _style(ax, "Drift since training, by feature")
    return ax


def _choose(
    psi: pd.DataFrame, status: pd.DataFrame, features: Any, max_features: int
) -> list[str]:
    """Return the features to draw over time, broken and large ones first."""
    known = list(psi.index)
    if features is None:
        broken = status.isin(list(_BROKEN)).any(axis=1).to_numpy()
        largest = psi.max(axis=1).fillna(0.0).to_numpy()
        order = np.lexsort((-largest, ~broken))
        return [known[i] for i in order[:max_features]]
    chosen = [features] if isinstance(features, str) else list(dict.fromkeys(features))
    missing = [name for name in chosen if name not in known]
    if missing or not chosen:
        raise ValueError(
            f"features {missing!r} are not compared in this report; it has"
            f" {known[:10]!r}"
        )
    return chosen


def plot_drift_over_time(
    reference: ReferenceProfile,
    report: pd.DataFrame,
    *,
    features: str | Sequence[str] | None = None,
    max_features: int = 5,
    ax: Axes | None = None,
) -> Axes:
    """
    Draw when the features moved: one line per feature over the time windows.

    Parameters
    ----------
    reference : ReferenceProfile
        The reference that made the report. Its policy holds the thresholds.
    report : pandas.DataFrame
        Result of :meth:`ReferenceProfile.drift_over_time`, or stored reports of
        :meth:`ReferenceProfile.drift` below each other with a column ``window``.
        Windows are drawn in the order of the report.
    features : str, sequence of str or None, default=None
        Features to draw. When None, those whose column or values are missing or
        whose type has changed in a window come first, then those with the largest
        PSI in any window.
    max_features : int, default=5
        Most features to draw when ``features`` is None. A line below the chart
        says how many are left out, and how large their PSI is.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on; a new figure when None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the chart.

    Raises
    ------
    TypeError
        If ``reference`` or ``report`` is something else.
    ValueError
        If the report does not fit the reference (an unknown feature, other
        thresholds), has a feature twice in one window, or holds nothing to
        compare; or if ``features`` names one that is not compared.

    See Also
    --------
    plot_drift : Which features moved.
    plot_feature_drift : How one feature moved.
    ReferenceProfile.drift_over_time : The numbers.

    Notes
    -----
    **User note.** A line has a gap where a feature could not be compared, and a
    mark at the bottom shows that window: a thin gray "x" when too few values came,
    a thick red one when a column or its values are missing or its type has
    changed. Choose windows with some hundred rows: small ones have a large PSI by
    chance (see :meth:`ReferenceProfile.drift_over_time`).

    **Developer note.** Windows stand at equal distances, so a batch number or a
    model version works like a date.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from scikitplot.feature_selection import ReferenceProfile, plot_drift_over_time
    >>> rng = np.random.default_rng(0)
    >>> reference = ReferenceProfile.fit(pd.DataFrame({"x": rng.normal(size=900)}))
    >>> later = pd.DataFrame(
    ...     {"x": rng.normal(size=900), "batch": np.repeat([1, 2, 3], 300)}
    ... )
    >>> report = reference.drift_over_time(later, "batch")
    >>> ax = plot_drift_over_time(reference, report)
    >>> [label.get_text() for label in ax.get_xticklabels()]
    ['1', '2', '3']
    """
    frame = _check_report(reference, report, ["window", "feature"])
    max_features = _check_count("max_features", max_features, 1)
    windows = list(dict.fromkeys(report["window"]))
    names = list(dict.fromkeys(frame["feature"]))
    psi, status = (
        # not pivot_table: it would average, and two rows for one place are refused
        frame.pivot(  # ruff: ignore[pandas-use-of-dot-pivot-or-unstack]
            index="feature", columns="window", values=column
        ).reindex(index=names, columns=windows)
        for column in ("psi", "status")
    )
    chosen = _choose(psi, status, features, max_features)
    values = psi.loc[chosen].to_numpy(dtype=float)

    ax = _new_axes(ax, 8.0, 4.2)
    places = np.arange(len(windows))
    colors, markers = len(_LINE_COLORS), len(_LINE_MARKERS)
    handles = []
    for i, row in enumerate(values):
        handles += ax.plot(
            places,
            row,
            color=_LINE_COLORS[i % colors],
            marker=_LINE_MARKERS[(i + i // colors) % markers],
            markersize=5,
            linewidth=2,
            zorder=3,
        )
    labels = [_text(name) for name in chosen]
    found = status.loc[chosen]
    broken = found.isin(list(_BROKEN)).to_numpy()
    for gaps, marker, color in (
        (broken, "X", _STATUS_COLOR["drift"]),
        (np.isnan(values) & ~broken, "x", _QUIET),
    ):
        if not gaps.any():
            continue
        marked = np.flatnonzero(gaps.any(axis=0))
        handles += ax.plot(
            marked,
            np.zeros(marked.size),
            color=color,
            marker=marker,
            markersize=7,
            linestyle="none",
            clip_on=False,
            zorder=4,
        )
        kinds = found.to_numpy()[gaps]
        reasons = [text for key, text in _NO_PSI.items() if key in kinds]
        if pd.isna(kinds).any():
            reasons.append("not in the report")
        labels.append("no PSI:\n" + ",\n".join(reasons))
    _psi_axis(ax, "y", reference.policy, values)
    step = -(-len(windows) // _TIME_LABELS)
    ax.set_xticks(places[::step])
    ax.set_xticklabels(
        [_window_text(window) for window in windows[::step]], rotation=30, ha="right"
    )
    ax.set_xlim(-0.4, len(windows) - 0.6)
    ax.set_ylabel("PSI (population stability index)")
    hidden = psi.drop(index=chosen)
    if len(hidden):
        ax.set_xlabel(_hidden_text(hidden.max(axis=1)))
    _legend(ax, handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _style(ax, "Drift since training, over time")
    return ax


def plot_feature_drift(
    reference: ReferenceProfile,
    X: pd.DataFrame,
    feature: str,
    *,
    max_buckets: int = 20,
    ax: Axes | None = None,
) -> Axes:
    """
    Draw how one feature moved: its buckets, training beside current data.

    Parameters
    ----------
    reference : ReferenceProfile
        The reference to compare with.
    X : pandas.DataFrame
        Current data; only the column ``feature`` is read.
    feature : str
        The feature to draw.
    max_buckets : int, default=20
        Most buckets to draw. With more, those that add most to the PSI are
        drawn, and the last bar pair is the sum of the others.
    ax : matplotlib.axes.Axes or None, default=None
        Axes to draw on; a new figure when None.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the chart.

    Raises
    ------
    TypeError
        If ``reference`` or ``X`` is something else.
    KeyError
        If the reference or ``X`` does not have the feature.
    ValueError
        If the feature is not compared (identifiers, dates, text), its type has
        changed, or ``X`` has no rows.

    See Also
    --------
    plot_drift : Which features moved.
    plot_drift_over_time : When the features moved.

    Notes
    -----
    **User note.** These are the buckets that the PSI is calculated from. Those of
    a number hold the same share of the training rows each, so its training bars
    are even: look where the current bars leave them. "(any other value)" holds
    values that training did not have, or that were too rare to keep by name. The
    title has the PSI of all buckets, also of those that are not drawn.

    **Developer note.** Buckets that are empty on both sides are left out. The bars
    of each side add up to 1.

    Examples
    --------
    >>> import pandas as pd
    >>> from scikitplot.feature_selection import ReferenceProfile, plot_feature_drift
    >>> train = pd.DataFrame({"city": ["ankara", "izmir"] * 50})
    >>> later = pd.DataFrame({"city": ["ankara", "van"] * 50})
    >>> ax = plot_feature_drift(ReferenceProfile.fit(train), later, "city")
    >>> [label.get_text() for label in ax.get_yticklabels()]
    ['ankara', 'izmir', '(any other value)']
    """
    _check_reference(reference)
    max_buckets = _check_count("max_buckets", max_buckets, 2)
    ref = next((r for r in reference.features if r.name == feature), None)
    if ref is None:
        raise KeyError(f"reference does not know the feature {feature!r}")
    if feature not in check_frame(X).columns:
        raise KeyError(f"column {feature!r} is not in X")
    if not len(X):
        raise ValueError("X has no rows")
    X = X[[feature]]
    report = ReferenceProfile((ref,), reference.policy).drift(X)
    psi, status = report["psi"].iloc[0], report["status"].iloc[0]
    if _lost_values(report, reference.policy)[0]:
        status = _LOST
    if status in ("not_applicable", "type_changed"):
        reason = f" ({ref.note})" if ref.note else ""
        raise ValueError(f"{feature!r} cannot be drawn: {_NO_PSI[status]}{reason}")
    before = np.asarray(ref.proportions)
    now = ref.bucket_counts(X[feature]) / len(X)
    texts = _bucket_texts(ref)
    kept = np.flatnonzero((before > 0) | (now > 0))
    rest = kept[:0]
    if len(kept) > max_buckets:
        share = _psi_terms(before, now, reference.policy.epsilon)[kept]
        order = kept[np.argsort(-share, kind="stable")]
        kept, rest = np.sort(order[: max_buckets - 1]), order[max_buckets - 1 :]
    names = [texts[i] for i in kept]
    sides = [side[kept] for side in (before, now)]
    if len(rest):
        names.append(f"({len(rest)} more, changed less)")
        sides = [
            np.append(s, side[rest].sum()) for s, side in zip(sides, (before, now))
        ]

    ax = _new_axes(ax, 7.0, 1.6 + 0.42 * len(names))
    places = _rows(ax, names)
    bars = [
        ax.barh(places + shift, side, height=0.36, color=color, zorder=2)
        for shift, side, color in zip((-0.2, 0.2), sides, (_BEFORE, _NOW))
    ]
    ax.xaxis.set_major_formatter(lambda value, _: f"{100 * value:g}%")
    ax.set_xlabel("share of the rows")
    _legend(
        ax,
        bars,
        [f"training ({ref.n_reference:,} rows)", f"current ({len(X):,} rows)"],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=2,
    )
    judged = _NO_PSI[status] if status in _NO_PSI else f"PSI {_number(psi)}, {status}"
    _style(ax, f"{_text(feature)}: {judged}")
    return ax
