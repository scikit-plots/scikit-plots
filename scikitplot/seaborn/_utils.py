# scikitplot/seaborn/_utils.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Shared helpers for the ``scikitplot.seaborn`` plotters.

Notes
-----
Developer note
    Keep this module free of seaborn imports: it replaces seaborn's private
    ``utils._default_color``, whose behaviour depends on ``method.__name__``
    and returns ``None`` when ``Axes.plot`` is wrapped by a decorator that
    does not copy the name (the plot then fails in ``to_rgba(None)``).
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.cbook import normalize_kwargs
from matplotlib.colors import to_rgb

__all__: list[str] = []

#: Artist kinds understood by :func:`_resolve_color`.
_COLOR_KINDS = ("line", "fill")


def _resolve_color(ax, *, kind="line", hue=None, color=None, kws=None):
    """
    Return the color a single unhued artist should use.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose property cycle supplies the default color.
    kind : {"line", "fill"}, default="line"
        Artist family. Matplotlib keeps separate color cycles for lines
        (``Axes.plot``) and filled areas (``Axes.fill_between``).
    hue : object or None, default=None
        Hue variable. When not ``None`` the hue mapping owns the colors and
        ``None`` is returned.
    color : color or None, default=None
        Explicit color; returned unchanged when given.
    kws : dict or None, default=None
        Artist keyword arguments that may carry a color (``c``, ``color``,
        ``facecolor``...). Not modified.

    Returns
    -------
    color or None
        ``None`` only when ``hue`` is set.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"line"`` or ``"fill"``.

    Notes
    -----
    User note: the color is the next one in the Axes' property cycle, as in
    seaborn, so repeated calls on one Axes advance the cycle the same way.

    Developer note: the artist kind is passed explicitly instead of being
    inferred from ``method.__name__``; a wrapped ``Axes.plot`` (name
    ``"wrapper"``) therefore still gets a real color. A zero-length scout
    artist is drawn and removed, exactly as seaborn does, so the result
    matches seaborn's ``_default_color`` on unwrapped Axes.
    """
    if kind not in _COLOR_KINDS:
        raise ValueError(f"kind must be one of {_COLOR_KINDS}, got {kind!r}.")
    if hue is not None:
        return None
    if color is not None:
        return color

    kws = dict(kws or {})
    kws.pop("label", None)
    if kind == "line":
        line_color = normalize_kwargs(kws, mpl.lines.Line2D).get("color")
        (scout,) = ax.plot([], [], scalex=False, scaley=False, color=line_color)
        resolved = scout.get_color()
    else:
        scout = ax.fill_between(
            [], [], **normalize_kwargs(kws, mpl.collections.PolyCollection)
        )
        resolved = to_rgb(scout.get_facecolor()[0])
    scout.remove()
    return resolved
