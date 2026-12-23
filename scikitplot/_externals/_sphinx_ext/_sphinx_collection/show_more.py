# scikitplot/_externals/_sphinx_ext/_sphinx_collection/show_more.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
How a long list goes on: one choice for every list and gallery.

A long list shows its first twelve rows. The others come in one of three ways:

``press``
    At each press of "Show 12 more".
``scroll``
    By themselves while the reader scrolls, as in a feed.
``press-then-scroll``
    By themselves after one press. The default.

Notes
-----
**User note** -- ``collection_show_more`` in ``conf.py`` sets the way of all
galleries, ``:show-more:`` that of one; ``ai_learn_show_more`` is for the lists
of AI Learn. With ``scroll`` a reader who does not use the keyboard sees what
stands below the list only when the list has ended. Choose it where nothing they
need stands there, or where the list is short.

**Developer note** -- The browser side is ``_static/sk-show-more.js``. A list or
gallery hands it a button and a function that draws; it does not count, watch the
scrolling or remember a place itself.
"""

from __future__ import annotations

from pathlib import Path

from sphinx.errors import ConfigError

SCRIPT = "sk-show-more.js"
WAYS = ("press", "scroll", "press-then-scroll")
USUAL = "press-then-scroll"


def show_more_option(argument):
    """
    Return the way that a directive option names.

    Parameters
    ----------
    argument : str or None
        What stands behind ``:show-more:``.

    Returns
    -------
    str
        One of :data:`WAYS`.

    Raises
    ------
    ValueError
        For anything else. Docutils shows it with the line of the directive.
    """
    value = "" if argument is None else argument.strip()
    if value not in WAYS:
        raise ValueError(f"choose one of {', '.join(WAYS)}")
    return value


def check_show_more(name, value, kinds=()):
    """
    Refuse a setting that names no way.

    Parameters
    ----------
    name : str
        The name of the setting, for the message.
    value : str or dict
        A way for all lists, or a way for each kind.
    kinds : iterable of str, default=()
        The kinds that a dict may name, besides ``"*"`` for all others. Without
        kinds the setting is one way for all.

    Raises
    ------
    sphinx.errors.ConfigError
        If the value, a kind or a way is not known.
    """
    kinds = sorted(kinds)
    given = value if isinstance(value, dict) and kinds else {"*": value}
    for kind, way in given.items():
        if kind != "*" and kind not in kinds:
            raise ConfigError(
                f"{name}: {kind!r} is no kind of list. Choose from {', '.join(kinds)}, or '*' for all others"
            )
        if way not in WAYS:
            raise ConfigError(f"{name}: {way!r} must be one of {', '.join(WAYS)}")


def way_of(value, kind):
    """
    Return the way of one kind of list.

    Parameters
    ----------
    value : str or dict
        A setting that :func:`check_show_more` accepted.
    kind : str
        The kind of the list.

    Returns
    -------
    str
        One of :data:`WAYS`.
    """
    if isinstance(value, dict):
        return value.get(kind, value.get("*", USUAL))
    return value


def _add_folder(app, config):
    """Let Sphinx copy the script. The list of a site is not changed in place."""
    folder = str(Path(__file__).with_name("_static"))
    config.html_static_path = [*config.html_static_path, folder]


def setup_show_more(app):
    """Give the pages of a site :data:`SCRIPT`, once, whichever extension asks first."""
    if getattr(app, "_sk_show_more", False):
        return
    app._sk_show_more = True
    app.connect("config-inited", _add_folder)
    # Before the scripts that call it.
    app.add_js_file(SCRIPT, defer="defer", priority=490)
