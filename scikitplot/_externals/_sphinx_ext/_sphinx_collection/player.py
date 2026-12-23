# scikitplot/_externals/_sphinx_ext/_sphinx_collection/player.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
A video loads after a press: the link that stands in the place of its player.

A player of YouTube, Vimeo or PeerTube is a page of another company inside the
page. When it loads with the page, that company learns who reads here, and the
computer of the reader runs a player for each video, also for those that nobody
plays. ``video_load`` in ``conf.py`` says when it loads:

``press``
    After the reader presses the link that stands in its place. The default.
``page``
    With the page.

Notes
-----
**User note** -- The link names the video and who sends it: "Plays from
YouTube". Nothing is asked from there before the press. One press loads the
player and starts the video; some phones want a second press in the player.
Without scripts, in a new tab and on a page that is read from a disk, the link
leads to the video. ``:load: page`` on one video sets that video alone.

**Developer note** -- The browser side is ``_static/sk-player.js``.
:func:`player_link` writes the link of a page that is built; ``SK_PLAYER.link``
writes the same one for a card that a script adds. The script and its style go
only into pages that can play a video (:func:`can_play`).
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from docutils import nodes
from sphinx.errors import ConfigError

SCRIPT = "sk-player.js"
STYLE = "sk-player.css"
WAYS = ("press", "page")
USUAL = "press"

#: What readers call the server of a player. Any other server is named by its host.
SOURCES = {
    "www.youtube.com": "YouTube",
    "www.youtube-nocookie.com": "YouTube",
    "player.vimeo.com": "Vimeo",
}

#: The sign for play, drawn here: it shows in high contrast and is no emoji on a phone.
_SIGN = (
    '<svg class="sk-player-sign" viewBox="0 0 24 24" role="img" aria-label="Play">'
    '<path d="M12 1a11 11 0 1 0 0 22 11 11 0 0 0 0-22zm0 2a9 9 0 1 1 0 18 9 9 0 0 1 0-18zM10 8v8l6-4z"></path></svg>'
)


def source_of(player):
    """
    Return the name of the server that a player comes from, for people.

    Parameters
    ----------
    player : str
        The address of the player.

    Returns
    -------
    str
        A name of :data:`SOURCES`, or the host of the address.
    """
    host = urlsplit(player).hostname or ""
    return SOURCES.get(host, host)


def name_of(node):
    """
    Return the name of a video, and whether the card around it says that name already.

    Parameters
    ----------
    node : docutils.nodes.Element
        The video, in its place in the page.

    Returns
    -------
    name : str
        The title of the video, else the one of its card, else ``""``.
    told : bool
        Whether the title of the card begins with that name.

    Notes
    -----
    **User note** -- A gallery of videos without ``:title:`` needs no change:
    each video takes the name of its card. Without a name, whoever listens to
    the page hears "Video" as often as there are videos.
    """
    card, heading = node.parent, ""
    while card is not None and card.get("design_component") != "card":
        card = card.parent
    if card is not None:
        titles = (
            part.astext()
            for part in card.findall(nodes.Element)
            if part.get("design_component") == "card-title"
        )
        heading = " ".join(next(titles, "").split())
    name = " ".join((node.get("title") or heading).split())
    return name, bool(name) and heading.startswith(name)


def player_link(player, link, title="", style="", told=False):
    """
    Write the link that stands in the place of a player.

    Parameters
    ----------
    player : str
        The address of the player, which the script puts into a frame.
    link : str
        The address of the video, for a new tab and for a page without scripts.
    title : str, default=""
        The name of the video. Without one the link says "Video".
    style : str, default=""
        The place of the player, as inline style. The frame takes it over, so
        nothing on the page moves when the video starts.
    told : bool, default=False
        Whether the name stands above the link already. It is not shown twice
        then, but whoever listens still hears it with the link.

    Returns
    -------
    str
        HTML.

    Examples
    --------
    >>> "Plays from Vimeo" in player_link(
    ...     "https://player.vimeo.com/video/1", "https://vimeo.com/1"
    ... )
    True
    """
    place = f' style="{escape(style)}"' if style else ""
    kind = "sk-player-title sk-player-told" if told else "sk-player-title"
    return (
        f'<a class="sk-player" href="{escape(link)}" data-frame="{escape(player)}"{place}>{_SIGN} '
        f'<span class="{kind}" dir="auto">{escape(title) or "Video"}</span> '
        f'<span class="sk-player-source">Plays from {escape(source_of(player))}</span></a>'
    )


def can_play(body):
    """
    Say whether a page needs the script: it has a video, or a list or a gallery that can get one.

    Parameters
    ----------
    body : str
        The HTML of the page.

    Returns
    -------
    bool
        Whether there is such a link, its place in the empty row of a list
        (``sk-player-here``), or a gallery of YouTube, to which readers add videos.
    """
    return 'class="sk-player' in body or (
        "sk-collection-searchable" in body and "youtu" in body
    )


def _check(app, config):
    """Refuse a ``video_load`` that is no way, before a page is read."""
    if config.video_load not in WAYS:
        raise ConfigError(
            f"video_load: {config.video_load!r} must be one of {', '.join(WAYS)}"
        )


def _add_folder(app, config):
    """Let Sphinx copy the script and the style. The list of a site is not changed in place."""
    folder = str(Path(__file__).with_name("_static"))
    if folder not in config.html_static_path:
        config.html_static_path = [*config.html_static_path, folder]


def _add_to_page(app, pagename, templatename, context, doctree):
    """Give a page the script and the style when it can play a video."""
    if can_play(context.get("body") or ""):
        app.add_css_file(STYLE)
        # Before the script of the galleries, which calls it.
        app.add_js_file(SCRIPT, defer="defer", priority=490)


def setup_player(app):
    """
    Let the pages of a site load their videos after a press, once, whichever extension asks first.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application.

    Notes
    -----
    **Developer note** -- ``video_load`` is a setting of the ``env`` kind,
    because ``youtube-gallery`` decides by it, while it reads a page, whether
    many videos stand there as players or as pictures.
    """
    if getattr(app, "_sk_player", False):
        return
    app._sk_player = True
    app.add_config_value("video_load", USUAL, "env", types=[str])
    app.connect("config-inited", _check)
    app.connect("config-inited", _add_folder)
    app.connect("html-page-context", _add_to_page)
