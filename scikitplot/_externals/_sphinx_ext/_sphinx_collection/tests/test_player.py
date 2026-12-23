"""A video loads after a press: the link in its place, and which pages get the script (``player.py``).

What the link does in the browser is tested in ``test_player_js.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("sphinx")

from docutils import nodes  # noqa: E402
from sphinx.errors import ConfigError  # noqa: E402

from _sphinx_ext._sphinx_collection import player as M  # noqa: E402
from _sphinx_ext._sphinx_youtube_core.video_options import LEAF_VIDEO_SPEC  # noqa: E402

YOUTUBE = "https://www.youtube.com/embed/abcdefghijk"


@pytest.mark.parametrize(
    ("player", "name"),
    [(YOUTUBE, "YouTube"), ("https://www.youtube-nocookie.com/embed/abcdefghijk?start=5", "YouTube"),
     ("https://player.vimeo.com/video/1", "Vimeo"), ("https://video.example.org/videos/embed/1", "video.example.org"),
     ("https://WWW.YouTube.com:443/embed/1", "YouTube"), ("https://www.youtube.com.example.org/embed/1", "www.youtube.com.example.org"),
     ("nowhere", "")],
)
def test_the_reader_is_told_which_server_the_video_comes_from(player, name):
    assert M.source_of(player) == name


def test_the_link_names_the_video_its_server_and_both_addresses():
    link = M.player_link(YOUTUBE + "?start=5&rel=0", "https://youtu.be/abcdefghijk?t=5", "Trees", "width: 9px")
    assert link.startswith(
        '<a class="sk-player" href="https://youtu.be/abcdefghijk?t=5" '
        'data-frame="https://www.youtube.com/embed/abcdefghijk?start=5&amp;rel=0" style="width: 9px"><svg ')
    assert 'role="img" aria-label="Play"' in link
    assert link.endswith('</svg> <span class="sk-player-title" dir="auto">Trees</span> '
                         '<span class="sk-player-source">Plays from YouTube</span></a>')


def test_a_name_that_the_card_shows_is_only_heard():
    shown, heard = (M.player_link(YOUTUBE, YOUTUBE, "Trees", told=told) for told in (False, True))
    assert heard == shown.replace('class="sk-player-title"', 'class="sk-player-title sk-player-told"') != shown


@pytest.mark.parametrize(
    ("title", "heading", "expected"),
    [("", "Trees", ("Trees", True)), ("Trees", "Trees", ("Trees", True)), ("Trees", "Trees (3:45)", ("Trees", True)),
     ("Leaves", "Trees", ("Leaves", False)), ("Trees", "", ("Trees", False)), ("", "", ("", False)),
     (" A  long\nname ", "A long  name", ("A long name", True))],
)
def test_a_video_without_a_title_has_the_name_of_its_card(title, heading, expected):
    video = nodes.Element(title=title or None)
    card = nodes.container("", nodes.container("", nodes.container("", nodes.Text(heading), design_component="card-title"),
                                               nodes.container("", video), design_component="card-body"), design_component="card")
    nodes.section("", nodes.container("", nodes.Text("Not this"), design_component="card-title"), card)
    assert M.name_of(video) == expected


def test_a_video_outside_of_a_card_has_its_own_name():
    video = nodes.Element(title="Trees")
    nodes.section("", nodes.container("", nodes.Text("Trees"), design_component="card-title"), video)
    assert M.name_of(video) == ("Trees", False)


def test_a_video_without_a_name_is_a_video():
    link = M.player_link(YOUTUBE, YOUTUBE)
    assert '<span class="sk-player-title" dir="auto">Video</span>' in link
    assert "style=" not in link


def test_nothing_in_a_name_or_an_address_is_markup():
    bad = '"><script>alert(1)</script>'
    link = M.player_link("https://a.example/" + bad, "https://b.example/" + bad, bad, bad)
    assert "<script" not in link
    assert link.count("&quot;&gt;&lt;script&gt;") == 4


@pytest.mark.parametrize(
    ("body", "needs"),
    [(M.player_link(YOUTUBE, YOUTUBE), True), ("", False), ("<p>sk-player</p>", False),
     ('<div class="sk-collection-searchable"><a href="https://youtu.be/abcdefghijk">', True),
     ('<div class="sk-collection-searchable"><a href="https://example.org/">', False),
     ('<p>See <a href="https://www.youtube.com/">YouTube</a></p>', False)],
)
def test_only_a_page_that_can_play_a_video_needs_the_script(body, needs):
    assert M.can_play(body) is needs


def _app():
    app = SimpleNamespace(settings={}, events=[], files=[])
    app.add_config_value = lambda name, usual, rebuild, types: app.settings.setdefault(name, (usual, rebuild, types))
    app.connect = lambda event, act: app.events.append((event, act))
    app.add_js_file = lambda name, **how: app.files.append((name, how))
    app.add_css_file = lambda name, **how: app.files.append((name, how))
    return app


def test_two_extensions_register_it_once():
    app = _app()
    M.setup_player(app)
    M.setup_player(app)
    assert app.settings == {"video_load": ("press", "env", [str])}
    assert [event for event, _act in app.events] == ["config-inited", "config-inited", "html-page-context"]
    assert app.files == []


def test_a_page_gets_the_script_before_the_one_of_the_galleries():
    app = _app()
    M._add_to_page(app, "a", "page.html", {"body": "<p>Text</p>"}, None)
    M._add_to_page(app, "a", "page.html", {}, None)
    assert app.files == []
    M._add_to_page(app, "b", "page.html", {"body": M.player_link(YOUTUBE, YOUTUBE)}, None)
    assert app.files == [(M.STYLE, {}), (M.SCRIPT, {"defer": "defer", "priority": 490})]


def test_the_folder_of_the_script_is_copied_once():
    of_the_site = ["_static"]
    config = SimpleNamespace(html_static_path=of_the_site)
    M._add_folder(None, config)
    M._add_folder(None, config)
    assert of_the_site == ["_static"]
    assert len(config.html_static_path) == 2
    folder = M.Path(config.html_static_path[1])
    assert (folder / M.SCRIPT).is_file()
    assert (folder / M.STYLE).is_file()


def test_a_setting_and_a_directive_know_the_same_ways():
    for way in M.WAYS:
        M._check(None, SimpleNamespace(video_load=way))
        assert LEAF_VIDEO_SPEC["load"](way) == way
    assert M.USUAL == M.WAYS[0] == "press"


@pytest.mark.parametrize("value", ["", "Press", "click", None, True])
def test_a_wrong_setting_says_what_is_right(value):
    with pytest.raises(ConfigError, match=r"video_load: .* must be one of press, page"):
        M._check(None, SimpleNamespace(video_load=value))
