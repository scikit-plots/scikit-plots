"""A video loads after a press: what the directives write for it.

The link itself is tested in ``_sphinx_collection/tests/test_player.py``, what it does
in ``test_player_js.py`` there.
"""

from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from .. import youtube

ID = "dQw4w9WgXcQ"


@pytest.fixture
def build(tmp_path, sphinx_test_app):
    """Build pages with the extension alone; returns {name: soup} and the warnings."""

    def run(conf="", **pages):
        source = tmp_path / "src"
        source.mkdir()
        extension = __package__.rsplit(".", 1)[0]
        (source / "conf.py").write_text(f"extensions = [{extension!r}]\nexclude_patterns = []\n{conf}\n", encoding="utf-8")
        for name, text in {"index": "", **pages}.items():
            (source / f"{name}.rst").write_text(f":orphan:\n\nTitle\n=====\n\n{text}\n", encoding="utf-8")
        app, out = sphinx_test_app(source, tmp_path / "out")
        try:
            app.builder.build_all()
            told = app.warning.getvalue()
        finally:
            app.cleanup()
        return {name: BeautifulSoup((out / f"{name}.html").read_text(encoding="utf-8"), "html.parser") for name in pages}, told

    return run


def test_every_directive_writes_a_link_that_waits(build):
    pages, told = build(index=f"""
.. youtube:: https://www.youtube.com/watch?v={ID}&t=1m5s
   :title: Trees & <b>leaves</b>

.. youtube:: {ID}
   :privacy_mode:
   :url_parameters: ?rel=0

.. vimeo:: 148751763

.. peertube:: abc
   :instance: video.example.org
   :title: A film
""")
    assert told == ""
    assert pages["index"].select("iframe") == []
    links = pages["index"].select(".video_wrapper > a.sk-player")
    assert [(link["data-frame"], link["href"], link.select_one(".sk-player-title").text, link.select_one(".sk-player-source").text)
            for link in links] == [
        (f"https://www.youtube.com/embed/{ID}?start=65", f"https://youtu.be/{ID}?t=65", "Trees & <b>leaves</b>", "Plays from YouTube"),
        (f"https://www.youtube-nocookie.com/embed/{ID}?rel=0", f"https://youtu.be/{ID}", "Video", "Plays from YouTube"),
        ("https://player.vimeo.com/video/148751763", "https://player.vimeo.com/video/148751763", "Video", "Plays from Vimeo"),
        ("https://video.example.org/videos/embed/abc", "https://video.example.org/w/abc", "A film", "Plays from video.example.org"),
    ]


def test_a_video_has_the_name_of_its_card(build):
    """It is shown once, and whoever listens hears it with the link too."""
    card = ".. card:: Oak\n\n   Words.\n\n   .. youtube:: {}\n".format(ID)
    pages, told = build(
        'extensions += ["sphinx_design"]',
        waits=f"{card}\n.. card::\n\n   .. youtube:: {ID}\n      :title: Ash\n\n{card}      :title: Bark\n\n{card}      :title: Oak\n",
        loads=card + "      :load: page\n")
    assert told == ""
    assert [(title.text, "sk-player-told" in title["class"]) for title in pages["waits"].select(".sk-player-title")] == [
        ("Oak", True), ("Ash", False), ("Bark", False), ("Oak", True)]
    assert pages["loads"].iframe["title"] == "Oak"


def test_the_link_has_the_place_of_the_player(build):
    text = f".. youtube:: {ID}\n   :load: {{}}\n\n.. youtube:: {ID}\n   :load: {{}}\n   :height: 200px\n   :align: center\n"
    pages, _told = build(waits=text.format("press", "press"), loads=text.format("page", "page"))
    waits, loads = (pages[name].select(".video_wrapper") for name in ("waits", "loads"))
    assert [box.attrs for box in waits] == [box.attrs for box in loads]
    assert [box.a["style"] for box in waits] == [box.iframe["style"] for box in loads]
    assert "height: 200px" in waits[1].a["style"]


def test_the_site_or_one_directive_can_load_it_with_the_page(build):
    pages, told = build(
        'video_load = "page"', site=f".. youtube:: {ID}\n   :title: Trees\n", one=f".. youtube:: {ID}\n   :load: press\n")
    assert told == ""
    frame = pages["site"].select_one(".video_wrapper > iframe")
    assert (frame["src"], frame["title"], frame["loading"]) == (f"https://www.youtube.com/embed/{ID}", "Trees", "lazy")
    assert pages["site"].select("a.sk-player") == []
    assert pages["one"].select("iframe") == []
    assert len(pages["one"].select("a.sk-player")) == 1


def test_only_a_page_with_such_a_link_loads_the_script(build):
    pages, _told = build(video=f".. youtube:: {ID}\n", loads=f".. youtube:: {ID}\n   :load: page\n", text="Words.\n")

    def loaded(name):
        page = pages[name]
        return [tag.get("src") or tag["href"] for tag in page.select("script[src], link[rel=stylesheet]")
                if "sk-player" in (tag.get("src") or tag["href"])]

    assert [address.split("?")[0] for address in loaded("video")] == ["_static/sk-player.css", "_static/sk-player.js"]
    assert loaded("loads") == loaded("text") == []


@pytest.mark.parametrize("directive", ["youtube", "vimeo", "peertube"])
def test_a_wrong_way_is_an_error_with_a_line(build, directive):
    _pages, told = build(index=f".. {directive}:: {ID}\n   :load: later\n")
    assert "index.rst:6: ERROR" in told
    assert "use press or page" in told


@pytest.mark.parametrize(
    ("parameters", "second"),
    [("", ""), ("?rel=0", ""), ("?start=42", "?t=42"), ("?rel=0&start=42&end=50", "?t=42"), ("?start=", ""), ("?start=a%26b", "?t=a%26b")],
)
def test_the_link_to_youtube_begins_where_the_player_does(parameters, second):
    assert youtube.watch_link({"id": ID, "url_parameters": parameters}) == f"https://youtu.be/{ID}{second}"
