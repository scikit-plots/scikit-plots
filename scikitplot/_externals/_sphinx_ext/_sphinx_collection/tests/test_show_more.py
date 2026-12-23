"""The setting of how a long list goes on (``show_more.py``).

What it does in the browser is tested in ``test_show_more_js.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("sphinx")

from sphinx.errors import ConfigError  # noqa: E402

from _sphinx_ext._sphinx_collection import show_more as M  # noqa: E402


@pytest.mark.parametrize("way", M.WAYS)
def test_a_directive_takes_every_way(way):
    assert M.show_more_option(f" {way} ") == way


@pytest.mark.parametrize("argument", [None, "", "Press", "endless", "press scroll"])
def test_a_directive_names_the_ways_when_it_does_not_know_one(argument):
    with pytest.raises(ValueError, match="press, scroll, press-then-scroll"):
        M.show_more_option(argument)


@pytest.mark.parametrize("value", [*M.WAYS, {}, {"topic": "scroll"}, {"*": "press", "topic": "scroll"}])
def test_a_setting_is_one_way_or_one_for_each_kind(value):
    M.check_show_more("some_setting", value, ("topic", "video"))


@pytest.mark.parametrize(
    ("value", "words"),
    [("endless", "'endless' must be one of press, scroll"), (None, "None must be"), (["press"], "must be one of"),
     ({"topics": "press"}, "'topics' is no kind of list. Choose from topic, video"), ({"video": "x"}, "'x' must be"),
     ({"*": 5}, "5 must be"), ({None: "press"}, "None is no kind")],
)
def test_a_wrong_setting_says_what_is_right(value, words):
    with pytest.raises(ConfigError, match=rf"some_setting: .*{words}"):
        M.check_show_more("some_setting", value, ("video", "topic"))


def test_a_setting_without_kinds_is_one_way():
    M.check_show_more("some_setting", "press")
    with pytest.raises(ConfigError, match="must be one of"):
        M.check_show_more("some_setting", {"*": "press"})


@pytest.mark.parametrize(
    ("value", "way"),
    [("press", "press"), ({}, M.USUAL), ({"video": "press"}, M.USUAL), ({"topic": "scroll", "*": "press"}, "scroll"), ({"*": "press"}, "press")],
)
def test_the_way_of_one_kind(value, way):
    assert M.way_of(value, "topic") == way


def test_two_extensions_load_the_script_once():
    events, files = [], []
    app = SimpleNamespace(connect=lambda event, act: events.append((event, act)), add_js_file=lambda name, **how: files.append((name, how)))
    M.setup_show_more(app)
    M.setup_show_more(app)
    assert files == [(M.SCRIPT, {"defer": "defer", "priority": 490})]
    ((event, act),) = events
    assert event == "config-inited"

    of_the_site = ["_static"]
    config = SimpleNamespace(html_static_path=of_the_site)
    act(app, config)
    assert of_the_site == ["_static"]
    mine, added = config.html_static_path
    assert mine == "_static"
    assert (M.Path(added) / M.SCRIPT).is_file()
