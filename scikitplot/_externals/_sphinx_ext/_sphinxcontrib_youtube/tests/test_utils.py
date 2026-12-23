"""Tests for ``utils.visit_video_node_html``: its arguments and their defaults."""

from __future__ import annotations

import inspect

import pytest
from docutils import nodes

from .. import utils


class _Translator:
    """The part of Sphinx's HTML translator that the visitor uses."""

    def __init__(self):
        self.body = []
        self.tags = []

    def starttag(self, node, tagname, **attrs):
        self.tags.append((tagname, attrs))
        return "<%s>" % tagname


def _node(**over):
    node = {
        "id": "abc",
        "aspect": None,
        "width": None,
        "height": None,
        "align": None,
        "url_parameters": "",
        "privacy_mode": None,
        "platform": "youtube",
        "platform_url": "https://embed.example/",
        "platform_url_privacy": "https://private.example/",
        "title": None,
        "load": "page",
    }
    return nodes.Element(**{**node, **over})


def _iframe(translator):
    return dict(translator.tags)["iframe"]


def test_privacy_mode_uses_the_nodes_privacy_url():
    t = _Translator()
    utils.visit_video_node_html(t, _node(privacy_mode=True))
    assert _iframe(t)["src"] == "https://private.example/abc"
    t = _Translator()
    utils.visit_video_node_html(t, _node())
    assert _iframe(t)["src"] == "https://embed.example/abc"


def test_an_explicit_privacy_url_takes_precedence():
    # Upstream overwrote this argument with the node's value, so it never
    # had an effect.
    t = _Translator()
    utils.visit_video_node_html(t, _node(privacy_mode=True), platform_url_privacy="https://given.example/")
    assert _iframe(t)["src"] == "https://given.example/abc"


def test_an_explicit_privacy_url_is_unused_without_privacy_mode():
    t = _Translator()
    utils.visit_video_node_html(t, _node(), platform_url_privacy="https://given.example/")
    assert _iframe(t)["src"] == "https://embed.example/abc"


def test_additional_attributes_reach_the_iframe_and_default_to_none():
    assert inspect.signature(utils.visit_video_node_html).parameters["additional_attr"].default is None
    t = _Translator()
    utils.visit_video_node_html(t, _node(), additional_attr={"referrerpolicy": "no-referrer"})
    assert _iframe(t)["referrerpolicy"] == "no-referrer"
    t = _Translator()
    utils.visit_video_node_html(t, _node())
    assert "referrerpolicy" not in _iframe(t)


def test_the_callers_attributes_are_not_changed():
    given = {"referrerpolicy": "no-referrer"}
    utils.visit_video_node_html(_Translator(), _node(), additional_attr=given)
    assert given == {"referrerpolicy": "no-referrer"}


@pytest.mark.parametrize("bad", [["referrerpolicy"], "referrerpolicy=no-referrer", 1])
def test_a_non_mapping_is_refused(bad):
    with pytest.raises(TypeError, match="additional_attr must be a mapping"):
        utils.visit_video_node_html(_Translator(), _node(), additional_attr=bad)
