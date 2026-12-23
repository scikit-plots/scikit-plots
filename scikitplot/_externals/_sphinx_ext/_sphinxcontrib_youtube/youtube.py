# scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube/youtube.py
#
# fmt: off
# ruff: noqa
# ruff: noqa: PGH004
# flake8: noqa
# pylint: skip-file
# mypy: ignore-errors
# type: ignore
#
# Authors: Dr David Ham, Chris Pickel and others
# SPDX-License-Identifier: BSD-3-Clause

"""Directive dedicated to the youtube platform."""

from urllib.parse import parse_qsl, urlencode

from . import utils


class youtube(utils.video):
    """Empty video node class."""

    pass


class YouTube(utils.Video):
    """Custom version of the Video Directive."""

    _node = youtube
    _thumbnail_url = "https://i3.ytimg.com/vi/{}/maxresdefault.jpg"
    _platform = "youtube"
    _platform_url = "https://youtu.be/"


def watch_link(node):
    """Return the address of the video for people, from the second at which the player starts."""
    start = dict(parse_qsl(node["url_parameters"].lstrip("?"))).get("start")
    return "https://youtu.be/" + node["id"] + ("?" + urlencode({"t": start}) if start else "")


def visit_youtube_node(self, node):
    """Custom html visit node."""
    privacy = "https://www.youtube-nocookie.com/embed/"
    embed = "https://www.youtube.com/embed/"
    node["platform_url"] = privacy if utils._privacy_enabled(node.get("privacy_mode")) else embed
    return utils.visit_video_node_html(
        self,
        node,
        additional_attr={"referrerpolicy": "strict-origin-when-cross-origin"},
        link=watch_link(node),
    )


_NODE_VISITORS = utils._NODE_VISITORS.copy()
_NODE_VISITORS.update(html=(visit_youtube_node, utils.depart_video_node))
