"""
Toctree entries of AI Learn pages: a safe docname or an external https link.

Notes
-----
These tests need no documentation site, so they run in the library checkout
too (``test__materialize.py`` runs against a site's content and skips
without one). The link is written verbatim into a generated toctree, so every
refusal below is a way out of that one line.
"""

from __future__ import annotations

import pytest

from .._materialize import MAX_EXTERNAL_LINK, _toctree_entry, is_external_link
from .._schema import LearnValidationError

WHERE = "index.json.children"


@pytest.mark.parametrize(
    "value",
    [
        "https://sphinx-ai-learn-template.readthedocs.io/en/latest/index.html",
        "https://docs.example.org",
        "https://docs.example.org:8443/a/b?x=1&y=2#part",
        "https://docs.example.org/%7Euser/page_(1)",
    ],
)
def test_external_https_links_are_kept_byte_for_byte(value):
    assert is_external_link(value)
    assert _toctree_entry(value, WHERE) == value


@pytest.mark.parametrize("value", ["topics/index", "new", "a/b-c/d_e"])
def test_docnames_are_still_accepted(value):
    assert not is_external_link(value)
    assert _toctree_entry(value, WHERE) == value


@pytest.mark.parametrize(
    "value",
    [
        "http://docs.example.org/",
        "https://user@docs.example.org/",
        "https://user:pass@docs.example.org/",
        "https:///docs",
        "https://localhost/",
        "https://docs.example.org:99999/",
        "https://docs.example.org:x/",
        "https://exa_mple.org/",
        "https://-docs.example.org/",
        "https://Docs.Example.org/",
        "https://docs.example.org/a b",
        "https://docs.example.org/a\n.. include:: /etc/passwd",
        "https://docs.example.org/a\r",
        "https://docs.example.org/a\t",
        "https://docs.example.org/<x>",
        "https://docs.example.org/`x`",
        "https://docs.example.org/\"x\"",
        "https://docs.example.org/a\\b",
        "https://docs.example.org/a " ,
        "https://docs.example.org/" + "a" * MAX_EXTERNAL_LINK,
        "javascript:alert(1)",
        "//docs.example.org/",
        "Label <topics/index>",
        "../secret",
        "/abs",
        "topics/index.rst",
        "",
        None,
        5,
    ],
)
def test_everything_else_is_refused_with_one_message(value):
    with pytest.raises(LearnValidationError, match=r"index\.json\.children contains an unsafe docname or link"):
        _toctree_entry(value, WHERE)
