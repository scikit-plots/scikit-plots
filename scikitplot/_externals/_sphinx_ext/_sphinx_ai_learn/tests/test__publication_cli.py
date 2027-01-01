"""
The publication review bundle writes only inside its destination.

Notes
-----
These tests need no documentation site. A plan's file paths come from the
content tree; every one is joined to the destination, so one that names a
drive or a root on Windows is refused on every platform before any write.
"""

from __future__ import annotations

import json

import pytest

from .._publication_cli import _load_draft, _write_bundle
from .._schema import LearnValidationError


def _plan(files):
    return {
        "files": files,
        "deleted": [],
        "base_revision": "0" * 40,
        "revision": "1" * 40,
        "affected_ids": [],
        "routes": [],
    }


@pytest.mark.parametrize(
    "relative", ["C:x.json", "c:/x.json", "/x.json", "a/../../x.json", "a\\..\\..\\x.json"]
)
def test_a_plan_path_that_leaves_the_destination_is_refused(tmp_path, relative):
    destination = tmp_path / "bundle"
    with pytest.raises(LearnValidationError, match="unsafe file path"):
        _write_bundle(_plan({relative: b"{}\n"}), destination, "")
    assert not any(destination.rglob("*.json"))


def test_a_plan_path_inside_the_destination_is_written(tmp_path):
    destination = tmp_path / "bundle"
    manifest = _write_bundle(_plan({"topics/a.json": b"{}\n"}), destination, "")
    assert (destination / "topics" / "a.json").read_bytes() == b"{}\n"
    assert set(manifest["files"]) == {"topics/a.json"}


def test_a_draft_is_read_without_what_no_screen_shows(tmp_path):
    path = tmp_path / "draft.json"
    path.write_text(json.dumps({"title": "Owls\u200b", "sections": [{"body": "night\u00ad"}]}), encoding="utf-8")
    assert _load_draft(path) == {"title": "Owls", "sections": [{"body": "night"}]}
