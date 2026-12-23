"""AI Learn finds its files with its own copy of the rule for places."""

from __future__ import annotations

from pathlib import Path

from .. import _stores


def test_the_copy_is_the_one_of_page_feedback():
    here = Path(_stores.__file__)
    original = here.parents[1] / "_sphinx_feedback" / here.name
    assert here.read_bytes() == original.read_bytes(), "run sync_page_feedback_runtime.py"


def test_the_setting_of_a_site_names_a_store_for_every_kind():
    found = _stores.media_stores({"site": "https://github.com/lab/course", "audio": ["huggingface", "github"]})
    assert set(found) == set(_stores.KINDS)
    assert [store.repository for store in found["audio"]] == ["lab/course-audio", "lab/course-audio-backup"]
