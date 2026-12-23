"""
The docs build counts reviewed event files, exactly as the providers store them.

Notes
-----
Every fixture writes events with :func:`repository_event_bytes` at the path
:func:`page_digest` gives, the same bytes and layout the git and GitHub
providers write after a review is merged.
"""

from __future__ import annotations

import os

import pytest

from .. import _aggregate
from .._aggregate import count_event_files, iter_event_files, read_event_file
from .._contracts import (
    build_feedback_event,
    page_digest,
    parse_feedback_request,
    repository_event_bytes,
)


def event(digit="1", *, site_id="docs", channel="dev", page_id="guide/install", rating=1, **extra):
    payload = {
        "contract": "page.feedback-request.v2",
        "channel": channel,
        "action": "submit",
        "site_id": site_id,
        "page_id": page_id,
        "feedback_id": "feedback-" + digit * 48,
        "rating": rating,
        "mode": "quick" if rating in (-1, 1) else "detailed",
        "contributor": {"display_name": ""},
        **extra,
    }
    return build_feedback_event(parse_feedback_request(payload))


def store(root, *events):
    """Write *events* where a provider would, and return their paths."""
    paths = []
    for item in events:
        bucket = page_digest(item["site_id"], item["page_id"])
        path = root / "pages" / bucket / f"{item['feedback']['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(repository_event_bytes(item))
        paths.append(path)
    return paths


def test_events_are_tallied_per_page_with_exact_sign_counts(tmp_path):
    store(
        tmp_path,
        event("1", rating=2),
        event("2", rating=-1),
        event("3", rating=0),
        event("4", page_id="index", rating=5),
    )
    counted = count_event_files(tmp_path, site_id="docs", channel="dev")
    assert counted.pages == {
        "guide/install": {
            "count": 3,
            "score": 1,
            "positive_count": 1,
            "negative_count": 1,
            "neutral_count": 1,
        },
        "index": {
            "count": 1,
            "score": 5,
            "positive_count": 1,
            "negative_count": 0,
            "neutral_count": 0,
        },
    }
    assert (counted.files, counted.counted, counted.skipped) == (4, 4, 0)


def test_other_sites_channels_and_revisions_are_skipped_not_counted(tmp_path):
    store(
        tmp_path,
        event("1"),
        event("2", site_id="other"),
        event("3", channel="0.5"),
        event("4", page_revision="rev-1"),
    )
    counted = count_event_files(tmp_path, site_id="docs", channel="dev")
    assert counted.pages["guide/install"]["count"] == 2
    assert (counted.files, counted.counted, counted.skipped) == (4, 2, 2)
    pinned = count_event_files(tmp_path, site_id="docs", channel="dev", page_revision="rev-1")
    assert pinned.pages["guide/install"]["count"] == 1


def test_a_folder_that_does_not_exist_holds_no_events(tmp_path):
    counted = count_event_files(tmp_path / "_feedback" / "0.6", site_id="docs", channel="0.6")
    assert counted.pages == {}
    assert counted.files == 0


def test_files_outside_the_provider_layout_are_ignored(tmp_path):
    store(tmp_path, event("1"))
    (tmp_path / "README.md").write_text("reviewed feedback\n", encoding="utf-8")
    (tmp_path / "aggregate.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pages" / "not-a-digest").mkdir()
    (tmp_path / "pages" / "not-a-digest" / ("feedback-" + "9" * 48 + ".json")).write_text(
        "{}", encoding="utf-8"
    )
    assert count_event_files(tmp_path, site_id="docs", channel="dev").files == 1


def test_counting_is_deterministic(tmp_path):
    store(tmp_path, *(event(d, page_id=f"p/{d}") for d in "52413"))
    first = list(iter_event_files(tmp_path))
    assert first == sorted(first)
    assert list(count_event_files(tmp_path, site_id="docs", channel="dev").pages) == [
        f"p/{d}" for d in "12345"
    ]


def test_an_invalid_event_file_stops_the_count(tmp_path):
    (path,) = store(tmp_path, event("1"))
    path.write_text('{"contract": "page.feedback-event.v1"}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid feedback event file"):
        count_event_files(tmp_path, site_id="docs", channel="dev")


def test_a_misfiled_event_stops_the_count(tmp_path):
    (path,) = store(tmp_path, event("1"))
    wrong = path.parent.parent / ("0" * 24) / path.name
    wrong.parent.mkdir()
    path.rename(wrong)
    with pytest.raises(ValueError, match="is not where its site, page and id put it"):
        count_event_files(tmp_path, site_id="docs", channel="dev")


def test_an_event_under_another_name_stops_the_count(tmp_path):
    (path,) = store(tmp_path, event("1"))
    path.rename(path.with_name("feedback-" + "2" * 48 + ".json"))
    with pytest.raises(ValueError, match="is not where"):
        count_event_files(tmp_path, site_id="docs", channel="dev")


def test_a_feedback_id_stored_twice_stops_the_count(tmp_path):
    # The same id on two pages: each file is where its content says, so only
    # the id check finds it.
    store(tmp_path, event("1"), event("1", page_id="index"))
    with pytest.raises(ValueError, match="stored twice"):
        count_event_files(tmp_path, site_id="docs", channel="dev")


def test_an_oversized_event_file_is_refused_before_it_is_read(tmp_path, monkeypatch):
    (path,) = store(tmp_path, event("1"))
    monkeypatch.setattr(_aggregate, "MAX_EVENT_FILE_BYTES", path.stat().st_size - 1)
    with pytest.raises(ValueError, match="larger than"):
        read_event_file(path)


def test_more_event_files_than_the_limit_stop_the_count(tmp_path, monkeypatch):
    store(tmp_path, event("1"), event("2"), event("3"))
    monkeypatch.setattr(_aggregate, "MAX_EVENT_FILES", 2)
    with pytest.raises(ValueError, match="more than 2 events"):
        count_event_files(tmp_path, site_id="docs", channel="dev")


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_a_symbolic_link_below_the_folder_stops_the_count(tmp_path):
    outside = tmp_path / "outside"
    store(outside, event("1"))
    root = tmp_path / "root"
    (root / "pages").mkdir(parents=True)
    bucket = next((outside / "pages").iterdir())
    try:
        (root / "pages" / bucket.name).symlink_to(bucket, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(ValueError, match="symbolic link"):
        count_event_files(root, site_id="docs", channel="dev")


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_a_symbolic_link_as_the_folder_stops_the_count(tmp_path):
    store(tmp_path / "real", event("1"))
    link = tmp_path / "link"
    try:
        link.symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(ValueError, match="symbolic link"):
        count_event_files(link, site_id="docs", channel="dev")


def test_a_file_in_place_of_the_folder_stops_the_count(tmp_path):
    path = tmp_path / "events"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="not a folder"):
        count_event_files(path, site_id="docs", channel="dev")


@pytest.mark.parametrize(
    "kwargs", [{"site_id": "../docs", "channel": "dev"}, {"site_id": "docs", "channel": "Dev"}]
)
def test_an_invalid_scope_is_refused(tmp_path, kwargs):
    with pytest.raises(ValueError):
        count_event_files(tmp_path, **kwargs)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_a_broken_link_as_the_folder_is_not_mistaken_for_no_events(tmp_path):
    link = tmp_path / "link"
    try:
        link.symlink_to(tmp_path / "gone", target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(ValueError, match="symbolic link"):
        count_event_files(link, site_id="docs", channel="dev")


def test_a_rating_and_its_reason_are_one_reader(tmp_path):
    store(
        tmp_path,
        event("1", rating=-1),
        event("2", rating=-1, mode="reason", about="feedback-" + "1" * 48, comment="The link is dead."),
    )
    counted = count_event_files(tmp_path, site_id="docs", channel="dev")
    assert counted.pages["guide/install"]["count"] == 1
    assert counted.pages["guide/install"]["score"] == -1
    assert (counted.files, counted.counted, counted.reasons) == (2, 1, 1)
