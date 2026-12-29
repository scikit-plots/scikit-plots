"""The order in which a reader gets the parts of a record."""

from __future__ import annotations

import pytest

from .._registry import DETAIL_SECTIONS, detail_sections, page_order, topic_sections

PROMPT = {"title": "Glossary", "description": "Terms.", "empty_message": "None.", "instruction": "List the terms."}
PROMPTS = [{"id": "glossary", **PROMPT}, {"id": "feynman", **PROMPT}]
SKILLS = [{"id": "skill-check", **PROMPT}]


def record(*written, kind="topic"):
    return {"id": f"{kind}-a", "kind": kind, "related": [], "sections": [
        {"id": identity, "title": identity, "body": "Text.", "citations": [], "links": []} for identity in written]}


MEDIA_PARTS = ["page-media", "whiteboard", "video", "audio", "document"]


def parts(subject, prompts=PROMPTS, skills=SKILLS):
    return topic_sections(subject, prompts=prompts, skills=skills) if subject["kind"] == "topic" else detail_sections(subject)


def order(subject, **given):
    return [spec["id"] for spec in page_order(subject, parts(subject, **given))]


@pytest.mark.parametrize("written", [(), ("why", "glossary", "continue-learning", "summary", "what-it-is")])
def test_every_topic_has_the_same_order(written):
    # The JSON lists the parts in another order; it counts only for the texts written for this topic.
    own = [name for name in written if name in {"why", "what-it-is"}]
    assert order(record(*written)) == [
        "topic", "summary", *own, "page-media", "whiteboard", "video", "audio", "document", "topic-prompts", "glossary", "feynman",
        "skills", "skill-check", "open-problems", "continue-learning", "tweets", "hackernews"]


def test_the_texts_of_the_prompts_have_the_order_of_the_prompts():
    turned = order(record("glossary", "feynman"), prompts=PROMPTS[::-1])
    assert turned.index("feynman") < turned.index("glossary")


def test_a_site_without_prompts_or_skills_has_no_texts_of_them():
    assert order(record("summary"), prompts=(), skills=())[:9] == [
        "topic", "summary", "page-media", "whiteboard", "video", "audio", "document", "topic-prompts", "skills"]


@pytest.mark.parametrize("subject", [record("own", "summary", "glossary"), record("key-points", "notes", kind="source")])
def test_no_part_is_lost_or_shown_twice(subject):
    assert sorted(order(subject)) == sorted(spec["id"] for spec in parts(subject))


def test_another_record_keeps_its_own_order():
    assert order(record("key-points", "notes", "summary", kind="source")) == ["overview", "scope", "key-points", "related", "notes", "summary", *MEDIA_PARTS]
    assert order(record(kind="problem")) == ["statement", "background", "references", "related"]


@pytest.mark.parametrize("kind", sorted(DETAIL_SECTIONS))
def test_a_part_asks_only_for_what_a_reader_can_give(kind):
    for spec in detail_sections(record("notes", kind=kind)):
        if spec["kind"] == "media-group":  # A menu is never empty.
            continue
        assert spec["empty_message"], spec["id"]
        # A medium is generated, too, but in its studio.
        assert (spec["generation"]["mode"] == "chat" or spec["kind"] == "media") == ("generated" in spec["empty_message"]), spec["id"]


def test_the_media_of_a_source_have_its_name_and_never_take_the_place_of_a_text():
    specs = {spec["id"]: spec for spec in detail_sections(record(kind="source"))}
    assert [specs[name]["title"] for name in MEDIA_PARTS] == ["Media", "Whiteboard", "Source to Video (Beta)", "Source to Audio (Beta)", "Source to Document (Beta)"]
    assert "topic" not in " ".join(specs[name]["empty_message"] + specs[name]["description"] for name in MEDIA_PARTS).lower()
    # An author can have written a text with such a name before there were media.
    own = detail_sections(record("video", kind="source"))
    assert [(spec["title"], spec["kind"]) for spec in own if spec["id"] == "video"] == [("video", "text")]
    assert MEDIA_PARTS[0] not in {spec["id"] for spec in detail_sections(record(kind="problem"))}
