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
    assert order(record("key-points", "notes", "summary", kind="source")) == ["overview", "scope", "key-points", "related", "notes", "summary"]
    assert order(record(kind="problem")) == ["statement", "background", "references", "related"]


@pytest.mark.parametrize("kind", sorted(DETAIL_SECTIONS))
def test_a_part_asks_only_for_what_a_reader_can_give(kind):
    for spec in detail_sections(record("notes", kind=kind)):
        assert spec["empty_message"], spec["id"]
        assert (spec["generation"]["mode"] == "chat") == ("generated" in spec["empty_message"]), spec["id"]


@pytest.mark.parametrize("kind", ["source", "problem", "video"])
def test_only_a_topic_has_media_on_its_page(kind):
    """A source is there to track the real work that a site relies on."""
    assert not {"media", "media-group"} & {spec["kind"] for spec in detail_sections(record(kind=kind))}
    # An author can call a text of their own "video". It stays a text.
    assert [spec["kind"] for spec in detail_sections(record("video", "whiteboard", kind=kind)) if spec["id"] in {"video", "whiteboard"}] == ["text", "text"]
