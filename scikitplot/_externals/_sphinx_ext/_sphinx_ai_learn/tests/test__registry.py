"""The order in which a reader gets the parts of a record."""

from __future__ import annotations

import pytest

from .._registry import MEDIA, detail_sections, linked_kinds, page_order, reading_order, topic_sections

PROMPT = {"title": "Glossary", "description": "Terms.", "empty_message": "None.", "instruction": "List the terms."}
PROMPTS = [{"id": "glossary", **PROMPT}, {"id": "feynman", **PROMPT}]
SKILLS = [{"id": "skill-check", **PROMPT}]


def topic(*written, **more):
    return {"id": "topic-a", "kind": "topic", "related": [], "sections": [
        {"id": identity, "title": identity, "body": "Text.", "citations": [], "links": []} for identity in written], **more}


def page(subject, linked=(), prompts=PROMPTS, skills=SKILLS, makes=MEDIA):
    """Return the page as rows (group, what stands there, identifiers), and what is not on it."""
    specs = topic_sections(subject, prompts=prompts, skills=skills) if subject["kind"] == "topic" else detail_sections(subject)
    blocks, hidden = reading_order(subject, specs, set(linked), set(makes))
    rows = [(block["group"], part, [spec["id"] for spec in block[part]])
            for block in blocks for part in ("switches", "missing", "texts") if block[part]]
    return rows, [spec["id"] for spec in hidden]


def test_every_topic_has_the_same_order():
    # The JSON lists the parts in another order; it counts only for the texts written for this topic.
    subject = topic("why", "glossary", "continue-learning", "summary", "what-it-is")
    assert page(subject, linked=["audio", "problem"]) == ([
        ("", "texts", ["topic", "summary", "why", "what-it-is"]),
        ("media", "missing", ["whiteboard", "video", "document"]),
        ("media", "texts", ["audio"]),
        ("prompts", "switches", ["topic-prompts"]),
        ("prompts", "missing", ["feynman"]),
        ("prompts", "texts", ["glossary"]),
        ("skills", "switches", ["skills"]),
        ("skills", "missing", ["skill-check"]),
        ("", "texts", ["open-problems", "continue-learning"]),
    ], ["tweets", "hackernews"])


def test_what_is_missing_is_named_where_it_belongs():
    # Without a group of its own, a part says itself that it is missing. A reader can make
    # no open problem and no post, so the page does not promise them.
    rows, hidden = page(topic())
    assert rows[0] == ("", "texts", ["topic", "summary"])
    assert rows[1] == ("media", "missing", ["whiteboard", "video", "audio", "document"])
    assert rows[-1] == ("", "texts", ["continue-learning"])
    assert hidden == ["open-problems", "tweets", "hackernews"]


def test_the_texts_of_the_prompts_have_the_order_of_the_prompts():
    def texts(prompts):
        rows, _ = page(topic("glossary", "feynman"), prompts=prompts)
        return next(names for group, part, names in rows if (group, part) == ("prompts", "texts"))

    assert texts(PROMPTS) == ["glossary", "feynman"]
    assert texts(PROMPTS[::-1]) == ["feynman", "glossary"]


def test_a_medium_is_missing_only_where_a_reader_can_make_it():
    rows, hidden = page(topic("summary"), linked=["audio"], makes=["video"])
    assert [row for row in rows if row[0] == "media"] == [("media", "missing", ["video"]), ("media", "texts", ["audio"])]
    assert [name for name in hidden if name in MEDIA] == ["whiteboard", "document"]
    assert not [row for row in page(topic("summary"), makes=())[0] if row[0] == "media"]


def test_a_site_without_prompts_or_skills_has_no_switches():
    rows, hidden = page(topic("summary"), prompts=(), skills=())
    assert {group for group, _, _ in rows} == {"", "media"}
    assert hidden[:2] == ["topic-prompts", "skills"]


def test_a_part_is_there_when_it_has_a_text_a_link_or_a_record():
    posts = topic()
    posts["sections"] = [{"id": "tweets", "title": "Tweets", "body": "", "citations": [], "links": [{"title": "One", "url": "https://example.org"}]},
                         {"id": "glossary", "title": "Glossary", "body": " \n", "citations": [], "links": []}]
    rows, hidden = page(posts, linked=["problem", "audio"])
    assert ("media", "texts", ["audio"]) in rows
    assert ("prompts", "missing", ["glossary", "feynman"]) in rows
    assert rows[-1] == ("", "texts", ["open-problems", "continue-learning", "tweets"])
    assert hidden == ["hackernews"]


@pytest.mark.parametrize("written", [(), ("summary",), ("own", "summary", "glossary", "feynman", "skill-check")])
def test_no_part_is_lost_or_shown_twice(written):
    subject = topic(*written)
    every = [spec["id"] for spec in topic_sections(subject, prompts=PROMPTS, skills=SKILLS)]
    rows, hidden = page(subject)
    assert sorted([name for _, _, names in rows for name in names] + hidden) == sorted(every)
    # What a script knows of the page has the same order.
    ordered = [spec["id"] for spec in page_order(subject, topic_sections(subject, prompts=PROMPTS, skills=SKILLS))]
    assert [name for name in ordered if name in {row for _, part, names in rows for row in names if part == "texts"}] == [
        name for _, part, names in rows for name in names if part == "texts"]


def test_another_record_keeps_the_order_of_its_author_and_names_what_is_missing_at_its_end():
    source = topic("key-points", "notes", kind="source")
    assert page(source, linked=["topic"]) == ([("", "texts", ["key-points", "related", "notes"]), ("missing", "missing", ["overview", "scope"])], [])


def test_references_are_there_when_a_source_is():
    problem = topic("statement", kind="problem")
    assert "references" in page(problem)[1]
    assert "references" in page(problem, linked=["source"])[0][0][2]
    problem["sections"][0]["citations"] = [{"source_id": "source-a", "locator": "p. 1"}]
    assert "references" in page(problem)[0][0][2]


def test_records_are_linked_in_both_directions():
    kinds = linked_kinds([topic(related=["video-a", "gone"]), {"id": "video-a", "kind": "video", "related": []},
                          {"id": "problem-a", "kind": "problem", "related": ["topic-a"]}, {"id": "topic-b", "kind": "topic", "related": []}])
    assert kinds == {"topic-a": {"video", "problem"}, "video-a": {"topic"}, "problem-a": {"topic"}, "topic-b": set()}
