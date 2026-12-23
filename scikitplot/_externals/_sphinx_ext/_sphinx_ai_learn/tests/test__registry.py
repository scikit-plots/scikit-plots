"""The order in which a reader gets the parts of a record."""

from __future__ import annotations

import pytest

from .._registry import detail_sections, linked_kinds, reading_order, topic_sections

PROMPT = {"title": "Glossary", "description": "Terms.", "empty_message": "None.", "instruction": "List the terms."}
PROMPTS = [{"id": "glossary", **PROMPT}, {"id": "feynman", **PROMPT}]
SKILLS = [{"id": "skill-check", **PROMPT}]


def topic(*written, **more):
    return {"id": "topic-a", "kind": "topic", "related": [], "sections": [
        {"id": identity, "title": identity, "body": "Text.", "citations": [], "links": []} for identity in written], **more}


def order(subject, linked=()):
    specs = topic_sections(subject, prompts=PROMPTS, skills=SKILLS) if subject["kind"] == "topic" else detail_sections(subject)
    return [[spec["id"] for spec in part] for part in reading_order(subject, specs, set(linked))]


def test_the_texts_of_a_topic_come_first_and_what_is_missing_last():
    # In the JSON of a topic the texts written for it are the last ones.
    article, missing, controls, hidden = order(topic("summary", "glossary", "continue-learning", "what-it-is", "why"), linked=["whiteboard"])
    assert article == ["topic", "summary", "what-it-is", "why", "whiteboard", "glossary", "continue-learning"]
    assert missing == ["video", "audio", "document", "feynman", "skill-check"]
    assert controls == ["topic-prompts", "skills"]
    # A reader can make none of these, so the page does not promise them.
    assert hidden == ["open-problems", "tweets", "hackernews"]


def test_a_part_is_there_when_it_has_a_text_a_link_or_a_record():
    posts = topic()
    posts["sections"] = [{"id": "tweets", "title": "Tweets", "body": "", "citations": [], "links": [{"title": "One", "url": "https://example.org"}]},
                         {"id": "summary", "title": "Summary", "body": " \n", "citations": [], "links": []}]
    article, missing, _, _ = order(posts, linked=["problem", "audio"])
    assert article == ["topic", "audio", "open-problems", "tweets"]
    assert missing[:2] == ["summary", "video"]


@pytest.mark.parametrize("written", [(), ("summary",), ("own", "summary", "glossary", "feynman", "skill-check")])
def test_no_part_is_lost_or_shown_twice(written):
    subject = topic(*written)
    every = [spec["id"] for spec in topic_sections(subject, prompts=PROMPTS, skills=SKILLS)]
    assert sorted(sum(order(subject), [])) == sorted(every)


def test_another_record_keeps_the_order_of_its_author():
    source = topic("key-points", "notes", kind="source")
    article, missing, controls, hidden = order(source, linked=["topic"])
    assert article == ["key-points", "related", "notes"]
    assert missing == ["overview", "scope"]
    assert (controls, hidden) == ([], [])


def test_references_are_there_when_a_source_is():
    problem = topic("statement", kind="problem")
    assert "references" in order(problem)[3]
    assert "references" in order(problem, linked=["source"])[0]
    problem["sections"][0]["citations"] = [{"source_id": "source-a", "locator": "p. 1"}]
    assert "references" in order(problem)[0]


def test_records_are_linked_in_both_directions():
    kinds = linked_kinds([topic(related=["video-a", "gone"]), {"id": "video-a", "kind": "video", "related": []},
                          {"id": "problem-a", "kind": "problem", "related": ["topic-a"]}, {"id": "topic-b", "kind": "topic", "related": []}])
    assert kinds == {"topic-a": {"video", "problem"}, "video-a": {"topic"}, "problem-a": {"topic"}, "topic-b": set()}
