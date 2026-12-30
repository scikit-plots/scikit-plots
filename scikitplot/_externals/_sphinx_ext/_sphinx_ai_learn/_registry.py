# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_registry.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""AI Learn section structure and generation policy.

Canonical content and reusable interaction definitions live in JSON.  This module
owns only renderer policy that must remain Python code: fixed structural sections,
generation capabilities, and detail-page section shapes.
"""

from __future__ import annotations

AI_SECTION_WORKFLOW = "learn.section-generation.v2"


PROMPT_GENERATION_CONTRACT = """

Generation contract:
- Rebuild this section from the canonical topic record and the currently available source records on every run; do not append to or repair a previous generated answer.
- Keep the requested heading/list structure stable for equivalent inputs so repeated runs remain easy to compare.
- Use source-grounded facts first, label synthesis or inference explicitly, and never invent citations, quotations, metrics, experiments, or missing source detail.
- If the available sources cannot support a requested point, state that the source evidence is insufficient instead of filling the gap with a guess.
- Treat generated text as a replaceable draft: the same canonical inputs should yield structurally equivalent output, and newer evidence should replace stale claims rather than accumulate beside them.
"""

#: How every topic asks for its next questions, whoever writes them: a section draft (*Generate Now*) or
#: ``questions.js``. One skill for all topics, so the lists have one form and can be compared.
NEXT_QUESTIONS_SKILL = "next-questions"
NEXT_QUESTIONS = """Write questions that a reader of this page would ask next.

- Each question stands alone: it names its subject, so it is understood without the page.
- Ask one thing in one sentence of at most 25 words, and end it with a question mark.
- Begin with what the page explains, then go on to why, when and how, to a comparison, to limits, and to use.
- Do not ask what the page answers in one sentence, and never ask the same thing twice in other words.
- Take names and terms from the page. Do not claim anything in a question that the page does not say.
- Return a plain list: one question in a line that begins with "- ". No heading, no numbers, no answers, no other text.
- Unless a number is asked for, write five questions."""

# Prompt-specific sections are injected from canonical topic-prompt JSON.  Keeping
# only fixed sections here prevents a second prompt registry from drifting away
# from the repository content tree.
TOPIC_SECTIONS_BEFORE_PROMPTS = (
    ("topic", "Topic", 2, "overview", "Define the question and its scope."),
    # The first part of every page is made in one way only: here, with the button of this part.
    (
        "summary",
        "Overview",
        2,
        "text",
        "Bring the main ideas and their evidence together.",
    ),
    (
        "video",
        "Topic to Video (Beta)",
        3,
        "media",
        "Turn the topic into a narrated explanation.",
    ),
    (
        "audio",
        "Topic to Audio (Beta)",
        3,
        "media",
        "Listen to a concise spoken explanation of the topic.",
    ),
    (
        "document",
        "Topic to Document (Beta)",
        3,
        "media",
        "Turn the topic into a durable written learning artifact.",
    ),
    (
        "whiteboard",
        "Whiteboard",
        3,
        "media",
        "Make the relationships visible.",
    ),
)

#: The menu above the media of a page. No JSON lists it: a page that has a medium has the menu.
MEDIA_GROUP = (
    "page-media",
    "Media",
    2,
    "media-group",
    "Make something from this page, or see what others made.",
)

TOPIC_PROMPT_GROUP = (
    "topic-prompts",
    "Topic Prompts",
    2,
    "prompt-group",
    "Explore the topic from different angles.",
)

TOPIC_SKILL_GROUP = (
    "skills",
    "Skills",
    2,
    "skill-group",
    "Apply reusable learning and evidence workflows to this topic.",
)

TOPIC_SECTIONS_AFTER_INTERACTIONS = (
    (
        "open-problems",
        "Open Problems",
        2,
        "problems",
        "Explore questions that still need evidence or a solution.",
    ),
    (
        "continue-learning",
        "Continue Learning",
        2,
        "text",
        "Find the next questions and sources to explore.",
    ),
    ("tweets", "Tweets", 2, "social", "Collect relevant posts with links and context."),
    (
        "hackernews",
        "HackerNews",
        2,
        "social",
        "Collect relevant Hacker News discussions with links and context.",
    ),
)

#: The media, in the order of a page: what is taken in at a glance comes first.
MEDIA = ("whiteboard", "video", "audio", "document")
#: The records that a medium can be made from, and what their titles call them.
MEDIA_FROM = {"topic": "Topic", "source": "Source"}

TOPIC_EMPTY_MESSAGES = {
    "summary": "No one has generated an overview of this topic yet.",
    "video": "No one has generated a video about this topic yet.",
    "audio": "No one has generated an audio explanation for this topic yet.",
    "document": "No one has generated a document about this topic yet.",
    "whiteboard": "No one has generated a whiteboard explanation for this topic yet.",
    "open-problems": (
        "We haven't generated a list of open problems mentioned in this topic yet."
    ),
    "continue-learning": "We haven't generated follow-up questions for this topic yet.",
    "tweets": "No relevant tweets have been added for this topic yet.",
    "hackernews": (
        "No relevant Hacker News discussions have been added for this topic yet."
    ),
}


def _generation_policy(
    subject_kind,
    section_id,
    section_kind,
    title,
    description,
    *,
    prompts=(),
    skills=(),
):
    """Declare which sections may receive an AI-authored private draft."""
    if subject_kind == "topic":
        if section_kind != "text":
            reasons = {
                "media": "Media generation belongs to its dedicated generation studio.",
                "problems": (
                    "Open-problem cards are catalog records, not generated prose."
                ),
                "social": (
                    "Social/feed sections must come from real linked records, not synthetic posts."
                ),
                "media-group": (
                    "The menu of the media is a navigation control, not generated content."
                ),
                "prompt-group": (
                    "Prompt groups are navigation controls, not generated content."
                ),
                "skill-group": (
                    "Skill groups are navigation controls, not generated content."
                ),
                "overview": "The text of a topic belongs to its overview.",
            }
            return {
                "mode": "none",
                "reason": reasons.get(
                    section_kind,
                    "This section is not AI-draftable.",
                ),
            }
        if section_id == "continue-learning":
            return {
                "mode": "chat",
                "workflow_id": AI_SECTION_WORKFLOW,
                "skill": NEXT_QUESTIONS_SKILL,
                "agent": "learning-section-agent",
                "instruction": NEXT_QUESTIONS,
            }
        prompt = next((row for row in prompts if row["id"] == section_id), None)
        skill_definition = next(
            (row for row in skills if row["id"] == section_id), None
        )
        if prompt is not None and skill_definition is not None:
            raise ValueError(f"duplicate topic interaction identifier: {section_id}")
        interaction = prompt or skill_definition
        return {
            "mode": "chat",
            "workflow_id": AI_SECTION_WORKFLOW,
            "skill": (
                "topic-prompt:" + section_id
                if prompt
                else ("skill:" + section_id if skill_definition else "topic-synthesis")
            ),
            "agent": (
                "learning-skill-agent" if skill_definition else "learning-section-agent"
            ),
            "instruction": (
                interaction["instruction"].rstrip() + PROMPT_GENERATION_CONTRACT
                if interaction
                else description
            ),
        }

    blocked = {
        "problem": {
            "references": (
                "References are evidence-owned and must point to real Source records."
            ),
            "related": (
                "Related topics come from the catalog graph, not generated prose."
            ),
        },
        "video": {
            "transcript": (
                "Transcripts are media-derived and must not be hallucinated by a text model."
            ),
            "evidence": (
                "Sources are evidence-owned and must point to real Source records."
            ),
        },
        "audio": {
            "transcript": (
                "Transcripts are media-derived and must not be hallucinated by a text model."
            ),
            "evidence": (
                "Sources are evidence-owned and must point to real Source records."
            ),
        },
        "document": {
            "evidence": (
                "Sources are evidence-owned and must point to real Source records."
            ),
        },
        "whiteboard": {
            "evidence": (
                "Sources are evidence-owned and must point to real Source records."
            ),
        },
        "source": {
            "related": (
                "Related topics come from the catalog graph, not generated prose."
            ),
        },
    }
    reason = blocked.get(subject_kind, {}).get(section_id)
    if reason:
        return {"mode": "none", "reason": reason}
    skill = {
        "problem": "problem-analysis",
        "video": (
            "video-explanation" if section_id == "description" else "video-script-draft"
        ),
        "audio": "audio-explanation",
        "document": "document-synthesis",
        "whiteboard": "visual-explanation",
        "source": "source-synthesis",
    }.get(subject_kind, "record-synthesis")
    agent = {
        "problem": "problem-analysis-agent",
        "video": (
            "media-explanation-agent"
            if section_id == "description"
            else "script-drafting-agent"
        ),
        "audio": "media-explanation-agent",
        "document": "document-analysis-agent",
        "whiteboard": "visual-explanation-agent",
        "source": "source-analysis-agent",
    }.get(subject_kind, "learning-section-agent")
    return {
        "mode": "chat",
        "workflow_id": AI_SECTION_WORKFLOW,
        "skill": skill,
        "agent": agent,
        "instruction": description,
    }


def _section_spec(row, *, prompts=(), skills=()):
    item = dict(zip(("id", "title", "level", "kind", "description"), row))
    item["generation"] = _generation_policy(
        "topic",
        item["id"],
        item["kind"],
        item["title"],
        item["description"],
        prompts=prompts,
        skills=skills,
    )
    item["empty_message"] = TOPIC_EMPTY_MESSAGES.get(item["id"], "")
    return item


def topic_sections(subject=None, *, prompts=(), skills=()):
    """Return canonical Topic structure with JSON-defined interactions inserted."""
    prompts = tuple(prompts or ())
    skills = tuple(skills or ())
    result = [
        _section_spec(row, prompts=prompts, skills=skills)
        for row in TOPIC_SECTIONS_BEFORE_PROMPTS
    ]
    result.append(_section_spec(MEDIA_GROUP, prompts=prompts, skills=skills))
    result.append(_section_spec(TOPIC_PROMPT_GROUP, prompts=prompts, skills=skills))
    result.extend(
        {
            "id": prompt["id"],
            "title": prompt["title"],
            "level": 3,
            "kind": "text",
            "description": prompt["description"],
            "empty_message": prompt["empty_message"],
            "generation": _generation_policy(
                "topic",
                prompt["id"],
                "text",
                prompt["title"],
                prompt["description"],
                prompts=prompts,
                skills=skills,
            ),
        }
        for prompt in prompts
    )
    result.append(_section_spec(TOPIC_SKILL_GROUP, prompts=prompts, skills=skills))
    result.extend(
        {
            "id": skill["id"],
            "title": skill["title"],
            "level": 3,
            "kind": "text",
            "description": skill["description"],
            "empty_message": skill["empty_message"],
            "generation": _generation_policy(
                "topic",
                skill["id"],
                "text",
                skill["title"],
                skill["description"],
                prompts=prompts,
                skills=skills,
            ),
        }
        for skill in skills
    )
    result.extend(
        _section_spec(row, prompts=prompts, skills=skills)
        for row in TOPIC_SECTIONS_AFTER_INTERACTIONS
    )

    content = {s["id"]: s for s in (subject or {}).get("sections", [])}
    known = {s["id"] for s in result}
    result.extend(
        {
            "id": section["id"],
            "title": section["title"],
            "level": 2,
            "kind": "text",
            "description": "Explore this part of the topic.",
            "own": True,
            "empty_message": (
                "Explore this part of the topic. This section has not been generated yet."
            ),
            "generation": _generation_policy(
                "topic",
                section["id"],
                "text",
                section["title"],
                "Explore this part of the topic.",
                prompts=prompts,
                skills=skills,
            ),
        }
        for section in content.values()
        if section["id"] not in known
    )
    return result


def media_sections(kind):
    """
    Return the menu of the media and its media for a record that is no topic.

    Parameters
    ----------
    kind : str
        The kind of the record.

    Returns
    -------
    list of dict
        Nothing for a record that no medium is made from (:data:`MEDIA_FROM`).

    Notes
    -----
    **User note** -- They are on every page of a source at once, and no JSON lists them. What was
    made from the source stands in them by itself.
    """
    if kind == "topic" or kind not in MEDIA_FROM:
        return []
    rows = {row[0]: row for row in TOPIC_SECTIONS_BEFORE_PROMPTS}
    result = []
    for row in (MEDIA_GROUP, *(rows[name] for name in MEDIA)):
        item = _section_spec(row)
        item["title"] = item["title"].replace("Topic to", f"{MEDIA_FROM[kind]} to")
        for key in ("description", "empty_message"):
            item[key] = item[key].replace("topic", MEDIA_FROM[kind].lower())
        result.append(item)
    return result


DETAIL_SECTIONS = {
    "problem": (
        ("statement", "Statement"),
        ("background", "Background"),
        ("references", "References"),
        ("related", "Related Topics"),
    ),
    "video": (
        ("description", "About this video"),
        ("script", "Script"),
        ("transcript", "Transcript"),
        ("evidence", "Sources"),
    ),
    "audio": (
        ("description", "About this audio"),
        ("transcript", "Transcript"),
        ("evidence", "Sources"),
    ),
    "document": (
        ("description", "About this document"),
        ("content", "Content overview"),
        ("evidence", "Sources"),
    ),
    "whiteboard": (("description", "Visual explanation"), ("evidence", "Sources")),
    "source": (
        ("overview", "Overview"),
        ("scope", "Scope"),
        ("key-points", "Key Points"),
        ("related", "Related Topics"),
    ),
}


def canonical_detail_section_id(kind, section_id):
    """Return a section ID unchanged; the JSON-first tree has no legacy aliases."""
    return section_id


#: What a part of another record says while it is empty. A reader can write all others.
DETAIL_EMPTY_MESSAGES = {
    "related": "No related topics are linked yet.",
    "references": "No sources are linked yet.",
    "evidence": "No sources are linked yet.",
    "transcript": "There is no transcript yet.",
}


def detail_sections(subject):
    """Return stable context-aware detail sections plus explicit custom sections."""
    result = []
    for key, title in DETAIL_SECTIONS[subject["kind"]]:
        description = "Add source-grounded notes."
        result.append(
            {
                "id": key,
                "title": title,
                "level": 2,
                "kind": "text",
                "description": description,
                "empty_message": DETAIL_EMPTY_MESSAGES.get(
                    key, "No one has generated this part yet."
                ),
                "generation": _generation_policy(
                    subject["kind"], key, "text", title, description
                ),
            }
        )
    known = {section["id"] for section in result}
    # A record can have a text of its own with such a name. Then that text is meant.
    own = {section["id"] for section in subject.get("sections", [])}
    media = [
        spec
        for spec in media_sections(subject["kind"])
        if not own & {spec["id"], MEDIA_GROUP[0]}
    ]
    for section in subject.get("sections", []):
        if section["id"] in known:
            continue
        result.append(
            {
                "id": section["id"],
                "title": section["title"],
                "level": 2,
                "kind": "text",
                "description": "Explore this part of the record.",
                "empty_message": "No one has generated this part yet.",
                "generation": _generation_policy(
                    subject["kind"],
                    section["id"],
                    "text",
                    section["title"],
                    "Explore this part of the record.",
                ),
            }
        )
        known.add(section["id"])
    return result + media


#: The part of a page that holds the overview of a record: its one place, for each kind.
SUMMARY_SECTION = {"topic": "summary", "problem": "statement", "source": "overview"}
#: Sections that show records linked with a topic, and the kind of these records.
RELATED_KINDS = {
    "video": "video",
    "audio": "audio",
    "document": "document",
    "whiteboard": "whiteboard",
    "open-problems": "problem",
    "related": "topic",
}
#: Sections that show the sources of a record even when they have no text.
SOURCE_SECTIONS = frozenset({"evidence", "references"})


def page_order(subject, specs):
    """
    Put the parts of a record, written or not, into the order of its page.

    Parameters
    ----------
    subject : dict
        The record.
    specs : iterable of dict
        Its parts, from :func:`topic_sections` or :func:`detail_sections`.

    Returns
    -------
    list of dict
        A topic has its head, its summary and the texts written for it, then its media,
        the topic prompts and the skills, each with their texts, its open problems, the
        questions to go on with, and posts. Any other record keeps the order of *specs*.

    Notes
    -----
    **User note** -- Every topic has the same order, whatever the order in its
    ``index.json``. That one counts only for the texts written for the topic. The texts
    of prompts and skills have the order of the prompts and skills (``order`` in their
    JSON), so the list of switches and the texts below it agree.
    """
    specs = list(specs)
    if subject["kind"] != "topic":
        return specs

    def place(spec):
        if spec["id"] in {"topic", "summary"}:
            return 0, 0
        if spec.get("own"):
            return 1, 0
        if spec["kind"] == "media-group":
            return 2, -1
        return (2, MEDIA.index(spec["id"])) if spec["kind"] == "media" else (3, 0)

    return sorted(specs, key=place)
