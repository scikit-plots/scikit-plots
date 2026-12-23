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

# Prompt-specific sections are injected from canonical topic-prompt JSON.  Keeping
# only fixed sections here prevents a second prompt registry from drifting away
# from the repository content tree.
TOPIC_SECTIONS_BEFORE_PROMPTS = (
    ("topic", "Topic", 2, "overview", "Define the question and its scope."),
    (
        "summary",
        "Summary",
        2,
        "text",
        "Bring the main ideas and their evidence together.",
    ),
    (
        "video",
        "Video",
        2,
        "media",
        "A short film that explains the topic.",
    ),
    (
        "audio",
        "Audio",
        2,
        "media",
        "A spoken explanation to listen to.",
    ),
    (
        "document",
        "Document",
        2,
        "media",
        "A longer text to read, keep or hand out.",
    ),
    (
        "whiteboard",
        "Whiteboard",
        2,
        "media",
        "A picture that shows how the parts belong together.",
    ),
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

TOPIC_EMPTY_MESSAGES = {
    "summary": "No one has generated a summary of this topic yet.",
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
                "prompt-group": (
                    "Prompt groups are navigation controls, not generated content."
                ),
                "skill-group": (
                    "Skill groups are navigation controls, not generated content."
                ),
                "overview": "The topic overview has its own page-level workflow.",
            }
            return {
                "mode": "none",
                "reason": reasons.get(
                    section_kind,
                    "This section is not AI-draftable.",
                ),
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
                "generation": _generation_policy(
                    subject["kind"], key, "text", title, description
                ),
            }
        )
    known = {section["id"] for section in result}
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
    return result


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


def linked_kinds(subjects):
    """
    Say with which kinds of records each record is linked, in either direction.

    Parameters
    ----------
    subjects : iterable of dict
        All records of the catalog.

    Returns
    -------
    dict of str to set of str
        The kinds, by the ID of the record.
    """
    subjects = tuple(subjects)
    kind_of = {subject["id"]: subject["kind"] for subject in subjects}
    kinds = {identity: set() for identity in kind_of}
    for subject in subjects:
        for other in subject["related"]:
            if other in kind_of:
                kinds[subject["id"]].add(kind_of[other])
                kinds[other].add(subject["kind"])
    return kinds


def reading_order(subject, specs, linked):
    """
    Put the sections of a record into the order in which a reader needs them.

    Parameters
    ----------
    subject : dict
        The record.
    specs : list of dict
        Its sections, from :func:`topic_sections` or :func:`detail_sections`, in the
        order of its JSON. Within each part of the result they keep that order.
    linked : set of str
        The kinds of the records it is linked with (:func:`linked_kinds`).

    Returns
    -------
    article : list of dict
        What is there: the summary, the texts written for this record, its media, the
        texts from prompts and skills, and the questions to go on with.
    missing : list of dict
        What nobody has made yet and a reader can make.
    controls : list of dict
        The switches for prompts and skills.
    hidden : list of dict
        What is not there and what a reader cannot make, such as posts of a social
        network. It is not on the page of the record.
    """
    content = {section["id"]: section for section in subject["sections"]}
    cited = "source" in linked or any(row["citations"] for row in content.values())
    fixed = {row[0] for row in TOPIC_SECTIONS_BEFORE_PROMPTS}
    article, missing, controls, hidden = [], [], [], []
    for spec in specs:
        identity, kind = spec["id"], spec["kind"]
        row = content.get(identity, {})
        if kind in {"prompt-group", "skill-group"}:
            controls.append(spec)
        elif (
            kind == "overview"
            or row.get("body", "").strip()
            or row.get("links")
            or RELATED_KINDS.get(identity) in linked
            or (identity in SOURCE_SECTIONS and cited)
        ):
            article.append(spec)
        elif kind == "media" or spec["generation"]["mode"] == "chat":
            missing.append(spec)
        else:
            hidden.append(spec)
    # The texts written for this record are the last ones of a topic. They are what a
    # reader came for, so they follow the summary.
    if subject["kind"] == "topic":
        own = [spec for spec in article if spec.get("own")]
        start = [s for s in article if s["id"] in fixed and s["kind"] != "media"]
        rest = [s for s in article if s not in own and s not in start]
        article = [*start, *own, *rest]
    return article, missing, controls, hidden
