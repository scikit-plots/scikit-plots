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
        3,
        "media",
        "A short film that explains the topic.",
    ),
    (
        "audio",
        "Audio",
        3,
        "media",
        "A spoken explanation to listen to.",
    ),
    (
        "document",
        "Document",
        3,
        "media",
        "A longer text to read, keep or hand out.",
    ),
    (
        "whiteboard",
        "Whiteboard",
        3,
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
            "group": "prompts",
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
            "group": "skills",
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


#: The media of a topic, in its order: what is taken in at a glance comes first.
MEDIA = ("whiteboard", "video", "audio", "document")

#: The groups of a topic page, between its own texts and the way to go on.
GROUPS = ("media", "prompts", "skills")

#: The group of the switches is the group of the texts that they show.
_SWITCHES = {"prompt-group": "prompts", "skill-group": "skills"}


def _place(spec):
    """Return the group of a part of a topic (``""`` for none), and its place on the page."""
    kind, identity = spec["kind"], spec["id"]
    if kind == "media":
        return "media", (2 + GROUPS.index("media"), MEDIA.index(identity))
    group = _SWITCHES.get(kind) or spec.get("group")
    if group:
        return group, (2 + GROUPS.index(group), 0)
    if kind == "overview" or identity == "summary":
        return "", (0, int(kind != "overview"))
    return "", (1 if spec.get("own") else 2 + len(GROUPS), 0)


def page_order(subject, specs):
    """
    Put all parts of a record, written or not, into the one order of its page.

    Parameters
    ----------
    subject : dict
        The record.
    specs : iterable of dict
        Its parts, from :func:`topic_sections` or :func:`detail_sections`.

    Returns
    -------
    list of dict
        A topic has its head, its summary and the texts written for it, then its
        media, the topic prompts and the skills, each with their texts, and then its
        open problems and the questions to go on with. Any other record keeps the
        order of ``specs``.

    Notes
    -----
    **User note** -- Every topic has the same order, whatever the order in its
    ``index.json``. That one counts only for the texts written for the topic. The
    texts of prompts and skills have the order of the prompts and skills (``order``
    in their JSON), so the list of prompts and the texts below it agree.
    """
    specs = list(specs)
    if subject["kind"] != "topic":
        return specs
    return sorted(specs, key=lambda spec: _place(spec)[1])


def reading_order(subject, specs, linked, makes):
    """
    Say what a reader finds on the page of a record, from its top to its end.

    Parameters
    ----------
    subject : dict
        The record.
    specs : iterable of dict
        Its parts, as for :func:`page_order`.
    linked : set of str
        The kinds of the records it is linked with (:func:`linked_kinds`).
    makes : set of str
        The media that the site has a page for making.

    Returns
    -------
    blocks : list of dict
        The page. A block has a ``group``: one of :data:`GROUPS`, ``"missing"``, or
        ``""`` for parts that stand alone. ``switches`` are the parts that show and
        hide its texts, ``missing`` is what nobody has made yet and a reader can make,
        by name, and ``texts`` is what stands there.
    hidden : list of dict
        What is not there and what a reader cannot make here, such as posts of a social
        network, and the switches of a site that has no prompt or no skill. It is not
        on the page.

    Notes
    -----
    **Developer note** -- What is missing is named at its own place. A topic without
    a summary, or without questions to go on with, says so where they belong: these
    parts are among ``texts``, and their section offers to write them. Any other
    record names what is missing at its end, in the group ``"missing"``.
    """
    content = {section["id"]: section for section in subject["sections"]}
    cited = "source" in linked or any(row["citations"] for row in content.values())
    topic = subject["kind"] == "topic"
    parts = page_order(subject, specs)
    # The groups that this site has a prompt or a skill for.
    offered = {spec.get("group") for spec in parts}
    blocks, hidden = [], []

    def block(name):
        if not blocks or blocks[-1]["group"] != name:
            blocks.append({"group": name, "switches": [], "missing": [], "texts": []})
        return blocks[-1]

    away = []
    for spec in parts:
        identity, kind = spec["id"], spec["kind"]
        row = content.get(identity, {})
        group = _place(spec)[0] if topic else ""
        there = (
            kind == "overview"
            or row.get("body", "").strip()
            or row.get("links")
            or RELATED_KINDS.get(identity) in linked
            or (identity in SOURCE_SECTIONS and cited)
        )
        if kind in _SWITCHES:
            (block(group)["switches"] if group in offered else hidden).append(spec)
        elif there:
            block(group)["texts"].append(spec)
        elif identity not in makes and spec["generation"]["mode"] != "chat":
            hidden.append(spec)
        elif not topic:
            away.append(spec)
        else:
            block(group)["missing" if group else "texts"].append(spec)
    if away:
        block("missing")["missing"] = away
    return blocks, hidden
