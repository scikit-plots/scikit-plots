# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_form.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The forms with which a reader creates something: one table for all of them.

A row of :data:`KINDS` says what one kind of thing asks for. The template ``create-form.html``
draws every form from its row, and ``create-form.js`` keeps it, so all forms have the same order,
the same words and the same buttons.

Notes
-----
**User note** -- Two groups: an *entry* is a text that can become a page of the site, a *medium* is
made from such a page or from the words of the reader. Their order here is their order everywhere.

**Developer note** -- One more kind is one more row, and one sender in a script. The keys, and the
values of a choice, are what is sent and what a browser keeps, so they never change. The words
around them can. ``tests/test__form.py`` holds the rules of the table.
"""

from __future__ import annotations

__all__ = [
    "DEPTH",
    "GROUPS",
    "KINDS",
    "LENSES",
    "SECTION",
    "STRATEGY",
    "WISHES",
    "form_kind",
    "lenses",
    "section_form",
]


def _choice(key, name, *values, first=None, hint="", named=False):
    """
    Return one choice of a form: its ready values, of which one is always set.

    The line of the settings always says a choice that is `named`; any other one only when it
    was changed.
    """
    return {
        "key": key,
        "name": name,
        "named": named,
        "hint": hint,
        "first": first or values[0][0],
        "values": values,
    }


def _tick(key, name, *, on, off_words, on_words):
    """Return one thing that is on or off. The line of the settings names it when it is changed."""
    return {
        "key": key,
        "name": name,
        "on": on,
        "on_words": on_words,
        "off_words": off_words,
    }


#: What each group promises about its results, and what it is called.
GROUPS = {
    "entry": {
        "name": "Entry",
        "promise": "The AI writes a draft. Only you see it until you send it.",
    },
    "media": {
        "name": "Media",
        "promise": "What you make stays in this browser until you delete it.",
    },
}

DEPTH = _choice(
    "depth",
    "Detail",
    ("concise", "Little detail"),
    ("balanced", "Some detail"),
    ("deep", "Much detail"),
    first="balanced",
    named=True,
)
STRATEGY = _choice(
    "strategy",
    "Approach",
    ("balanced", "As usual"),
    ("structured", "Step by step"),
    ("exploratory", "Several ways"),
    ("critical", "Weak points first"),
)
_AS_TEXT = "The AI gets the address as text. It does not open the page."
_ENTRY = {
    "group": "entry",
    "send": "Generate draft",
    "title_field": True,
    "wish_most": 6000,
    "text_most": 12000,
    "address": _AS_TEXT,
    "standard": "",
    "choices": (DEPTH, STRATEGY),
    "ticks": (
        _tick(
            "surface_evidence_gaps",
            "Say what is not proven",
            on=True,
            on_words="says what is not proven",
            off_words="leaves out what is not proven",
        ),
        _tick(
            "include_review_questions",
            "Next questions",
            on=True,
            on_words="with next questions",
            off_words="no next questions",
        ),
    ),
    "needs_model": True,
    "feature": "chat",
    "made_many": "drafts",
}
_MEDIUM = {
    "group": "media",
    "title_field": False,
    "wish_most": 12000,
    "text_most": 12000,
    "address": _AS_TEXT,
    "standard": "",
    "needs_model": True,
}
_WISH = "Optional. For example: with a story about house prices."

#: Every kind of thing that a reader can create.
#:
#: ``page``                       where its form is, below the root of AI Learn
#: ``name``                       what one of it is called
#: ``send``                       the main button
#: ``ask``                        the example in the empty field of the wish
#: ``wish_most``, ``text_most``   how long the wish may be, and a text that it is about
#: ``address``                    what happens to a web address that it is about
#: ``standard``                   what the site always adds, as long as its tick stays
#: ``choices``, ``ticks``         its settings
#: ``needs_model``                whether the reader's choice of a model matters
#: ``feature``                    what the AI service calls it
#: ``made_many``                  what the results are called
KINDS = {
    "topic": {
        **_ENTRY,
        "page": "topics/new",
        "name": "Topic",
        "ask": "What should the page explain? What should it leave out?",
    },
    "problem": {
        **_ENTRY,
        "page": "open-problems/new",
        "name": "Open problem",
        "ask": "What is not known yet? What has been tried?",
    },
    "source": {
        **_ENTRY,
        "page": "sources/new",
        "name": "Source",
        "ask": "Optional. For example: which parts matter for a beginner.",
    },
    "topic-prompt": {
        **_ENTRY,
        "page": "topic-prompts/new",
        "name": "Topic prompt",
        "ask": "Which question should every page answer?",
    },
    "skill": {
        **_ENTRY,
        "page": "skills/new",
        "name": "Skill",
        "ask": "What should the AI do on every page, step by step?",
    },
    "whiteboard": {
        **_MEDIUM,
        "page": "whiteboards/new",
        "name": "Whiteboard",
        "made_many": "whiteboards",
        "send": "Generate whiteboard",
        "ask": _WISH,
        "needs_model": False,
        "feature": "image",
        "standard": (
            "Create a clean educational whiteboard. Make relationships, sequence, uncertainty, and evidence boundaries visible. Use concise labels and avoid decorative clutter."
        ),
        "choices": (
            _choice(
                "size",
                "Shape",
                ("1536x1024", "Wide 3:2"),
                ("1024x1024", "Square 1:1"),
                ("1024x1536", "Tall 2:3"),
                named=True,
            ),
            _choice(
                "quality",
                "Quality",
                ("auto", "Automatic"),
                ("low", "Simple, faster"),
                ("medium", "Medium"),
                ("high", "Fine"),
            ),
        ),
        "ticks": (
            _tick(
                "include_legend",
                "Explain the signs",
                on=False,
                on_words="signs explained",
                off_words="signs not explained",
            ),
            _tick(
                "number_flow",
                "Number the steps",
                on=False,
                on_words="steps numbered",
                off_words="steps not numbered",
            ),
        ),
    },
    "video": {
        **_MEDIUM,
        "page": "videos/new",
        "name": "Video",
        "made_many": "videos",
        "send": "Generate video",
        "ask": _WISH,
        "wish_most": 4000,
        "text_most": 6000,
        "address": "The video service decides whether it opens the page.",
        "choices": (
            _choice(
                "length",
                "Length",
                ("short", "1 to 2 min"),
                ("standard", "3 to 5 min"),
                ("deep", "6 to 10 min"),
                first="standard",
                hint="Under 6 minutes is watched to the end most often.",
                named=True,
            ),
            _choice(
                "style",
                "Style",
                ("explainer", "Explanation"),
                ("lecture", "Like a lesson"),
                ("storyboard", "Picture by picture"),
                ("comparison", "Comparison"),
                named=True,
            ),
            _choice(
                "aspect_ratio",
                "Shape",
                ("16:9", "Wide 16:9"),
                ("1:1", "Square 1:1"),
                ("9:16", "Tall 9:16"),
            ),
        ),
        "ticks": (
            _tick(
                "captions",
                "Subtitles",
                on=True,
                on_words="with subtitles",
                off_words="no subtitles",
            ),
            _tick(
                "branding",
                "Name of the site",
                on=True,
                on_words="with the site name",
                off_words="no site name",
            ),
        ),
    },
    "audio": {
        **_MEDIUM,
        "page": "audios/new",
        "name": "Audio",
        "made_many": "audio files",
        "send": "Generate audio",
        "ask": _WISH,
        "standard": (
            "Create a concise, source-grounded spoken explanation. Preserve important uncertainty and avoid unsupported claims."
        ),
        "choices": (
            _choice(
                "pacing",
                "Speed",
                ("auto", "Normal speed"),
                ("deliberate", "Slow, step by step"),
                ("concise", "Short, no repeats"),
                named=True,
            ),
        ),
        "ticks": (
            _tick(
                "expand_acronyms",
                "Say short forms in full",
                on=False,
                on_words="short forms in full",
                off_words="short forms as they are",
            ),
            _tick(
                "verbalize_uncertainty",
                "Say what is not known",
                on=False,
                on_words="says what is not known",
                off_words="leaves out what is not known",
            ),
        ),
    },
    "document": {
        **_MEDIUM,
        "page": "documents/new",
        "name": "Document",
        "made_many": "documents",
        "send": "Generate document",
        "ask": _WISH,
        "title_field": True,
        "standard": (
            "Create a concise, source-grounded learning document with clear headings, key ideas, evidence limits, and useful next questions."
        ),
        "choices": (
            _choice(
                "format",
                "Format",
                ("markdown", "Markdown"),
                ("rst", "reStructuredText"),
                ("text", "Plain text"),
                named=True,
            ),
            _choice(
                "structure",
                "Structure",
                ("auto", "The AI decides"),
                ("outline", "Plan first"),
                ("study-guide", "For learning"),
                ("reference", "For looking things up"),
            ),
        ),
        "ticks": (
            _tick(
                "include_glossary",
                "Explain hard words",
                on=False,
                on_words="hard words explained",
                off_words="hard words not explained",
            ),
            _tick(
                "include_applications",
                "Show how it is used",
                on=False,
                on_words="with its uses",
                off_words="without its uses",
            ),
        ),
    },
}

#: Ready sentences for the wish. A press adds one, the next press takes it away again.
WISHES = (
    ("Examples", "Show examples from real life."),
    ("Step by step", "Explain it step by step."),
    ("Main idea", "Say the main idea first, then the details."),
    ("Simple words", "Use simple words."),
    ("Compare", "Compare it with what is most like it."),
    ("Exact words", "Use the exact words of the subject."),
    ("Open points", "Say what is not known or not proven."),
)

#: For whom it is made. The first value is the usual one, and ``more`` groups are folded away.
#: ``without`` are the words for no tick at all. Where there are none, one tick always stays.
LENSES = (
    {
        "key": "audience",
        "name": "Readers",
        "without": "",
        "more": False,
        "values": (
            ("general", "General"),
            ("young-learner", "Young learner"),
            ("beginner", "Beginner"),
            ("student", "Student"),
            ("practitioner", "Practitioner"),
            ("decision-maker", "Decision maker"),
            ("educator", "Educator"),
            ("researcher", "Researcher"),
            ("expert", "Expert"),
        ),
    },
    {
        "key": "purpose",
        "name": "Purpose",
        "without": "",
        "more": False,
        "values": (
            ("understand", "Understand"),
            ("apply", "Apply"),
            ("teach", "Teach"),
            ("compare", "Compare"),
            ("research", "Research"),
        ),
    },
    {
        "key": "skill",
        "name": "Task",
        "without": "no task",
        "more": True,
        "values": (
            ("explain", "Explain"),
            ("evidence-audit", "Check what is proven"),
            ("compare", "Compare"),
            ("applications", "Show how it is used"),
            ("gaps", "Say what is not known"),
            ("structure", "Put it in order"),
        ),
    },
    {
        "key": "role",
        "name": "Write as",
        "without": "no role",
        "more": True,
        "values": (
            ("explainer", "A guide"),
            ("analyst", "An analyst"),
            ("skeptic", "A critic"),
            ("practitioner", "Someone who does it"),
            ("educator", "A teacher"),
            ("research-scout", "A librarian"),
        ),
    },
)

#: The form of one section of a page. It is about this section, so it asks for less.
SECTION = {
    "key": "section",
    "group": "section",
    "send": "Generate Now",
    "title_field": False,
    "ask": "Optional. For example: in five short sentences.",
    "wish_most": 4000,
    "standard": "",
    "choices": (DEPTH,),
    "ticks": (),
    "needs_model": True,
}

#: Tasks that only an entry has.
_ENTRY_ONLY = frozenset({"structure"})


def form_kind(kind):
    """
    Return what the template needs to draw the form of one kind.

    Parameters
    ----------
    kind : str
        A key of :data:`KINDS`.

    Returns
    -------
    dict
        The row of the kind, with its key, the words of its group, the ready sentences and
        the choices of the readers.

    Raises
    ------
    ValueError
        If there is no such kind.

    Examples
    --------
    >>> form_kind("video")["send"]
    'Generate video'
    >>> [group["name"] for group in form_kind("video")["lenses"]]
    ['Readers', 'Purpose', 'Task', 'Write as']
    """
    if kind not in KINDS:
        raise ValueError(f"AI Learn: there is no form for {kind!r}")
    row = KINDS[kind]
    return {
        "feature": kind,
        **row,
        "key": kind,
        "group_name": GROUPS[row["group"]]["name"],
        "promise": GROUPS[row["group"]]["promise"],
        "wishes": WISHES,
        "lenses": lenses(row["group"]),
    }


def section_form():
    """
    Return what the template needs to draw the form of one section of a page.

    Returns
    -------
    dict
        :data:`SECTION`, with the ready sentences and the choices of the readers.

    Examples
    --------
    >>> [choice["name"] for choice in section_form()["choices"]]
    ['Detail']
    """
    return {**SECTION, "wishes": WISHES, "lenses": lenses(SECTION["group"])}


def lenses(group):
    """
    Return the choices of the readers for one group of forms.

    A task that only an entry has is left out of the others. A medium can do without a task and
    without a role. The request of an entry or of a section always names one, so there a tick stays.

    Parameters
    ----------
    group : str
        ``entry``, ``media`` or ``section``.

    Returns
    -------
    list of dict
        The rows of :data:`LENSES`.

    Examples
    --------
    >>> [len(row["values"]) for row in lenses("entry")]
    [9, 5, 6, 6]
    >>> [len(row["values"]) for row in lenses("media")]
    [9, 5, 5, 6]
    >>> [row["without"] for row in lenses("media")]
    ['', '', 'no task', 'no role']
    >>> [row["without"] for row in lenses("section")]
    ['', '', '', '']
    """
    return [
        {
            **row,
            "without": row["without"] if group == "media" else "",
            "values": [
                value
                for value in row["values"]
                if group == "entry" or value[0] not in _ENTRY_ONLY
            ],
        }
        for row in LENSES
    ]
