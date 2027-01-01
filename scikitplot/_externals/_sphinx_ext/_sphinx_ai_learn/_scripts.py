# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_scripts.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Which scripts a page loads: those of the parts that stand on it, and no other.

A page without anything of AI Learn gets none. A list gets no studio, and only a
page on which AI can write, or that shows the models, asks the AI proxy.

Notes
-----
**User note** -- There is nothing to set.

**Developer note** -- :data:`PARTS` says what a part of a page starts, and
:data:`NEEDS` what a script takes from other scripts. A new template that is a
part of a page, and a new script, each get a line here.
``tests/test__scripts.py`` reads the templates and the scripts themselves and
says which line is missing: without it a part of the page would be dead, often
without an error. ``media-player.js`` is not here: it depends on the files of a
record and not on a template (``page_context`` in ``_pages.py``).
"""

from __future__ import annotations

__all__ = [
    "CONFIGURED",
    "LEARN",
    "MODELS",
    "NEEDS",
    "PARTS",
    "RECORD",
    "RUNTIME",
    "SCRIPTS",
    "scripts_of",
]

#: It asks the AI proxy as soon as a page loads it. Only a site with the ``endpoint`` runtime has it.
RUNTIME = "endpoint-runtime.js"

#: The scripts that read ``window.AI_LEARN_ENDPOINT_CONFIG``. To know that the site has an AI
#: service is enough for a list to offer *Research*; it asks nobody.
CONFIGURED = frozenset({RUNTIME, "explore.js"})

#: Every script and its place among the scripts of a page: the lower number runs first.
SCRIPTS = {
    # Before every script that reads a field: what nobody can see is gone when they look.
    "readable.js": 598,
    "text.js": 599,
    "ai-learn.js": 600,
    RUNTIME: 605,
    "generation-ui.js": 606,
    "text-generation-ui.js": 607,
    "draft-store.js": 607,
    "publication-box.js": 608,
    # Before the scripts that read a form: of a section, of a medium, of an entry.
    "create-form.js": 608,
    "evidence-review.js": 608,
    # The words that ask for one part of a page, for both places where a part is written.
    "section-request.js": 608,
    "section-generation.js": 609,
    "explore.js": 610,
    "topic.js": 611,
    # After explore.js: a list asks it at once when its address has a question.
    "explorer.js": 611,
    "rating.js": 612,
    "generation-context.js": 613,
    # After generation-ui.js, whose discovery it shares; before the studios, which read its answers.
    "studio-status.js": 614,
    "media-generation.js": 615,
    "answer.js": 616,
    "questions.js": 617,
    # What an entry is asked for and how the answer is read; before the script of its form.
    "entry-draft.js": 618,
    "look-further.js": 618,
    "draft-parts.js": 618,
    "record-generation.js": 619,
    "models-page.js": 621,
}

_MODEL = ("text-generation-ui.js", "generation-ui.js", "draft-store.js")

#: What a script takes from other scripts, by what it reads on ``window``.
NEEDS = {
    "ai-learn.js": ("readable.js", "text.js"),
    "answer.js": (
        "topic.js",
        "explore.js",
        "readable.js",
        "text.js",
        "text-generation-ui.js",
        "draft-store.js",
    ),
    "draft-parts.js": (
        "text.js",
        "text-generation-ui.js",
        "draft-store.js",
        "entry-draft.js",
        "publication-box.js",
        "section-request.js",
    ),
    "entry-draft.js": ("text.js",),
    "explore.js": ("draft-store.js",),
    "generation-context.js": ("generation-ui.js",),
    "look-further.js": ("explore.js",),
    "generation-ui.js": ("readable.js", RUNTIME),
    "media-generation.js": (
        "create-form.js",
        "readable.js",
        "generation-context.js",
        "generation-ui.js",
        "draft-store.js",
        "studio-status.js",
    ),
    "models-page.js": (RUNTIME,),
    "publication-box.js": ("readable.js", "generation-ui.js", "studio-status.js"),
    "questions.js": (
        "answer.js",
        "text.js",
        "text-generation-ui.js",
        "draft-store.js",
    ),
    "rating.js": ("generation-ui.js", "studio-status.js"),
    "record-generation.js": (
        *_MODEL,
        "text.js",
        "entry-draft.js",
        "draft-parts.js",
        "look-further.js",
        "create-form.js",
        "generation-context.js",
        "publication-box.js",
        "studio-status.js",
    ),
    "section-generation.js": (
        *_MODEL,
        "create-form.js",
        "evidence-review.js",
        "publication-box.js",
        "section-request.js",
        "text.js",
    ),
    "section-request.js": ("text.js",),
    "studio-status.js": ("generation-ui.js", RUNTIME),
    "text-generation-ui.js": (
        "readable.js",
        "generation-ui.js",
        "draft-store.js",
        RUNTIME,
    ),
}

#: The parts that are no template of ``_templates/learn``: the block of ``ai-learn``, the live
#: table of ``ai-learn-models``, and the page of a record (``page.html`` around all of it).
LEARN, MODELS, RECORD = "ai-learn", "ai-learn-models", "ai-topic-page"

#: What each part of a page starts. A part with nothing works without a script.
PARTS = {
    LEARN: ("ai-learn.js",),
    MODELS: ("models-page.js",),
    RECORD: (
        "topic.js",
        "explore.js",
        "section-generation.js",
        "answer.js",
        "questions.js",
        "rating.js",
    ),
    "audio-player.html": (),
    "card.html": (),
    "document-viewer.html": (),
    "evidence-start.html": (),
    # topic.js opens the pictures of a list of whiteboards.
    "explorer.html": ("topic.js", "explore.js", "explorer.js"),
    "index-explorer-header.html": (),
    "inline-media-header.html": (),
    "media-actions.html": ("topic.js",),
    "media-card-start.html": (),
    "media-group.html": ("topic.js",),
    "media-library.html": ("topic.js",),
    "media-generation.html": ("media-generation.js",),
    "original-source.html": (),
    "overview.html": ("topic.js",),
    "picture-start.html": (),
    "prompt-card-start.html": ("topic.js",),
    "prompt-detail-start.html": ("topic.js",),
    "prompt-group.html": ("topic.js",),
    # explorer.js goes on with a long list of cards, too.
    "prompt-library-start.html": ("topic.js", "explorer.js"),
    "record-generation.html": ("record-generation.js",),
    "search-box.html": ("explore.js",),
    "section-start.html": ("topic.js",),
    "skill-card-start.html": ("topic.js",),
    "skill-detail-start.html": ("topic.js",),
    "skill-group.html": ("topic.js",),
    "skill-library-start.html": ("topic.js", "explorer.js"),
    "user-library.html": ("topic.js",),
    "versions.html": ("topic.js",),
    "video-player.html": (),
    "whiteboard-gallery-start.html": ("topic.js",),
}


def scripts_of(parts):
    """
    Return the scripts of a page, in the order in which they run.

    Parameters
    ----------
    parts : iterable of str
        What stands on the page: keys of :data:`PARTS`.

    Returns
    -------
    list of str
        Names of :data:`SCRIPTS`, each once, with all that they need.

    Raises
    ------
    KeyError
        A part has no line in :data:`PARTS`.

    Examples
    --------
    >>> scripts_of(["search-box.html", "card.html"])
    ['draft-store.js', 'explore.js']
    >>> scripts_of([])
    []
    """
    found, waiting = set(), [name for part in parts for name in PARTS[part]]
    while waiting:
        name = waiting.pop()
        if name not in found:
            found.add(name)
            waiting += NEEDS.get(name, ())
    return [name for name in SCRIPTS if name in found]
