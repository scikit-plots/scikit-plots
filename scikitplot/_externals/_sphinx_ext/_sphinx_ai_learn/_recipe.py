# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_recipe.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""How a text was made: the recipe that is kept beside it.

Notes
-----
**User notes.** A recipe names the records that the model was given, for whom the text
was written, and the instruction when its author chose to publish it. The page shows it
under "How this was made". A text that was made before recipes were kept has none, and
nothing is said about it.

**Developer notes.** The place of a recipe is the version of a text (``generations``), or
the record, prompt or skill that was written as a whole. It is never part of the identity
of a version (:func:`~._generation.generation_identifier`). ``publication-box.js`` shows
the same facts to the author before they become public, with the same words.
"""

from __future__ import annotations

import hashlib

from ._form import DEPTH
from ._generation import noted
from ._schema import (
    RECIPE_CHOICES,
    RECIPE_DEPTHS,
    LearnValidationError,
    canonical_bytes,
    checked_recipe,
)

#: How much detail a text has, in the words of the forms.
_DETAIL = {key: words.lower() for key, words in DEPTH["values"]}


def record_digest(record):
    """
    Return a mark of what a model reads of a record, to see later whether it changed.

    Parameters
    ----------
    record : dict
        A record, a prompt or a skill.

    Returns
    -------
    str
        16 hexadecimal digits. Only what a studio gives to a model changes them: the
        parts of a source, but of any other record its title, summary and address alone.
    """
    read = {
        key: record.get(key, "")
        for key in ("title", "summary", "url", "description", "instruction")
    }
    read["sections"] = [
        {key: row.get(key, "") for key in ("id", "title", "body")}
        for row in record.get("sections", [])
        if record.get("kind") == "source" and row.get("body", "").strip()
    ]
    return hashlib.sha256(canonical_bytes(read)).hexdigest()[:16]


def _chosen(draft_value, offered, key):
    """Return the choices of a draft, or fail on one that no studio offers."""
    rows = draft_value if isinstance(draft_value, list) else [draft_value]
    for row in rows:
        if row not in offered:
            raise LearnValidationError(f"draft.{key}: {row!r} is no choice of a studio")
    return draft_value


def _drafting(advanced):
    """Return the advanced settings of a new record as choices, except the usual strategy."""
    if not isinstance(advanced, dict):
        return []
    strategy = advanced.get("strategy", "balanced")
    return [
        *([] if strategy == "balanced" else [strategy]),
        *(["evidence-gaps"] if advanced.get("surface_evidence_gaps") is True else []),
        *(
            ["review-questions"]
            if advanced.get("include_review_questions") is True
            else []
        ),
    ]


def _given(facts, records, own, read):
    """
    Return the records that a model was given, each with the mark of its state.

    The marks are made from `records`. For a record that is not among them the draft
    itself says in which state the model was given it.
    """
    noticed = facts.get("context_marks")
    if not isinstance(noticed, dict):
        noticed = {}
    rows = []
    for name in facts.get("context_ids") or ():
        row, known = {"id": name}, records.get(name)
        mark = record_digest(known) if known else noticed.get(name)
        # Its own record changes with this very text, so its version is the mark.
        if name == own:
            if read:
                row["generation"] = read
        elif mark:
            row["digest"] = mark
        rows.append(row)
    return rows


def recipe_of(draft, records, *, unchanged, own="", read=""):
    """
    Return the recipe that a draft becomes when it is published.

    Parameters
    ----------
    draft : dict
        A draft of a studio.
    records : dict of str to dict
        Everything that it can name, by identifier, as it is now.
    unchanged : bool
        Whether nothing was published since the draft was made. The marks are then made
        from `records`; otherwise the draft itself says which state it was given.
    own : str, optional
        The record that the text belongs to.
    read : str, optional
        The version of this very text that the model was given.

    Returns
    -------
    dict
        What `checked_recipe` allows; empty when the draft tells nothing.

    Raises
    ------
    LearnValidationError
        For a value that is no choice of a studio, or too much of one.
    """
    facts = noted(draft)
    profile = facts.get("profile")
    if not isinstance(profile, dict):
        profile = facts
    recipe = {}
    rows = _given(facts, records if unchanged else {}, own, read)
    if rows:
        recipe["from"] = rows
    chosen = {**profile, "drafting": _drafting(facts.get("advanced"))}
    for key, offered in RECIPE_CHOICES.items():
        if chosen.get(key):
            recipe[key] = _chosen(chosen[key], offered, key)
    depth = profile.get("depth") or facts.get("depth")
    if depth:
        recipe["depth"] = _chosen(depth, RECIPE_DEPTHS, "depth")
    if facts.get("own_notes") is True:
        recipe["notes"] = True
    # Only this field: `instructions` in a draft is what its author wrote for the model,
    # and says nothing about whether others may read it.
    if facts.get("public_instruction"):
        recipe["instruction"] = facts["public_instruction"]
        if facts.get("instruction_edited") is True:
            recipe["instruction_edited"] = True
    return checked_recipe(recipe, "draft")


def _listed(words):
    """Return words as "a", "a and b" or "a, b and c"."""
    return " and ".join(part for part in (", ".join(words[:-1]), *words[-1:]) if part)


def written_for(recipe):
    """
    Say for whom a text was written, with the words of ``publication-box.js``.

    Parameters
    ----------
    recipe : dict
        A checked recipe.

    Returns
    -------
    str
        For example "General readers and beginners, to understand · some detail".

    Examples
    --------
    >>> written_for({"audiences": ["decision-maker"], "purposes": ["compare", "apply"]})
    'Decision makers, to compare and apply'
    """
    readers = [
        "general readers" if name == "general" else name.replace("-", " ") + "s"
        for name in recipe.get("audiences", ())
    ]
    aims = [name.replace("-", " ") for name in recipe.get("purposes", ())]
    who = ", ".join(
        part for part in (_listed(readers), aims and "to " + _listed(aims)) if part
    )
    depth = recipe.get("depth")
    return " · ".join(
        part for part in (who[:1].upper() + who[1:], _DETAIL.get(depth, depth)) if part
    )


def shown_recipe(recipe, catalog, *, own=None, dates=None):
    """
    Return a recipe as a page shows it.

    Parameters
    ----------
    recipe : dict or None
        A checked recipe.
    catalog : dict of str to dict
        The records of the site. One that is gone is named by its identifier.
    own : dict, optional
        The record that the text belongs to.
    dates : dict of str to str, optional
        The day of each version of its texts, by identifier.

    Returns
    -------
    dict
        ``records`` (``id``, ``title``, ``kind``, ``own`` and the ``date`` of the version
        that was read; the page adds ``href``), ``notes``, ``written_for``, ``lenses``,
        ``instruction`` and ``instruction_edited``. Empty without a recipe.
    """
    if not recipe:
        return {}
    lenses = [
        _listed([name.replace("-", " ") for name in recipe.get(key, ())])
        for key in ("skills", "roles", "drafting")
    ]
    return {
        "records": [
            {
                "id": row["id"],
                "title": catalog.get(row["id"], {}).get("title", row["id"]),
                "kind": catalog.get(row["id"], {}).get("kind", ""),
                "own": row["id"] == (own or {}).get("id"),
                "date": (dates or {}).get(row.get("generation"), ""),
            }
            for row in recipe.get("from", ())
        ],
        "notes": recipe.get("notes", False),
        "written_for": written_for(recipe),
        "lenses": " · ".join(part for part in lenses if part),
        "instruction": recipe.get("instruction", ""),
        "instruction_edited": recipe.get("instruction_edited", False),
    }
