# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_generation.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Shared, Sphinx-free accepted-generation identity and feedback helpers."""

from __future__ import annotations

import copy
import hashlib
from decimal import ROUND_HALF_UP, Decimal

from ._schema import PROVENANCE, LearnValidationError, canonical_bytes

#: Texts that a model wrote. A person may have changed one of the second kind.
AI_AUTHORSHIP = frozenset({"ai-generated", "ai-assisted"})


def generation_identifier(*, section_id, created_at, body, provenance=None):
    """Return immutable accepted-generation identity.

    Public participant credit is deliberately *not* part of identity. The same
    accepted content/provenance may accumulate additional contributors over time
    without creating duplicate generation records.
    """
    digest = hashlib.sha256(
        canonical_bytes(
            {
                "section_id": section_id,
                "created_at": created_at,
                "body": body,
                "provenance": provenance or {},
            }
        )
    ).hexdigest()[:20]
    return "generation-" + digest


def noted(draft):
    """
    Return the place where a draft says how it was made.

    Parameters
    ----------
    draft : dict
        A draft of a studio.

    Returns
    -------
    dict
        Its ``provenance``, or the draft itself (the overview of a page).
    """
    facts = draft.get("provenance")
    return facts if isinstance(facts, dict) else draft


def draft_provenance(draft):
    """
    Return what a draft says about who wrote it.

    Parameters
    ----------
    draft : dict
        A draft of a studio.

    Returns
    -------
    dict
        The facts of ``_schema.PROVENANCE`` that it has. Everything else that a studio
        noted stays out, because this becomes public. So does the number of the call: it
        belongs to the account that paid, and nobody else can use it.
    """
    source = noted(draft)
    result = {}
    for key, limit in PROVENANCE.items():
        if key != "request_id" and isinstance(source.get(key), str):
            result[key] = source[key].strip()
            if len(result[key]) > limit:
                raise LearnValidationError(f"draft.provenance.{key}: exceeds limit")
    return result


def first_generation(subject, section, provenance):
    """
    Return the text of a section as the first entry of its history, or None without a text.

    Parameters
    ----------
    subject : dict
        The record. The text is as old as it is.
    section : dict
        A section without a history.
    provenance : dict
        Who wrote the text.
    """
    body = str(section.get("body", ""))
    if not body.strip():
        return None
    created_at = subject.get("created_at") or "1970-01-01T00:00:00Z"
    generation = {
        "id": generation_identifier(
            section_id=section["id"],
            created_at=created_at,
            body=body,
            provenance=provenance,
        ),
        "created_at": created_at,
        "body": body,
        "citations": copy.deepcopy(section.get("citations", [])),
        "links": copy.deepcopy(section.get("links", [])),
        "contributors": list(section.get("contributors") or ["Anonymous"]),
        "provenance": provenance,
    }
    if section.get("review"):
        generation["review"] = copy.deepcopy(section["review"])
    return generation


def project_section_v1_generation(subject, section):
    """
    Project one current ``learn.section.v1`` section into generation history.

    Its number is made without what the record says about itself, so a vote for the text
    still finds it. The entry says who wrote the text, as far as the record tells it.
    """
    generation = first_generation(subject, section, {"authorship": "legacy-import"})
    if generation and subject.get("provenance"):
        generation["provenance"] = copy.deepcopy(subject["provenance"])
        if not section.get("contributors") and subject.get("authors"):
            generation["contributors"] = list(subject["authors"])
    return generation


def section_generation_id(subject, section):
    """Return one canonical feedback target, or ``""`` for no accepted text."""
    active = section.get("active_generation_id")
    if isinstance(active, str) and active:
        return active
    generation = project_section_v1_generation(subject, section)
    return generation["id"] if generation else ""


def byline(row):
    """
    Say who wrote a text and when, as far as its record tells it.

    Parameters
    ----------
    row : dict
        A part of a record as a page gets it, one version of its text, or the record itself.

    Returns
    -------
    dict
        ``by_ai`` and ``edited`` (bool), ``model`` (str), ``names`` (list of str, without
        "Anonymous") and ``date`` (``YYYY-MM-DD``, or ``""``).
    """
    provenance = row.get("provenance", {})
    authorship = provenance.get("authorship", "")
    return {
        "by_ai": authorship in AI_AUTHORSHIP,
        "edited": authorship == "ai-assisted",
        "model": provenance.get("model", ""),
        "names": [
            name
            for name in row.get("contributors", row.get("authors", ()))
            if name != "Anonymous"
        ],
        "date": row.get("created_at", "")[:10],
    }


def compact_feedback_count(value):
    """Return deterministic K/M/B/T display text for a non-negative count.

    Developer reference scale::

        1K   = 1,000
        10K  = 10,000
        100K = 100,000
        1M   = 1,000,000
        10M  = 10,000,000
        1B   = 1,000,000,000
        1T   = 1,000,000,000,000

    Values 0..999 stay exact. Larger values use at most one decimal below
    100 units and trim trailing ``.0``. A rounded ``1000`` promotes to the
    next suffix, so 999,500 becomes ``1M`` rather than ``1000K``.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("feedback count must be a non-negative integer")
    if value < 1000:  # ruff: ignore[magic-value-comparison]
        return str(value)
    units = (
        (1_000, "K"),
        (1_000_000, "M"),
        (1_000_000_000, "B"),
        (1_000_000_000_000, "T"),
    )
    index = len(units) - 1
    while index > 0 and value < units[index][0]:
        index -= 1
    while True:
        divisor, suffix = units[index]
        scaled = Decimal(value) / Decimal(divisor)
        quantum = (
            Decimal("0.1")
            if scaled < 100  # ruff: ignore[magic-value-comparison]
            else Decimal(1)
        )
        rounded = scaled.quantize(quantum, rounding=ROUND_HALF_UP)
        _rounded = rounded >= 1000  # ruff: ignore[magic-value-comparison]
        if _rounded and index < len(units) - 1:
            index += 1
            continue
        text = format(rounded, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text + suffix


def count_votes(events):
    """
    Count the answers to "Was This Helpful?".

    Parameters
    ----------
    events : iterable of dict
        The merged feedback events of one text.

    Returns
    -------
    dict of str to int
        How many found it ``helpful`` and ``not_helpful``. A rating goes from -5 to 5:
        its sign is the answer. A zero is none: a neutral face, or a text that a reader
        added to an answer.
    """
    ratings = [event["rating"] for event in events]
    return {
        "helpful": sum(rating > 0 for rating in ratings),
        "not_helpful": sum(rating < 0 for rating in ratings),
    }


def changed_feedback_records(previous, current):
    """Return record ids whose reviewed-feedback digest changed."""
    previous = previous or {}
    current = current or {}
    return {
        record_id
        for record_id in set(previous) | set(current)
        if previous.get(record_id) != current.get(record_id)
    }


def feedback_outdated_documents(
    *, root, routes, found_docs, consumers, previous, current
):
    """Return only documents that consume records with changed feedback.

    This helper is intentionally Sphinx-free so the invalidation policy is
    testable without importing the builder/runtime package.
    """
    changed = changed_feedback_records(previous, current)
    if not changed:
        return []
    root = str(root or "").strip("/")
    selected = set()
    consumers = consumers or {}
    routes = routes or {}
    found_docs = set(found_docs or ())
    for record_id in changed:
        selected.update(consumers.get(record_id, ()))
        route = routes.get(record_id, "")
        if not route:
            continue
        doc_route = f"{root}/{route}" if root else route
        route_prefix = doc_route.rsplit("/index", 1)[0]
        selected.update(
            docname
            for docname in found_docs
            if docname == doc_route or docname.startswith(route_prefix + "/")
        )
    return sorted(selected)
