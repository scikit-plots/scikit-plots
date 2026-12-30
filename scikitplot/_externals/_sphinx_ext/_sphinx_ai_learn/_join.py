# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_join.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Make one record of several that are about the same thing.

Two people can send a draft of the same topic at the same time. Each pull request is right
alone, and both have the same identifier, so a site that merged both could not be built.
Here they become one record: the oldest one is its place, and the texts of the others are
further versions of its parts. Nothing that somebody wrote is lost, and no file is changed.
The next publication writes the joined record into one folder.

Notes
-----
This works on what the JSON files hold, before the site reads it, so everything else sees
one record. What belongs together is decided by rules, never by a guess: the same kind and
identifier, and the same title (or the same address, for a source).
"""

from __future__ import annotations

import copy
import unicodedata

from ._generation import project_section_v1_generation
from ._schema import LearnValidationError

#: Lists of a record that hold what every one of the drafts names.
_LISTS = ("domains", "related", "authors")
#: What says how one draft was made. It is never taken from another one.
_OWN = ("provenance", "recipe")


def normalized_url(value):
    """
    Return the address of a source, without what makes no difference.

    Parameters
    ----------
    value : str or None
        The address.

    Returns
    -------
    str
        Lower case, without a slash at its end.
    """
    return str(value or "").strip().rstrip("/").casefold()


def title_key(value):
    """
    Return a title's identity: every letter and digit, in any script.

    Parameters
    ----------
    value : str or None
        The title.

    Returns
    -------
    str
        The words of the title.

    Notes
    -----
    NFKC folds compatibility forms, ``casefold`` removes case (including non-English
    rules), and everything that is not a letter or digit only separates words. Nothing is
    truncated, so two long titles that share a prefix stay different subjects, and
    non-Latin titles keep their words.
    """
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    words = "".join(ch if ch.isalnum() else " " for ch in text).split()
    return " ".join(words)


def _same(first, other):
    """Return whether two records with one identifier are about the same thing."""
    if first["kind"] != other["kind"]:
        return False
    if first["kind"] == "source" and first.get("url") and other.get("url"):
        return normalized_url(first["url"]) == normalized_url(other["url"])
    return title_key(first["title"]) == title_key(other["title"])


def _added(rows, more):
    """Return *rows*, and after them what only *more* has."""
    return [*rows, *(row for row in more if row not in rows)]


def _base(records):
    """Return the facts of the joined record: those of the oldest one, completed by the others."""
    joined = copy.deepcopy(records[0])
    for record in records[1:]:
        for key, value in record.items():
            if key in _LISTS:
                joined[key] = _added(joined.get(key, []), value)
            elif key not in _OWN and not joined.get(key):
                joined[key] = copy.deepcopy(value)
    return joined


def _versions(record, section):
    """Return the versions of one text, the first one first."""
    if section.get("generations"):
        return copy.deepcopy(section["generations"])
    only = project_section_v1_generation(record, section)
    return [only] if only else []


def join_section(parts):
    """
    Return one section with the texts of all.

    Parameters
    ----------
    parts : list of tuple of (dict, dict)
        The record and its section, from the oldest record to the newest.

    Returns
    -------
    dict
        The section. Its text is the newest one of those that were shown, and the others
        are versions of it. Without a second text it is the section that has the text, or
        the first one, with the references and links of all.
    """
    versions, shown = {}, []
    for record, section in parts:
        rows = _versions(record, section)
        for row in rows:
            known = versions.setdefault(row["id"], row)
            if known is not row:
                known["contributors"] = _added(
                    known.get("contributors", []), row.get("contributors", [])
                )
                _complete(known, [(record, row)])
        if rows:
            active = section.get("active_generation_id") or rows[0]["id"]
            shown.append((versions[active], section))
    if not versions:
        joined = copy.deepcopy(parts[0][1])
        _complete(joined, parts)
        return joined
    # The later one of two texts of the same second: the order of the records decides.
    active, section = max(
        enumerate(shown), key=lambda row: (row[1][0]["created_at"], row[0])
    )[1]
    _complete(active, [row for row in parts if not _versions(*row)])
    return {
        "id": section["id"],
        "title": section["title"],
        "active_generation_id": active["id"],
        "generations": sorted(versions.values(), key=lambda row: row["created_at"]),
    }


def _complete(target, parts):
    """Add the references and links of sections without a text of their own to *target*."""
    for key in ("citations", "links"):
        rows = target.get(key, [])
        for _, section in parts:
            rows = _added(rows, section.get(key, []))
        if len(rows) > len(target.get(key, [])) and key == "citations":
            # Somebody reviewed the references that were there, not these.
            target.pop("review", None)
        target[key] = rows


def join_records(found):
    """
    Return one record for several with the same identifier.

    Parameters
    ----------
    found : list of tuple of (str, dict, list of dict)
        Where each record stands, the record without its sections, and its sections.

    Returns
    -------
    tuple of (list of int, dict, list of dict)
        The order of the records, from the oldest to the newest, then the joined record and
        its sections. The first one is the place of the joined record.

    Raises
    ------
    LearnValidationError
        When two of them are about different things.
    """
    order = sorted(
        range(len(found)), key=lambda at: (found[at][1]["created_at"], found[at][0])
    )
    rows = [found[at] for at in order]
    where, first, _ = rows[0]
    for place, record, _ in rows[1:]:
        if not _same(first, record):
            raise LearnValidationError(
                f"AI Learn: duplicate record id {first['id']}: {where} is about "
                f"“{first['title']}” ({first['kind']}) and {place} about "
                f"“{record['title']}” ({record['kind']}). Give one of them another id."
            )
    sections = {}
    for _, record, parts in rows:
        for section in parts:
            sections.setdefault(section["id"], []).append((record, section))
    return (
        order,
        _base([record for _, record, _ in rows]),
        [
            join_section(parts) if len(parts) > 1 else _alone(*parts[0], first)
            for parts in sections.values()
        ],
    )


def _alone(record, section, first):
    """
    Return a section that only one record has.

    A text without a history is as old as its record. In a record of another age it needs
    one, or its marks would no longer find it.
    """
    if record is first or section.get("generations") or not _versions(record, section):
        return copy.deepcopy(section)
    return join_section([(record, section)])
