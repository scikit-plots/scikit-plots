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
further versions of its parts. No file is changed. The next publication writes the joined
record into one folder.

Notes
-----
This works on what the JSON files hold, before the site reads it, so everything else sees
one record. What belongs together is decided by rules, never by a guess, and in doubt two
records are two things: then the build stops and names both. No text is lost. What a joined
record cannot hold twice, such as a second summary, is left out and named.
"""

from __future__ import annotations

import copy
import unicodedata
from urllib.parse import urlsplit, urlunsplit

from ._generation import project_section_v1_generation
from ._schema import LearnValidationError

#: Lists of a record that hold what every one of the drafts names.
_LISTS = ("domains", "related")
#: What says how one draft was made. It goes along with its texts.
_MADE = ("provenance", "recipe")
#: What a joined record has from the oldest one without a word about it.
_FIRST = ("id", "kind", "created_at", *_MADE)
#: Where the file of a medium is. Two of these are two things.
_FILES = ("src", "path", "youtube_id", "image")
#: What never changes about a version with one identifier.
_FIXED = ("created_at", "body", "provenance")
#: Signs that belong to a name when they stand directly behind it: C#, A*.
_BEHIND = "#*%"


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
        The address with its scheme and host in lower case, without a slash at its end. The
        rest keeps its letters: ``/AbC`` and ``/abc`` can be two pages.
    """
    text = str(value or "").strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return text
    host = parts.netloc.lower()
    return urlunsplit((parts.scheme.lower(), host, *parts[2:])).rstrip("/")


def title_key(value):
    """
    Return a title's identity: every letter, digit and sign with a meaning, in any script.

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
    NFKC folds compatibility forms and ``casefold`` removes case (including non-English
    rules). Punctuation and spaces only separate words. What makes another name stays: the
    vowel signs of a script, symbols such as ``+`` and ``∇``, and ``#``, ``*`` or ``%``
    directly behind a word. So C, C++ and C# are three things. Nothing is truncated, so two
    long titles that share a prefix stay different subjects.
    """
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    kept = (
        ch.isalnum()
        or unicodedata.category(ch) in {"Mn", "Mc", "Me", "Sm", "Sc", "So"}
        or (ch in _BEHIND and not before.isspace())
        for before, ch in zip(" " + text, text)
    )
    words = "".join(ch if keep else " " for ch, keep in zip(text, kept)).split()
    return " ".join(words)


def _same(first, other):
    """Return whether two records with one identifier are about the same thing."""
    if first["kind"] != other["kind"]:
        return False
    if first.get("url") and other.get("url"):
        if normalized_url(first["url"]) != normalized_url(other["url"]):
            return False
        if first["kind"] == "source":
            return True
    one, two = (
        {key: value for key, value in row.get("media", {}).items() if key in _FILES}
        for row in (first, other)
    )
    if one and two and one != two:
        return False
    return title_key(first["title"]) == title_key(other["title"])


def _added(rows, more):
    """Return *rows*, and after them what only *more* has."""
    return [*rows, *(row for row in more if row not in rows)]


def _names(rows, more):
    """Return the names of both. "Lin" and "lin" are one, as everywhere on a site."""
    known = {name.casefold() for name in rows}
    return [*rows, *(name for name in more if name.casefold() not in known)]


def _base(rows, left_out):
    """Return the facts of the joined record: those of the oldest one, completed by the others."""
    joined = {
        key: copy.deepcopy(rows[0][1][key]) for key in rows[0][1] if key not in _MADE
    }
    for where, record, _ in rows[1:]:
        for key, value in record.items():
            if key in _LISTS:
                joined[key] = _added(joined.get(key, []), value)
            elif key == "authors":
                joined[key] = _names(joined.get(key, []), value)
            elif key in _FIRST or not value or joined.get(key) == value:
                continue
            elif joined.get(key):
                left_out.append(f"{key} of {where}")
            else:
                joined[key] = copy.deepcopy(value)
    return joined


def _versions(record, section):
    """
    Return the versions of one text, the first one first.

    The texts of a new record were made in one go, so the record has their recipe, once. In
    a joined record each of them needs its own.
    """
    if section.get("generations"):
        versions = copy.deepcopy(section["generations"])
    else:
        only = project_section_v1_generation(record, section)
        versions = [only] if only else []
    for version in versions:
        if (
            record.get("recipe")
            and "recipe" not in version
            and version.get("provenance") == record.get("provenance")
        ):
            version["recipe"] = copy.deepcopy(record["recipe"])
    return versions


def _complete(target, where, section, left_out):
    """
    Add the references and links of *section* to *target*.

    Nobody reviewed these references. So a text whose references were reviewed stays as it
    is, and they are left out.
    """
    for key in ("citations", "links"):
        rows = _added(target.get(key, []), section.get(key, []))
        if len(rows) == len(target.get(key, [])):
            continue
        if key == "citations" and target.get("review"):
            left_out.append(f"{key} of {where}, because the shown text is reviewed")
        else:
            target[key] = rows


def _merged(known, row, where, left_out):
    """Return one version for two files that hold the same one."""
    if any(known.get(key) != row.get(key) for key in _FIXED):
        raise LearnValidationError(
            f"AI Learn: {where} has another text for the version {known['id']} than an "
            "older record. A version never changes. Give one of them another id."
        )
    if row.get("review") and not known.get("review"):
        known, row, where = row, known, "an older record"
    joined = copy.deepcopy(known)
    joined["contributors"] = _names(
        known.get("contributors", []), row.get("contributors", [])
    )
    if row.get("recipe"):
        joined.setdefault("recipe", copy.deepcopy(row["recipe"]))
    _complete(joined, where, row, left_out)
    return joined


def join_section(parts, left_out):
    """
    Return one section with the texts of all.

    Parameters
    ----------
    parts : list of tuple of (str, dict, dict)
        Where the section stands, its record and the section, from the oldest record to the
        newest.
    left_out : list of str
        Gets a line for everything that the joined section does not have.

    Returns
    -------
    dict
        The section. Its text is the newest one of those that were shown, and the others
        are versions of it. Without any text it is the first section, with the references
        and links of all.

    Raises
    ------
    LearnValidationError
        When two texts have the identifier of one version.
    """
    versions, shown, empty = {}, [], []
    for where, record, section in parts:
        rows = _versions(record, section)
        for row in rows:
            known = versions.get(row["id"])
            versions[row["id"]] = _merged(known, row, where, left_out) if known else row
        if rows:
            shown.append(
                (section.get("active_generation_id") or rows[0]["id"], section)
            )
            if section.get("instructions"):
                left_out.append(
                    f"instructions of the section {section['id']} of {where}"
                )
        else:
            empty.append((where, section))
    if not versions:
        joined = copy.deepcopy(empty[0][1])
        for where, section in empty[1:]:
            _complete(joined, where, section, left_out)
        return joined
    # The later one of two texts of the same second: the order of the records decides.
    active, section = max(
        enumerate(shown),
        key=lambda row: (versions[row[1][0]]["created_at"], row[0]),
    )[1]
    for where, other in empty:
        _complete(versions[active], where, other, left_out)
    return {
        "id": section["id"],
        "title": section["title"],
        "active_generation_id": active,
        "generations": sorted(versions.values(), key=lambda row: row["created_at"]),
    }


def join_records(found):
    """
    Return one record for several with the same identifier.

    Parameters
    ----------
    found : list of tuple of (str, dict, list of dict)
        Where each record stands, the record without its sections, and its sections.

    Returns
    -------
    tuple of (list of int, dict, list of dict, list of str)
        The order of the records, from the oldest to the newest, then the joined record and
        its sections, then what the site does not show of the younger ones. The first one is
        the place of the joined record.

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
                f"{_about(first)} and {place} about {_about(record)}. "
                "Give one of them another id."
            )
    sections, left_out = {}, []
    joined = _base(rows, left_out)
    for place, record, parts in rows:
        for section in parts:
            sections.setdefault(section["id"], []).append((place, record, section))
    return (
        order,
        joined,
        [_whole(parts, first, left_out) for parts in sections.values()],
        left_out,
    )


def _whole(parts, first, left_out):
    """Return one section. What only the oldest record has stays as it is."""
    if len(parts) == 1 and parts[0][1] is first and not first.get("recipe"):
        return copy.deepcopy(parts[0][2])
    return join_section(parts, left_out)


def _about(record):
    """Return what a record is about, for a message."""
    media = record.get("media", {})
    file = next((media[key] for key in _FILES if media.get(key)), "")
    place = record.get("url") or file
    return f"“{record['title']}” ({record['kind']}{', ' + place if place else ''})"
