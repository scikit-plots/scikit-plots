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
from itertools import combinations
from urllib.parse import urlsplit, urlunsplit

from ._generation import project_section_v1_generation
from ._schema import LearnValidationError

#: Lists of a record that hold what every one of the drafts names.
_LISTS = ("domains", "related")
#: What says how one draft was made. It goes along with its texts.
_MADE = ("provenance", "recipe")
#: What a joined record has from the oldest one without a word about it.
_FIRST = ("id", "kind", "created_at", *_MADE)
#: What is said about a file. All else in ``media`` says which file it is, also what a later
#: version of the site adds, so a new kind of file is never taken for another one.
_DETAILS = ("alt", "caption", "bytes", "duration_seconds", "made_with")
#: What never changes about a version with one identifier.
_FIXED = ("created_at", "body", "provenance")
#: Signs that belong to a name when they stand directly behind it: C#, A*.
_BEHIND = "#*"
#: What only says how a sign looks, and the marks of a trade name: NFKC would make letters of them.
_NO_NAME = dict.fromkeys([*range(0xFE00, 0xFE10), ord("™"), ord("℠"), ord("®")])
#: What a DOI leads to does not depend on its case.
_DOI = ("doi.org", "dx.doi.org", "www.doi.org")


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
        rest keeps its letters, because ``/AbC`` and ``/abc`` can be two pages. A DOI has no
        case, so all of it is in lower case.
    """
    text = str(value or "").strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return text
    host = parts.netloc.lower()
    address = urlunsplit((parts.scheme.lower(), host, *parts[2:])).rstrip("/")
    return address.lower() if host in _DOI else address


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
    rules). Punctuation, spaces and pictures only separate words. What makes another name
    stays: the vowel signs of a script, signs such as ``+``, ``∇`` and ``%``, and ``#`` or
    ``*`` directly behind a word. So C, C++ and C# are three things, and "bias+variance" and
    "bias + variance" are one. Nothing is truncated, so two long titles that share a prefix
    stay different subjects.

    One pair stays apart: a capital "I" and the dotless "ı" of Turkish and a few other
    languages. A title does not say its language, and in most of them "I" belongs to "i". So "IŞIK" and "ışık" are two
    subjects, while "İstatistik" and "istatistik" are one.
    """
    text = str(value or "").translate(_NO_NAME)
    # "İ" becomes an "i" with a dot of its own. An "i" has its dot already, so this one is no other letter.
    text = unicodedata.normalize("NFKC", text).casefold().replace("i\u0307", "i")
    words = []
    for before, ch in zip(" " + text, text):
        if ch.isalnum() or unicodedata.category(ch) in {"Mn", "Mc", "Me"}:
            words.append(ch)
        elif (
            unicodedata.category(ch) in {"Sm", "Sc"}
            or ch == "%"
            or (ch in _BEHIND and not before.isspace())
        ):
            words.append(f" {ch} ")
        else:
            words.append(" ")
    return " ".join("".join(words).split())


def _which(media):
    """Return which files a medium has, without what is said about them."""
    found = {key: value for key, value in media.items() if key not in _DETAILS}
    if "images" in found:
        found["images"] = [_which(row) for row in found["images"]]
    return found


def _marks(record):
    """Return what tells that a record is about this very thing: its address and its files."""
    marks = {
        "url": normalized_url(record.get("url")),
        "files": _which(record.get("media", {})),
    }
    return {key: value for key, value in marks.items() if value}


def _same(one, two):
    """
    Return whether two records with one identifier are surely about the same thing.

    What both have must be the same. When one has only an address and the other one only a
    file, nobody can know, so they are two things.
    """
    if one["kind"] != two["kind"]:
        return False
    first, second = _marks(one), _marks(two)
    both = set(first) & set(second)
    if any(first[key] != second[key] for key in both) or (
        not both and (first or second)
    ):
        return False
    if one["kind"] == "source" and "url" in both:
        return True
    return title_key(one["title"]) == title_key(two["title"])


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
    _keep_made(joined, rows, left_out)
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


def _keep_made(joined, rows, left_out):
    """
    Keep how a record was made, where no text of its own says it.

    The texts of a record take it along (:func:`_versions`). A film has no text. Its mark
    stays on the joined record when all of them have the same one, and else it is named.
    """
    texts = [
        [text for part in parts for text in _versions(record, part)]
        for _, record, parts in rows
    ]
    for key in _MADE:
        silent = [
            not any(text.get(key) == record.get(key) for text in made)
            for (_, record, _), made in zip(rows, texts)
        ]
        values = [record.get(key) for _, record, _ in rows]
        if all(silent) and all(value == values[0] for value in values):
            if values[0]:
                joined[key] = copy.deepcopy(values[0])
            continue
        left_out += [
            f"{key} of {where}"
            for (where, _, _), value, alone in zip(rows, values, silent)
            if value and alone
        ]


def _versions(record, section):
    """
    Return the versions of one text, the first one first.

    The texts of a new record were made in one go, so the record says once how. In a joined
    record each of them needs that itself. A version that came later says it already, or its
    author did not tell.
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
            and version["created_at"] == record.get("created_at")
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


def _merged(known, row, places, left_out):
    """Return one version for two files that hold the same one."""
    older, where = places
    if any(known.get(key) != row.get(key) for key in _FIXED):
        raise LearnValidationError(
            f"AI Learn: {older} and {where} have two texts for the version {known['id']}. "
            "A version never changes. Give one of them another id."
        )
    if row.get("review") and not known.get("review"):
        known, row, where = row, known, older
    left_out += [
        f"{key} of the version {row['id']} of {where}"
        for key in ("recipe", "review")
        if row.get(key) and known.get(key) and row[key] != known[key]
    ]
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
    versions, origins, shown, empty = {}, {}, [], []
    for where, record, section in parts:
        rows = _versions(record, section)
        for row in rows:
            known, places = versions.get(row["id"]), (origins.get(row["id"]), where)
            versions[row["id"]] = (
                _merged(known, row, places, left_out) if known else row
            )
            origins.setdefault(row["id"], where)
        if rows:
            active = section.get("active_generation_id") or rows[0]["id"]
            shown.append((active, section, where))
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
    active, section, _ = max(
        enumerate(shown),
        key=lambda row: (versions[row[1][0]]["created_at"], row[0]),
    )[1]
    left_out += [
        f"title “{other['title']}” of the section {section['id']} of {where}"
        for _, other, where in shown
        if other["title"] != section["title"]
    ]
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
    first = rows[0][1]
    # Each with each: two films can both agree with a record that names only their page.
    for (where, one, _), (place, two, _) in combinations(rows, 2):
        if not _same(one, two):
            raise LearnValidationError(
                f"AI Learn: duplicate record id {one['id']}: {where} is about "
                f"{_about(one)} and {place} about {_about(two)}. "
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
    if (
        len(parts) == 1
        and parts[0][1] is first
        and not any(first.get(key) for key in _MADE)
    ):
        return copy.deepcopy(parts[0][2])
    return join_section(parts, left_out)


def _about(record):
    """Return what a record is about, for a message."""
    files = _which(record.get("media", {}))
    names = [str(value) for key, value in files.items() if key != "images"]
    names += [str(value) for row in files.get("images", ()) for value in row.values()]
    more = ", ".join([record["kind"], *filter(None, [record.get("url")]), *names])
    return f"“{record['title']}” ({more})"
