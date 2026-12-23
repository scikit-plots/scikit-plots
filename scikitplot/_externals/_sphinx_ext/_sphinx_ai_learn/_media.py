# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_media.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The files that records name: recordings, films, pictures and documents.

A record holds the facts about a file and never the file itself. The file is in
the site (``src`` or ``image``, below ``/_static/``) or in a store (``path``),
and only the setting ``ai_learn_media_store`` says where that store is. So a site
can move its files without a change to a record.

Notes
-----
**Developer notes.** Without Sphinx, so that the pages, the lists and the command
line answer in the same way. An address is a tuple of places: the main one first,
then its copies. An address without a server is relative to the root of the site.

Examples
--------
>>> media = {"path": "audio/ab/" + "ab" * 32 + ".mp3", "bytes": 73421}
>>> in_words({**media, "duration_seconds": 72.6})
'MP3 · 1 min 13 s · 73 KB'
"""

from __future__ import annotations

from pathlib import Path

from ._stores import KINDS, PLAYER

#: The list of all files of a site, written beside its pages.
FILE_LIST = "learn-media.json"
FILE_LIST_CONTRACT = "learn.media-files.v1"

#: What kind of file belongs to a kind of record.
FILE_KIND = {
    "audio": "audio",
    "document": "document",
    "video": "video",
    "whiteboard": "image",
}
_KB = 1000
_MINUTE = 60
#: "7.3 MB", but "73 MB": below this a tenth tells something.
_TENTHS = 10


def whiteboard_images(record):
    """Return the pictures of a whiteboard, in order, each with its description."""
    if record.get("kind") != "whiteboard":
        return []
    media = record.get("media", {})
    first = {
        key: value for key, value in media.items() if key not in {"images", "made_with"}
    }
    return ([first] if first else []) + list(media.get("images", []))


def files(record):
    """Return the files that a record names, each with its facts."""
    if record.get("kind") not in FILE_KIND:
        return []
    rows = whiteboard_images(record) or [record.get("media", {})]
    return [row for row in rows if {"path", "src", "image"} & set(row)]


def mime_type(row):
    """Return the type of a file, from its ending."""
    name = row.get("path") or row.get("src") or row.get("image") or ""
    ending = name.rpartition(".")[2].lower()
    return next((kind[ending] for kind in KINDS.values() if ending in kind), "")


def addresses(stores, record, row):
    """
    Return where a file is: the main place first, then its copies.

    Parameters
    ----------
    stores : dict
        What :func:`_stores.media_stores` made of the setting.
    record : dict
        The record that names the file.
    row : dict
        One entry of :func:`files`.

    Returns
    -------
    tuple of str
        Empty when the file is in a store and the site has none for its kind.
    """
    own = row.get("src") or row.get("image")
    if own:
        return (own.lstrip("/"),)
    return tuple(
        store.address(row["path"]).lstrip("/")
        for store in stores.get(FILE_KIND[record["kind"]], ())
        if store.role != "player"
    )


def film(stores, record, players=True):
    """
    Return how a film is shown: on YouTube, or as a file.

    Parameters
    ----------
    stores : dict
        What :func:`_stores.media_stores` made of the setting. The order of the
        places of ``video`` decides; without them YouTube comes first.
    record : dict
        A record of kind ``video``.
    players : bool, default=True
        Whether the site shows players of other sites.

    Returns
    -------
    youtube : str
        The identifier of the film on YouTube, or "".
    places : tuple of str
        The addresses of the file, when it is shown instead.
    """
    media, order = record.get("media", {}), stores.get("video", ())
    youtube = media.get("youtube_id", "") if players else ""
    places = next((addresses(stores, record, row) for row in files(record)), ())
    if youtube and places and order and order[0].platform != PLAYER:
        youtube = ""
    return youtube, () if youtube else places


def in_words(row):
    """Return type, length and size of a file for a reader, as far as they are known."""
    name = row.get("path") or row.get("src") or row.get("image") or ""
    parts = [name.rpartition(".")[2].upper()]
    if row.get("duration_seconds"):
        minutes, seconds = divmod(round(row["duration_seconds"]), _MINUTE)
        parts.append(f"{minutes} min {seconds} s" if minutes else f"{seconds} s")
    if row.get("bytes"):
        size, unit = row["bytes"], "bytes"
        for larger in ("KB", "MB", "GB"):
            if size < _KB:
                break
            size, unit = size / _KB, larger
        number = f"{size:.1f}".replace(".0", "") if size < _TENTHS else round(size)
        parts.append(f"{number} {unit}")
    return " · ".join(part for part in parts if part)


def without_a_store(stores, records):
    """Return a line for each file in a store that the site does not name."""
    return [
        f"{record['id']} ({FILE_KIND[record['kind']]}): {row['path']}"
        for record in records
        for row in files(record)
        if "path" in row and not addresses(stores, record, row)
    ]


def not_in_the_site(records, stores, folders):
    """
    Return what is wrong with the files that the site itself should have.

    Parameters
    ----------
    records : iterable of dict
        The records of the catalog.
    stores : dict
        What :func:`_stores.media_stores` made of the setting.
    folders : iterable of pathlib.Path
        The folders that become ``_static``.

    Returns
    -------
    list of str
        One line for each file that is missing or has another size. Pictures in
        ``image`` are left out: Sphinx itself speaks up for them.
    """
    folders, problems = list(folders), []
    for record in records:
        for row in files(record):
            if "image" in row:
                continue
            for place in addresses(stores, record, row):
                root, _slash, rest = place.partition("/")
                if root != "_static":
                    continue
                found = [Path(folder, rest) for folder in folders]
                found = [path for path in found if path.is_file()]
                if not found:
                    problems.append(f"{record['id']}: there is no file /{place}")
                elif (
                    row.get("bytes", found[0].stat().st_size) != found[0].stat().st_size
                ):
                    problems.append(
                        f"{record['id']}: /{place} has {found[0].stat().st_size} "
                        f"bytes, and the record says {row['bytes']}"
                    )
    return problems


def file_list(records, stores):
    """
    Return every file of the site that is in a store, and where.

    Parameters
    ----------
    records : iterable of dict
        The records of the catalog.
    stores : dict
        What :func:`_stores.media_stores` made of the setting.

    Returns
    -------
    dict
        Contract ``learn.media-files.v1``; empty when no record names a file in a
        store or a film on YouTube. It says nothing that the pages do not say.
        ``python -m … ._media_cli check`` reads it, from a build or from the web.
    """
    found, films = {}, {}
    for record in records:
        youtube = record.get("media", {}).get("youtube_id")
        if youtube:
            films.setdefault(youtube, []).append(record["id"])
        for row in files(record):
            if "path" not in row:
                continue
            places = [
                {
                    "role": store.role,
                    "name": store.label,
                    "address": store.address(row["path"]).lstrip("/"),
                }
                for store in stores.get(FILE_KIND[record["kind"]], ())
                if store.role != "player"
            ]
            entry = found.setdefault(
                row["path"],
                {
                    "path": row["path"],
                    "bytes": row["bytes"],
                    "used_by": [],
                    "places": places,
                },
            )
            entry["used_by"].append(record["id"])
    if not found and not films:
        return {}
    return {
        "contract": FILE_LIST_CONTRACT,
        "files": [found[path] for path in sorted(found)],
        "films": [
            {"youtube_id": name, "used_by": films[name]} for name in sorted(films)
        ],
    }
