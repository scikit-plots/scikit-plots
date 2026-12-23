# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_media_cli.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Bring media files into a store, check that every place has them, make copies.

``add``
    Name a file after its content, put it with its receipt into one or more
    folders, and write its record into the catalog.
``check``
    Ask every place whether it has every file of a site.
``copy``
    Fetch what a folder lacks, from the first place that has it.

Notes
-----
**User notes.** The folders of ``add`` and ``copy`` are working copies of the
stores, or a disk. Nothing is sent anywhere: ``git push``, or a job that runs it,
is yours. ``check`` and ``copy`` need no checkout and no key: they read the list
that every build writes, ``_static/learn-media.json``, from a build or from the
published site::

    python -m <package>._sphinx_ai_learn._media_cli add talk.mp3 \
        --root docs/learn-ai --to ../course-audio \
        --title "Ridge regression in five minutes" --about topic-ridge-regression \
        --from source-hoerl-1970@"p. 55" --made-with hexgrad/Kokoro-82M

    python -m <package>._sphinx_ai_learn._media_cli check \
        https://course.readthedocs.io/en/latest/_static/learn-media.json

    python -m <package>._sphinx_ai_learn._media_cli copy \
        docs/_build/html/_static/learn-media.json --to ../course-audio-backup --kind audio

Every command can run again: what is there already is left alone.

**Developer notes.** The receipt (contract ``learn.file-receipt.v1``) stands
beside the file, so a copy that is found years later still says what it is, what
it was made from and with. It is written once and never changed. Rules:
``maintenances/_externals/_sphinx_ext/_notes/STORAGE.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from ._materialize import canonical_record_json_files, load_content_tree
from ._media import FILE_LIST, FILE_LIST_CONTRACT, files
from ._publication import _slug, publication_now
from ._schema import LearnValidationError
from ._stores import KINDS, StoreError, file_path, split_path

RECEIPT_CONTRACT = "learn.file-receipt.v1"
#: The usual Git platforms take no larger file.
GIT_LIMIT = 100_000_000
_TOO_LARGE_FOR_GIT = (
    "Git platforms refuse a file over 100 MB; keep it at Hugging Face or in another "
    "store"
)
#: Texts are looked at as a whole, so there is an end to them.
TEXT_LIMIT = 20_000_000
_TIMEOUT = 30
_CHUNK = 1 << 20
_RECORD_KIND = {"image": "whiteboard"}
_MP3 = (
    b"ID3",
    b"\xff\xfb",
    b"\xff\xfa",
    b"\xff\xf3",
    b"\xff\xf2",
    b"\xff\xe3",
    b"\xff\xe2",
)
#: What browsers play of the files that begin with "ftyp". A photograph of a phone
#: (heic) and a QuickTime film begin so, too, and they do not play everywhere.
_MP4 = (
    b"isom",
    b"iso2",
    b"iso4",
    b"iso5",
    b"iso6",
    b"mp41",
    b"mp42",
    b"avc1",
    b"M4V ",
    b"dash",
    b"MSNV",
)
#: How files begin: ending, position, bytes.
_BEGINNINGS = (
    *(("mp3", 0, text) for text in _MP3),
    *(("mp4", 4, b"ftyp" + text) for text in _MP4),
    ("m4a", 4, b"ftypM4A"),
    ("wav", 8, b"WAVE"),
    ("webp", 8, b"WEBP"),
    ("ogg", 0, b"OggS"),
    ("flac", 0, b"fLaC"),
    ("png", 0, b"\x89PNG\r\n\x1a\n"),
    ("jpg", 0, b"\xff\xd8\xff"),
    ("pdf", 0, b"%PDF-"),
)
_TEXTS = ("md", "rst", "txt", "svg")
_ACTIVE = re.compile(
    r"<script|<foreignObject|javascript:|\son[a-z]+\s*=", re.IGNORECASE
)
#: Answers for every film that a page may show, and for no other.
_YOUTUBE = (
    "https://www.youtube.com/oembed?format=json&url=https://www.youtube.com/watch?v="
)


class MediaError(RuntimeError):
    """Something that the person at the keyboard can put right."""


# -- a file ----------------------------------------------------------------


def what_is(name, data):
    """
    Return the kind and the ending of a file, from its content.

    Parameters
    ----------
    name : str
        Its name. Only a text needs it: all others say themselves what they are.
    data : bytes
        The content. The beginning is enough, but for a text.

    Raises
    ------
    MediaError
        When it is nothing that a page can show.
    """
    ending = next(
        (known for known, at, text in _BEGINNINGS if data[at:].startswith(text)), ""
    )
    # A Matroska film begins in the same way, and browsers do not play it.
    if data.startswith(b"\x1aE\xdf\xa3") and b"webm" in data[:64]:
        ending = "webm"
    if not ending:
        ending = _text_ending(name, data)
    for kind, endings in KINDS.items():
        if ending in endings:
            return kind, ending
    known = sorted({name for endings in KINDS.values() for name in endings})
    raise MediaError(f"{name}: not one of {', '.join(known)}")


def _text_ending(name, data):
    """Return the ending of a text file, or "" when it is no text."""
    ending = name.rpartition(".")[2].lower()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    if ending not in _TEXTS or "\0" in text:
        return ""
    if ending == "svg":
        if "<svg" not in text:
            return ""
        if _ACTIVE.search(text):
            raise MediaError(f"{name}: this picture holds a script")
    return ending


def _pour(source, out=None, most=float("inf")):
    """
    Read a file to its end, piece by piece, and write it to *out*.

    Returns
    -------
    digest : str
        The SHA-256 of the content.
    size : int
        Its length. A server may never stop, so it is at most *most* + 1.
    """
    digest, size = hashlib.sha256(), 0
    while part := source.read(min(_CHUNK, most + 1 - size)):
        digest.update(part)
        size += len(part)
        if out:
            out.write(part)
    return digest.hexdigest(), size


def _compare(source, path, size, out=None):
    """Read a file. Raise when its content is not the one that its name says."""
    if _pour(source, out, size)[0] != split_path(path)[1]:
        raise MediaError("the content is not the one that the name says")


@contextmanager
def _whole(path):
    """Open a file that is at *path* once it is complete, and never before."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=".part-")
    try:
        with os.fdopen(handle, "wb") as out:
            yield out
        Path(name).chmod(0o644)
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def _put_receipt(target, receipt):
    """Put a receipt beside the file *target*. One that is there stays."""
    note = target.with_suffix(".json")
    if receipt and not note.exists():
        with _whole(note) as out:
            out.write(receipt)


def _put(folder, path, size, address, receipt):
    """
    Put the file at *address* into *folder*, unless it is there.

    Parameters
    ----------
    folder : path-like
        Where the kinds of files have their folders.
    path : str
        See :func:`_stores.file_path`.
    size : int
        How many bytes it has.
    address : str or pathlib.Path
        Where it comes from.
    receipt : callable
        Returns the receipt, or nothing. It is asked only for a new file.

    Returns
    -------
    bool
        Whether the folder did not have it. A damaged file counts as missing.
    """
    target = Path(folder, path)
    if not look(target, path, size, deep=True):
        return False
    with _open(address) as source, _whole(target) as out:
        _compare(source, path, size, out)
        # Before the file has its name: a run that was stopped does both again.
        _put_receipt(target, receipt())
    return True


# -- add ---------------------------------------------------------------------


def _citation(text, records):
    """Return the source that ``ID@place`` names, and where in it."""
    identity, _at, locator = text.partition("@")
    source = records.get(identity)
    if not source or source["kind"] != "source":
        raise MediaError(f"--from {identity}: the catalog has no such source")
    return source, locator.strip() or "whole source"


def _about(name, records):
    """Return the record that a file belongs to."""
    if name not in records:
        raise MediaError(f"--about {name}: the catalog has no such record")
    return records[name]


def _free_name(kind, title, records):
    """Return an identifier for a new record, with a number when it is taken."""
    base = identity = f"{kind}-{_slug(title)}"
    number = 1
    while identity in records:
        number += 1
        identity = f"{base}-{number}"
    return identity


def _record(options, kind, media, about, cited):
    """Return the record of a new file. What nobody said is not in it."""
    said = {
        "duration_seconds": options.seconds,
        "youtube_id": options.youtube,
        "made_with": options.made_with,
        "alt": options.alt if kind == "image" else "",
    }
    record = {
        "kind": _RECORD_KIND.get(kind, kind),
        "title": options.title,
        "summary": options.summary,
        "domains": sorted({name for row in about for name in row["domains"]}),
        "related": [row["id"] for row in about],
        "media": {**media, **{name: value for name, value in said.items() if value}},
        "sections": [],
    }
    if options.credit:
        record["authors"] = [options.credit]
    if cited:
        citations = [{"source_id": row["id"], "locator": place} for row, place in cited]
        record["sections"].append(
            {"id": "evidence", "title": "Sources", "body": "", "citations": citations}
        )
    return record


def _note(options, media, about, cited, facts):
    """Return the receipt: what a file is, for somebody who has only the file."""
    receipt = {
        "contract": RECEIPT_CONTRACT,
        **media,
        **facts,
        "title": options.title,
        "made_with": options.made_with,
        "made_from": [
            {
                "id": row["id"],
                "title": row["title"],
                "url": row["url"],
                "locator": place,
            }
            for row, place in cited
        ],
        "about": [{"id": row["id"], "title": row["title"]} for row in about],
        "credit": options.credit,
        "license": options.license,
    }
    text = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True)
    return (text + "\n").encode()


def add(options):
    """Bring one file into the stores and the catalog. Return what was done."""
    file = Path(options.file)
    with file.open("rb") as source:
        kind, ending = what_is(file.name, source.read(TEXT_LIMIT))
        source.seek(0)
        digest, size = _pour(source)
    if ending in _TEXTS and size > TEXT_LIMIT:
        raise MediaError(f"{file.name}: too long for a text")
    if kind == "image" and not options.alt:
        raise MediaError(
            "--alt: say what is in the picture, for those who cannot see it"
        )
    media = {"path": file_path(kind, digest, ending), "bytes": size}
    tree, now = load_content_tree(options.root), publication_now()
    records = {row["id"]: row for row in tree.catalog["subjects"]}
    about = [_about(name, records) for name in options.about]
    cited = [_citation(text, records) for text in options.sources]
    record = _record(options, kind, media, about, cited)
    record["id"] = _free_name(record["kind"], options.title, records)
    record["created_at"] = now
    users = [
        row["id"]
        for row in records.values()
        if any(item.get("path") == media["path"] for item in files(row))
    ]
    pages = (
        {} if users else canonical_record_json_files(record, tree.prompts, tree.skills)
    )
    result = {
        **media,
        "record": users[0] if users else record["id"],
        "new_record": not users,
        "folders": [],
        "files": sorted(name.as_posix() for name in pages),
        "warnings": [_TOO_LARGE_FOR_GIT] if size > GIT_LIMIT else [],
    }
    if options.dry_run:
        return result
    facts = {"stored_at": now, "catalog": tree.catalog["revision"]}
    note = _note(options, media, about, cited, facts)
    for folder in options.to:
        fresh = _put(folder, media["path"], size, file, lambda: note)
        _put_receipt(Path(folder, media["path"]), note)
        result["folders"].append({"folder": str(folder), "new": fresh})
    # The record comes last: it never names a file that is nowhere.
    for name, raw in pages.items():
        with _whole(Path(options.root, *name.parts)) as out:
            out.write(raw)
    return result


# -- check and copy ----------------------------------------------------------


def _open(address, first_byte_only=False):
    """Open an address of the web or of this disk."""
    if "://" not in str(address):
        return Path(address).open("rb")
    if urlsplit(address).scheme not in {"http", "https"}:
        raise MediaError(f"{address}: not an address of the web")
    headers = {"Accept-Encoding": "identity", "User-Agent": "ai-learn-media/1"}
    if first_byte_only:
        headers["Range"] = "bytes=0-0"
    request = urllib.request.Request(address, headers=headers)  # noqa: S310
    return urllib.request.urlopen(request, timeout=_TIMEOUT)  # noqa: S310


def _size(answer, address):
    """Return how large a file is, without reading it, or ``None``."""
    if "://" not in str(address):
        return Path(address).stat().st_size
    whole = (answer.headers.get("Content-Range") or "").rpartition("/")[2]
    text = whole or answer.headers.get("Content-Length") or ""
    return int(text) if text.isdigit() else None


def _ask(address, path, size, deep):
    """Look once. Return what is wrong, or "", and whether asking again may help."""
    try:
        with _open(address, first_byte_only=not deep) as answer:
            if deep:
                _compare(answer, path, size)
                return "", False
            found = _size(answer, address)
    except urllib.error.HTTPError as exc:
        words = "not there" if exc.code in {404, 410} else f"answers {exc.code}"
        return words, exc.code in {429, 500, 502, 503, 504}
    except FileNotFoundError:
        return "not there", False
    except MediaError as exc:
        return str(exc), False
    except (OSError, HTTPException) as exc:
        return f"no answer ({getattr(exc, 'reason', exc)})", True
    wrong = size is not None and found not in (None, size)
    return f"{found} bytes instead of {size}" if wrong else "", False


def look(address, path, size, deep=False):
    """
    Say whether a place has a file.

    Parameters
    ----------
    address : str or pathlib.Path
        Where it should be.
    path : str
        Its path in the store, which holds its checksum.
    size : int or None
        Its size, or ``None`` when any answer will do.
    deep : bool, default=False
        Read it and compare the checksum. By default only its size is asked for.

    Returns
    -------
    str
        "" when the file is there, otherwise what is wrong.
    """
    problem, again = _ask(address, path, size, deep)
    if again:
        time.sleep(2)
        problem, _again = _ask(address, path, size, deep)
    return problem


def load_list(source):
    """Return the list of files of a site, with addresses that work from here."""
    try:
        with _open(source) as answer:
            found = json.loads(answer.read(64 * _CHUNK))
    except (OSError, HTTPException, ValueError) as exc:
        raise MediaError(f"{source}: cannot be read ({exc})") from exc
    if not isinstance(found, dict) or found.get("contract") != FILE_LIST_CONTRACT:
        raise MediaError(f"{source}: not a list of files; it is _static/{FILE_LIST}")
    web = "://" in str(source)
    for row in found["files"]:
        split_path(row["path"])
        for place in row["places"]:
            if "://" in place["address"]:
                continue
            # The list is in _static; such an address is from the root of the site.
            place["address"] = (
                urljoin(str(source), "../" + place["address"])
                if web
                else str(Path(source).parent.parent / place["address"])
            )
    return found


def _wanted(options, path):
    """Tell whether the kind of a file was asked for."""
    return not options.kind or split_path(path)[0] in options.kind


def check(options):
    """Ask every place for every file. Return what was found, one row for each."""
    found = load_list(options.list)
    asked = [
        (row, place)
        for row in found["files"]
        if _wanted(options, row["path"])
        for place in row["places"]
    ]
    films = [] if options.kind and "video" not in options.kind else found["films"]

    def ask(pair):
        row, place = pair
        return {
            "path": row["path"],
            "role": place["role"],
            "place": place["name"],
            "problem": look(place["address"], row["path"], row["bytes"], options.deep),
            "used_by": row["used_by"],
        }

    def ask_youtube(film):
        problem = look(_YOUTUBE + film["youtube_id"], "", None)
        return {
            "path": film["youtube_id"],
            "role": "player",
            "place": "YouTube",
            "problem": problem and f"cannot be shown: {problem}",
            "used_by": film["used_by"],
        }

    # Few at a time: the places count how often one address asks.
    with ThreadPoolExecutor(max_workers=4) as workers:
        return [*workers.map(ask, asked), *workers.map(ask_youtube, films)]


def copy(options):
    """Fetch what a folder lacks. Return one row for each file of the list."""
    wanted = [
        row for row in load_list(options.list)["files"] if _wanted(options, row["path"])
    ]
    rows = []
    for number, row in enumerate(wanted, 1):
        path, problems, done = row["path"], [], ""
        for place in row["places"]:
            address = place["address"]
            try:
                fresh = _put(
                    options.to,
                    path,
                    row["bytes"],
                    address,
                    partial(_receipt, address, path),
                )
            except (OSError, HTTPException, MediaError) as exc:
                problems.append(f"{place['name']}: {exc}")
                continue
            done = "copied" if fresh else "there"
            break
        if done != "there":
            # Films take their time, and somebody may be waiting.
            sys.stderr.write(f"{number} of {len(wanted)}: {path} {done or 'failed'}\n")
        rows.append(
            {
                "path": path,
                "done": done,
                "problem": "" if done else "; ".join(problems),
                "used_by": row["used_by"],
            }
        )
    return rows


def _receipt(address, path):
    """Return the receipt beside a file, or nothing: a file is of use without it."""
    note = path.rpartition(".")[0] + ".json"
    try:
        with _open(
            address.replace(path, note)
            if "://" in address
            else Path(address).with_suffix(".json")
        ) as answer:
            raw = answer.read(_CHUNK)
        return raw if json.loads(raw).get("contract") == RECEIPT_CONTRACT else b""
    except (OSError, HTTPException, ValueError, AttributeError):
        return b""


# -- the command -------------------------------------------------------------


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m <package>._sphinx_ai_learn._media_cli",
        description="Keep the media files of an AI Learn site.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "add", help="bring a file into a store and the catalog"
    )
    command.add_argument("file")
    command.add_argument(
        "--root", required=True, help="the catalog, such as docs/learn-ai"
    )
    command.add_argument(
        "--to",
        action="append",
        default=[],
        required=True,
        metavar="FOLDER",
        help="working copy of the store; repeat it for a copy",
    )
    command.add_argument("--title", required=True)
    command.add_argument("--summary", default="")
    command.add_argument(
        "--about",
        action="append",
        default=[],
        metavar="ID",
        help="record that the file belongs to, such as a topic",
    )
    command.add_argument(
        "--from",
        action="append",
        default=[],
        dest="sources",
        metavar="ID[@PLACE]",
        help='source that it was made from: source-a@"p. 12"',
    )
    command.add_argument(
        "--made-with", default="", metavar="MODEL", help="the AI model that made it"
    )
    command.add_argument("--credit", default="", help="public name of who made it")
    command.add_argument("--license", default="", help="such as CC-BY-4.0")
    command.add_argument("--alt", default="", help="what is in the picture")
    command.add_argument(
        "--seconds", type=float, help="length of a recording or a film"
    )
    command.add_argument(
        "--youtube", default="", metavar="ID", help="the same film on YouTube"
    )
    command.add_argument(
        "--dry-run", action="store_true", help="say what would be done"
    )
    for name, text in (
        ("check", "ask every place for every file"),
        ("copy", "fetch what a folder lacks"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument(
            "list", help=f"_static/{FILE_LIST} of a build or of a published site"
        )
        command.add_argument(
            "--kind",
            action="append",
            choices=sorted(KINDS),
            help="only these; repeat it",
        )
        if name == "check":
            command.add_argument(
                "--deep",
                action="store_true",
                help="read the files and compare checksums",
            )
        else:
            command.add_argument("--to", required=True, metavar="FOLDER")
    for command in commands.choices.values():
        command.add_argument("--json", action="store_true", help="answer as JSON")
    return parser


def _in_words(command, result):
    """Say what a command did: first how much, then what is wrong."""
    if command == "add":
        lines = [f"Careful: {text}" for text in result["warnings"]]
        lines.append(f"{result['path']} ({result['bytes']} bytes)")
        lines += [
            f"  {'stored in' if row['new'] else 'was already in'} {row['folder']}"
            for row in result["folders"]
        ]
        done = "new record" if result["new_record"] else "already used by"
        return "\n".join([*lines, f"  {done} {result['record']}"])
    groups = {}
    for row in result:
        name = (
            f"{row['role']:<6}  {row['place']}"
            if command == "check"
            else row["done"] or "not copied"
        )
        groups.setdefault(name, []).append(row)
    lines = []
    for name, rows in groups.items():
        bad = sum(bool(row["problem"]) for row in rows)
        state = f"{bad} with a problem" if bad else "all there"
        lines.append(
            f"{name}: {len(rows)}" + (f", {state}" if command == "check" else "")
        )
    lines += [
        "  ".join(
            [
                row["path"],
                *([row["place"]] if "place" in row else []),
                row["problem"],
                f"(used by {', '.join(row['used_by'])})",
            ]
        )
        for row in result
        if row["problem"]
    ]
    return "\n".join(lines) or "The list names no file in a store."


def main(argv=None):
    """
    Run the command line.

    Returns
    -------
    int
        0 when everything is as it should be, 1 when a place lacks a file, 2 when
        the command could not be carried out.
    """
    options = _parser().parse_args(argv)
    try:
        result = {"add": add, "check": check, "copy": copy}[options.command](options)
    except (MediaError, StoreError, LearnValidationError, OSError) as exc:
        sys.stderr.write(f"media: {exc}\n")
        return 2
    text = (
        json.dumps(result, ensure_ascii=False, indent=1)
        if options.json
        else _in_words(options.command, result)
    )
    sys.stdout.write(text + "\n")
    return int(options.command != "add" and any(row["problem"] for row in result))


if __name__ == "__main__":
    raise SystemExit(main())
