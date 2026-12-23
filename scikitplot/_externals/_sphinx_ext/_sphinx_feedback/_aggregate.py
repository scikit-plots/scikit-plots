"""
Count the reviewed page feedback a docs build shows, from stored event files.

The GitHub and git providers store one reviewed event per file at
``<folder>/pages/<page digest>/<feedback id>.json``, where ``<folder>`` is the
route's ``paths.feedback``. A docs build of the repository that holds that
folder therefore has every reviewed event of its site and channel in its own
checkout: this module counts them, and nothing else.

Notes
-----
**User notes.** There is no snapshot to regenerate: a merged review pull
request adds an event file, and the next build counts it. A store that is
not a folder in the docs repository (SQLite, a webhook, another repository)
is exported into the same layout first (``python -m ... export``).

**Developer notes.** Only the exact provider layout is read; any other file
under the folder is ignored, except that a symbolic link anywhere below it is
an error (a link could count files from outside the repository). Every event
file is decoded with the durable-event contract and must sit at the path its
own site, page and id give; one invalid or misfiled file stops the build, so
a count is never silently partial. Events of other sites or channels are
skipped and counted, because a route may keep several in one folder.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ._contracts import (
    FeedbackValidationError,
    decode_feedback_event,
    normalize_channel,
    normalize_page_revision,
    normalize_site_id,
    page_digest,
    tally_pages,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "MAX_EVENT_FILES",
    "MAX_EVENT_FILE_BYTES",
    "EventCount",
    "count_event_files",
    "iter_event_files",
    "read_event_file",
]

#: Largest event file read; a reviewed event is a few kilobytes.
MAX_EVENT_FILE_BYTES = 64 * 1024
#: Most event files counted in one folder.
MAX_EVENT_FILES = 1_000_000

_EVENT_FILE_RE = re.compile(r"(feedback-[0-9a-f]{48})\.json\Z")
_BUCKET_RE = re.compile(r"[0-9a-f]{24}\Z")


@dataclass(frozen=True)
class EventCount:
    """
    The counted feedback of one site and channel.

    Attributes
    ----------
    pages : dict
        Page ID to ``count``, ``score``, ``positive_count``,
        ``negative_count`` and ``neutral_count`` (see :func:`tally_pages`).
    files : int
        Event files read.
    counted : int
        Events counted for the site, channel and page revision.
    skipped : int
        Valid events of another site, channel or page revision.
    reasons : int
        Texts that belong to a rating given with one press. They are read and
        checked, but only the rating counts.
    """

    pages: dict[str, dict[str, int]]
    files: int
    counted: int
    skipped: int
    reasons: int = 0


def iter_event_files(root: Path) -> Iterator[Path]:
    """
    Yield the provider event files under *root* in a stable order.

    Parameters
    ----------
    root : pathlib.Path
        An existing folder.

    Yields
    ------
    pathlib.Path
        Files at ``pages/<24 hex>/feedback-<48 hex>.json`` below *root*.

    Raises
    ------
    ValueError
        If *root* or anything below it is a symbolic link, or more than
        :data:`MAX_EVENT_FILES` event files are found.
    """
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"feedback event folder must not be a symbolic link: {root}")
    found = 0
    for current, directories, files in os.walk(root, followlinks=False):
        directories.sort()
        here = Path(current)
        for name in (*directories, *files):
            if (here / name).is_symlink():
                raise ValueError(
                    f"feedback event folder contains a symbolic link: {here / name}"
                )
        if not (_BUCKET_RE.fullmatch(here.name) and here.parent.name == "pages"):
            continue
        for name in sorted(files):
            if _EVENT_FILE_RE.fullmatch(name):
                found += 1
                if found > MAX_EVENT_FILES:
                    raise ValueError(
                        f"feedback event folder holds more than {MAX_EVENT_FILES} events"
                    )
                yield here / name


def read_event_file(path: Path) -> dict:
    """
    Decode one event file and check that it sits where its content says.

    Parameters
    ----------
    path : pathlib.Path
        A file yielded by :func:`iter_event_files`.

    Returns
    -------
    dict
        The validated durable event.

    Raises
    ------
    ValueError
        If the file is larger than :data:`MAX_EVENT_FILE_BYTES`, is not a
        valid durable event, or its folder or name differs from the page
        digest and feedback id of its content.
    """
    if path.stat().st_size > MAX_EVENT_FILE_BYTES:
        raise ValueError(f"feedback event file is larger than 64 KiB: {path}")
    try:
        event = decode_feedback_event(path.read_bytes())
    except FeedbackValidationError as exc:
        raise ValueError(f"invalid feedback event file {path}: {exc}") from exc
    expected_bucket = page_digest(event["site_id"], event["page_id"])
    if path.stem != event["feedback"]["id"] or path.parent.name != expected_bucket:
        raise ValueError(
            f"feedback event file {path} is not where its site, page and id put it "
            f"(pages/{expected_bucket}/{event['feedback']['id']}.json)"
        )
    return event


def count_event_files(
    root: str | Path,
    *,
    site_id: str,
    channel: str,
    page_revision: str = "",
) -> EventCount:
    """
    Count the reviewed events of one site and channel stored under *root*.

    Parameters
    ----------
    root : str or pathlib.Path
        The folder a route's ``paths.feedback`` names, as checked out. A
        folder that does not exist holds no events (a new channel).
    site_id : str
        Site whose events are counted.
    channel : str
        Docs channel whose events are counted.
    page_revision : str, default ""
        When not empty, only events of this page revision are counted, so a
        rebuilt page does not inherit an older revision's feedback.

    Returns
    -------
    EventCount
        Page tallies and file counts.

    Raises
    ------
    ValueError
        If an argument is invalid, *root* is not a folder, or an event file
        is invalid, misfiled, too large, a symbolic link, or reuses a
        feedback id with other content.

    Notes
    -----
    **Developer notes.** The folder is the complete reviewed set of its
    route by construction (only merged reviews add files), so a page absent
    from :attr:`EventCount.pages` has zero reviewed events. Events are
    tallied as they are read; only their ids are kept, to refuse a reused id.

    Examples
    --------
    >>> count_event_files("missing-folder", site_id="docs", channel="dev").pages
    {}
    """
    site_id = normalize_site_id(site_id)
    channel = normalize_channel(channel)
    revision = normalize_page_revision(page_revision) if page_revision else ""
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"feedback event folder must not be a symbolic link: {root}")
    if not root.exists():
        return EventCount(pages={}, files=0, counted=0, skipped=0)
    if not root.is_dir():
        raise ValueError(f"feedback event folder is not a folder: {root}")
    seen: set[str] = set()
    tally = {"files": 0, "counted": 0, "skipped": 0, "reasons": 0}

    def selected() -> Iterator[dict]:
        for path in iter_event_files(root):
            tally["files"] += 1
            event = read_event_file(path)
            event_id = event["feedback"]["id"]
            if event_id in seen:
                raise ValueError(f"feedback id {event_id} is stored twice under {root}")
            seen.add(event_id)
            if (
                event["site_id"] != site_id
                or event["channel"] != channel
                or (revision and event.get("page_revision", "") != revision)
            ):
                tally["skipped"] += 1
                continue
            is_reason = event["feedback"]["mode"] == "reason"
            tally["reasons" if is_reason else "counted"] += 1
            yield event

    pages = tally_pages(selected())
    return EventCount(pages=pages, **tally)
