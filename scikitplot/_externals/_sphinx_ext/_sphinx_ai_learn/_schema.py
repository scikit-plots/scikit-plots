# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_schema.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Bounded, Sphinx-free contracts for normalized learning data and drafts.

Canonical repository input is validated by the JSON artifact-tree materializer.
Bodies remain plain text and are never interpreted as RST or HTML.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit

CATALOG_CONTRACT = "learn.catalog.v3"
CONTRIBUTION_CONTRACT = "learn.contribution.v1"
#: All records with their published texts. Every reader of *Explore a topic* loads them.
MAX_BYTES = 2 * 1024 * 1024
MAX_SUBJECTS = 1000
MAX_SUBJECT_SECTIONS = 256
#: The line below a title is read at a glance.
MAX_LEAD_CHARS = 500
MAX_WHITEBOARD_IMAGES = 100
#: Only against mistakes: a film of some hours is smaller.
MAX_FILE_BYTES = 5 * 1024**3
_ASCII_SPACE = 32
_ASCII_DELETE = 127
KINDS = (
    "topic",
    "problem",
    "source",
    "skill",
    "whiteboard",
    "video",
    "audio",
    "document",
)
ID_PATTERN = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
# Public reviewed-feedback event ids are current 192-bit browser CSPRNG nonces.
# Older event-id shapes are intentionally not accepted by the upgraded system.
FEEDBACK_EVENT_ID_PATTERN = re.compile(r"feedback-[0-9a-f]{48}\Z")
# Sidecar storage is append-only, so cap one generation independently of the
# global JSON-file ceiling.  This still supports four-digit community counts
# while preventing one hot generation from monopolizing build memory/files.
MAX_REVIEWED_FEEDBACK_EVENTS = 4096
from ._registry import TOPIC_SECTIONS_AFTER_INTERACTIONS, TOPIC_SECTIONS_BEFORE_PROMPTS
from ._stores import KINDS as KINDS_OF_FILES
from ._stores import StoreError, split_path

SECTION_PRESETS = tuple(
    (row[0], row[1])
    for row in (*TOPIC_SECTIONS_BEFORE_PROMPTS, *TOPIC_SECTIONS_AFTER_INTERACTIONS)
    if row[3] == "text"
)

DOMAINS = (
    "artificial-intelligence",
    "machine-learning",
    "deep-learning",
    "statistics",
    "data-science",
    "data-analytics",
    "data-visualization",
    "data-engineering",
)


class LearnValidationError(ValueError):
    """A stable contract error with a field path, without echoing input."""


def is_contained_relative_path(value: object) -> bool:
    r"""
    Tell whether joining *value* to a folder keeps the result inside it.

    Parameters
    ----------
    value : str
        A relative path from untrusted input, for example ``"docs/a.json"``.

    Returns
    -------
    bool
        ``False`` when *value* is not a non-empty string without NUL, has a
        drive or a root under POSIX or Windows rules, or has a ``..`` part
        under either; ``True`` otherwise.

    Notes
    -----
    **User notes.** A path that is safe on Linux can still leave the folder
    on Windows: ``"/x"`` and ``"\x"`` go to the drive root, ``"C:x"`` to
    another drive. Such a path is refused on every platform, so a manifest
    or archive that one machine accepts is accepted by every machine.

    **Developer notes.** ``Path.is_absolute`` is the wrong question: it asks
    whether a path needs a base, not whether joining it keeps it inside the
    base, and on Windows ``"/x"`` and ``"C:x"`` are not absolute. The check
    is lexical. A caller that writes or reads the joined path still refuses
    symbolic links on the way. The same function, with the same text, lives
    in each package that must stay self-contained; a shared test runs every
    copy against one case table.

    Examples
    --------
    >>> is_contained_relative_path("docs/a.json")
    True
    >>> [is_contained_relative_path(v) for v in ("/x", "C:x", "a\\..\\..\\x")]
    [False, False, False]
    """
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    for flavour in (PurePosixPath, PureWindowsPath):
        pure = flavour(value)
        if pure.anchor or ".." in pure.parts:
            return False
    return True


def _object(value, allowed, required, path):
    if not isinstance(value, dict):
        raise LearnValidationError(f"{path}: expected object")
    if set(value) - set(allowed) or set(required) - set(value):
        raise LearnValidationError(f"{path}: unexpected or missing fields")
    return value


def _text(value, path, limit, *, empty=False, multiline=False):
    if not isinstance(value, str) or len(value) > limit:
        raise LearnValidationError(f"{path}: invalid text length or type")
    if any(
        (ord(c) < _ASCII_SPACE and not (multiline and c in "\n\t\r"))
        or ord(c) == _ASCII_DELETE
        for c in value
    ):
        raise LearnValidationError(f"{path}: control characters are not allowed")
    value = value.strip()
    if not empty and not value:
        raise LearnValidationError(f"{path}: text is required")
    return value


def _id(value, path):
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise LearnValidationError(f"{path}: invalid identifier")
    return value


def _list(value, path, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise LearnValidationError(f"{path}: invalid list")
    return value


def _ids(value, path, maximum):
    rows = [_id(x, path) for x in _list(value, path, maximum)]
    if len(rows) != len(set(rows)):
        raise LearnValidationError(f"{path}: duplicate identifiers")
    return rows


def public_url(value, path="url"):
    """Validate a passive public link; this function performs no network I/O."""
    value = _text(value, path, 2048)
    try:
        parsed = urlsplit(value)
        port = parsed.port
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or "\\" in value
            or any(c.isspace() for c in value)
            or port not in (None, 443)
        ):
            raise ValueError
    except ValueError as exc:
        raise LearnValidationError(
            f"{path}: expected HTTPS URL without credentials"
        ) from exc
    return value


def _citations(value, path):
    result = []
    for row in _list(value, path, 32):
        _object(row, ("source_id", "locator"), ("source_id", "locator"), path)
        result.append(
            {
                "source_id": _id(row["source_id"], path + ".source_id"),
                "locator": _text(row["locator"], path + ".locator", 500),
            }
        )
    return result


def _links(value, path):
    """Validate passive, source-authored links shown inside social sections."""
    result = []
    for row in _list(value, path, 32):
        _object(row, ("title", "url", "meta"), ("title", "url"), path)
        item = {
            "title": _text(row["title"], path + ".title", 300),
            "url": public_url(row["url"], path + ".url"),
        }
        if "meta" in row:
            item["meta"] = _text(row["meta"], path + ".meta", 300, empty=True)
        result.append(item)
    return result


def _public_credits(value, path, maximum=32):
    """Validate bounded public display credits without implying identity."""
    credits = [_text(item, path, 80) for item in _list(value, path, maximum)]
    folded = [item.casefold() for item in credits]
    if len(folded) != len(set(folded)):
        raise LearnValidationError(f"{path}: duplicate display names")
    return credits


#: What is known about who wrote a text, and the most characters of each fact.
PROVENANCE = {
    "authorship": 40,
    "model": 200,
    "workflow_id": 120,
    "agent": 120,
    "skill": 120,
    "request_id": 200,
}


def checked_provenance(value, where):
    """
    Return who wrote a text, as far as it is known.

    Parameters
    ----------
    value : dict
        Some of the facts of :data:`PROVENANCE`.
    where : str
        Its place, for a message.

    Returns
    -------
    dict
        The same facts, checked.

    Raises
    ------
    LearnValidationError
        For another fact, or one that is no text or is too long.
    """
    if not isinstance(value, dict):
        raise LearnValidationError(f"{where}: expected object")
    if set(value) - set(PROVENANCE):
        raise LearnValidationError(f"{where}: unexpected fields")
    return {
        key: _text(value[key], f"{where}.{key}", limit, empty=True)
        for key, limit in PROVENANCE.items()
        if key in value
    }


#: The lists of choices that a studio offers for a text (ai-lens-profile.html and the
#: advanced settings of a new record). `_recipe.recipe_of` takes no other, because a page
#: shows them as facts. A record that is already published may hold one that is gone.
RECIPE_CHOICES = {
    "audiences": (
        "general",
        "young-learner",
        "beginner",
        "student",
        "practitioner",
        "decision-maker",
        "educator",
        "researcher",
        "expert",
    ),
    "purposes": ("understand", "apply", "teach", "compare", "research"),
    "skills": (
        "explain",
        "evidence-audit",
        "compare",
        "applications",
        "gaps",
        "structure",
    ),
    "roles": (
        "explainer",
        "analyst",
        "skeptic",
        "practitioner",
        "educator",
        "research-scout",
    ),
    "drafting": (
        "structured",
        "exploratory",
        "critical",
        "evidence-gaps",
        "review-questions",
    ),
}
RECIPE_DEPTHS = ("concise", "balanced", "deep")
_MAX_CHOICES = 12
MAX_RECIPE_RECORDS = 64


def checked_recipe(value, where):
    """
    Return how a text was made, as far as it is known.

    Parameters
    ----------
    value : dict
        ``from`` (the records that the model was given: ``id``, and what tells that one
        has changed since, the ``digest`` of a record or the ``generation`` of the text
        that was read), the lists of :data:`RECIPE_CHOICES`, ``depth``, ``notes`` (true
        when its author gave the model words of their own, which are not published),
        ``instruction`` and ``instruction_edited`` (true when its author changed it after
        the text was made). Each may be missing.
    where : str
        Its place, for a message.

    Returns
    -------
    dict
        The same facts, checked. A record that it names may be gone.

    Raises
    ------
    LearnValidationError
        For another field, or a value that no studio writes.
    """
    _object(
        value,
        (
            "from",
            *RECIPE_CHOICES,
            "depth",
            "notes",
            "instruction",
            "instruction_edited",
        ),
        (),
        where,
    )
    result = {}
    if "from" in value:
        rows = _list(value["from"], where + ".from", MAX_RECIPE_RECORDS)
        for index, row in enumerate(rows):
            place = f"{where}.from[{index}]"
            _object(row, ("id", "digest", "generation"), ("id",), place)
            if "digest" in row and not (
                isinstance(row["digest"], str)
                and re.fullmatch(r"[0-9a-f]{16}", row["digest"])
            ):
                raise LearnValidationError(f"{place}.digest: expected 16 hex digits")
            if "generation" in row:
                _id(row["generation"], place + ".generation")
        _ids([row["id"] for row in rows], where + ".from", MAX_RECIPE_RECORDS)
        result["from"] = [dict(row) for row in rows]
    for key in RECIPE_CHOICES:
        if key in value:
            result[key] = _ids(value[key], f"{where}.{key}", _MAX_CHOICES)
    if "depth" in value:
        result["depth"] = _id(value["depth"], where + ".depth")
    for key in ("notes", "instruction_edited"):
        if key in value:
            if value[key] is not True:
                raise LearnValidationError(f"{where}.{key}: expected true")
            result[key] = True
    if "instruction" in value:
        result["instruction"] = _text(
            value["instruction"], where + ".instruction", 6000, multiline=True
        )
    return result


def _section_generations(value, path):
    """
    Validate immutable accepted section generations.

    Their number has no limit: a text can be made again as often as somebody wants. What
    they need together is limited by the size of their file (``MAX_JSON_BYTES``).
    """
    if not isinstance(value, list):
        raise LearnValidationError(f"{path}: invalid list")
    generations = []
    seen = set()
    for index, raw in enumerate(value):
        where = f"{path}[{index}]"
        _object(
            raw,
            (
                "id",
                "created_at",
                "body",
                "citations",
                "links",
                "contributors",
                "review",
                "provenance",
                "recipe",
            ),
            ("id", "created_at", "body", "contributors"),
            where,
        )
        generation_id = _id(raw["id"], where + ".id")
        if generation_id in seen:
            raise LearnValidationError(f"{path}: duplicate generation identifier")
        seen.add(generation_id)
        item = {
            "id": generation_id,
            "created_at": timestamp(raw["created_at"], where + ".created_at"),
            "body": _text(
                raw["body"], where + ".body", 50000, empty=True, multiline=True
            ),
            "citations": _citations(raw.get("citations", []), where + ".citations"),
            "links": _links(raw.get("links", []), where + ".links"),
            "contributors": _public_credits(
                raw.get("contributors", []), where + ".contributors", 32
            ),
        }
        if not item["contributors"]:
            raise LearnValidationError(
                f"{where}.contributors: expected at least one public credit"
            )
        if "review" in raw:
            review = raw["review"]
            _object(
                review,
                ("at", "by", "revision"),
                ("at", "by", "revision"),
                where + ".review",
            )
            if not item["citations"]:
                raise LearnValidationError(
                    f"{where}.review: evidence citations required"
                )
            item["review"] = {
                "at": timestamp(review["at"], where + ".review.at"),
                "by": _text(review["by"], where + ".review.by", 200),
                "revision": _text(review["revision"], where + ".review.revision", 128),
            }
        if "provenance" in raw:
            clean = checked_provenance(raw["provenance"], where + ".provenance")
            if clean:
                item["provenance"] = clean
        if "recipe" in raw:
            item["recipe"] = checked_recipe(raw["recipe"], where + ".recipe")
        generations.append(item)
    if not generations:
        raise LearnValidationError(f"{path}: expected at least one generation")
    return generations


def _metrics(value, path="subject.metrics"):
    allowed = ("citations", "youtube", "github", "reddit", "hackernews", "x")
    _object(value, allowed, (), path)
    result = {}
    for key, raw in value.items():
        if (
            not isinstance(raw, int)
            or isinstance(raw, bool)
            or raw < 0
            or raw > 2_000_000_000  # ruff: ignore[magic-value-comparison]
        ):
            raise LearnValidationError(f"{path}.{key}: expected non-negative integer")
        result[key] = raw
    return result


def _file(value, kind, own, path):
    """
    Validate where one file is: in the site itself, or in a store.

    Parameters
    ----------
    value : dict
        Holds either *own* or ``path`` and ``bytes``.
    kind : str
        A key of :data:`_stores.KINDS`.
    own : str
        The field for a file of the site, below ``/_static/``.
    path : str
        Where *value* stands, for the message.
    """
    if (own in value) == ("path" in value) or (own in value and "bytes" in value):
        raise LearnValidationError(
            f"{path}: name one file, either {own} for a file of this site or path "
            "and bytes for a file in a store"
        )
    if own in value:
        name, endings = (
            _text(value[own], f"{path}.{own}", 500),
            tuple(KINDS_OF_FILES[kind]),
        )
        if (
            not re.fullmatch(rf"/_static/[a-zA-Z0-9_./-]+\.({'|'.join(endings)})", name)
            or ".." in PurePosixPath(name).parts
        ):
            raise LearnValidationError(
                f"{path}.{own}: expected a file of this site, such as "
                f"/_static/name.{endings[0]}; its ending is one of {', '.join(endings)}"
            )
        return {own: name}
    try:
        found = split_path(value["path"])[0]
    except StoreError as exc:
        raise LearnValidationError(f"{path}.path: {exc}") from exc
    if found != kind:
        raise LearnValidationError(f"{path}.path: expected {kind}/…, not {found}/…")
    size = value.get("bytes")
    if (
        not isinstance(size, int)
        or isinstance(size, bool)
        or not 0 < size <= MAX_FILE_BYTES
    ):
        raise LearnValidationError(f"{path}.bytes: expected the size of the file")
    return {"path": value["path"], "bytes": size}


def _picture(value, path):
    """Validate one picture of a whiteboard with its description."""
    _object(value, ("image", "path", "bytes", "alt", "caption"), ("alt",), path)
    result = _file(value, "image", "image", path)
    result["alt"] = _text(value["alt"], path + ".alt", 1000)
    if "caption" in value:
        result["caption"] = _text(value["caption"], path + ".caption", 1000, empty=True)
    return result


def _pictures(value, path):
    """Validate the pictures of a whiteboard: one, and more in ``images``."""
    first = {key: item for key, item in value.items() if key != "images"}
    result = _picture(first, path) if first else {}
    rows = [
        _picture(row, f"{path}.images[{index}]")
        for index, row in enumerate(
            _list(value.get("images", []), path + ".images", MAX_WHITEBOARD_IMAGES)
        )
    ]
    names = [
        row.get("image") or row["path"] for row in ([result] if result else []) + rows
    ]
    if len(names) > MAX_WHITEBOARD_IMAGES:
        raise LearnValidationError(f"{path}.images: too many pictures")
    if len(names) != len(set(names)):
        raise LearnValidationError(f"{path}.images: the same picture twice")
    if "images" in value:
        result["images"] = rows
    return result


#: What the ``media`` of a record may hold. A type is not among it: the ending says it.
#: ``made_with`` names the AI model that made it; without it nothing is said.
_MEDIA_FIELDS = {
    "audio": ("src", "path", "bytes", "duration_seconds", "made_with"),
    "document": ("src", "path", "bytes", "made_with"),
    "video": ("youtube_id", "src", "path", "bytes", "duration_seconds", "made_with"),
    "whiteboard": ("image", "path", "bytes", "alt", "caption", "images", "made_with"),
}


def _media(value, kind):
    """Validate the file of a recording, a film or a document, or some pictures."""
    path = "subject.media"
    if kind not in _MEDIA_FIELDS:
        raise LearnValidationError(f"{path}: a {kind} has no file")
    _object(value, _MEDIA_FIELDS[kind], (), path)
    result = {}
    if "made_with" in value:
        result["made_with"] = _text(value["made_with"], path + ".made_with", 200)
    if kind == "whiteboard":
        shown = {key: item for key, item in value.items() if key != "made_with"}
        return {**result, **_pictures(shown, path)}
    if "youtube_id" in value:
        if not isinstance(value["youtube_id"], str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{11}", value["youtube_id"]
        ):
            raise LearnValidationError(f"{path}.youtube_id: expected 11 characters")
        result["youtube_id"] = value["youtube_id"]
    if kind != "video" or {"src", "path", "bytes"} & set(value):
        result.update(_file(value, kind, "src", path))
    if "duration_seconds" in value:
        length = value["duration_seconds"]
        if (
            not isinstance(length, (int, float))
            or isinstance(length, bool)
            or not 0 < length <= 86_400  # ruff: ignore[magic-value-comparison]
        ):
            raise LearnValidationError(f"{path}.duration_seconds: expected a length")
        result["duration_seconds"] = float(length)
    return result


def timestamp(value, path="created_at"):
    """Require a real UTC second, suitable for a stable document filename."""
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value
    ):
        raise LearnValidationError(f"{path}: expected UTC timestamp")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise LearnValidationError(f"{path}: invalid UTC timestamp") from exc
    return value


def interactions(value):
    """Local provenance claims, not verification or a full conversation log."""
    result = []
    for event in _list(value, "interactions", 32):
        _object(
            event,
            ("id", "at", "action", "section_id", "request_id", "workflow_id"),
            ("id", "at", "action", "section_id", "request_id", "workflow_id"),
            "interaction",
        )
        if event["action"] not in ("prompt-copied", "ai-result-selected"):
            raise LearnValidationError("interaction.action: unsupported action")
        if event["workflow_id"] != "learn.explanation.v1":
            raise LearnValidationError("interaction.workflow_id: unsupported workflow")
        result.append(
            {
                "id": _id(event["id"], "interaction.id"),
                "at": timestamp(event["at"], "interaction.at"),
                "action": event["action"],
                "section_id": _id(event["section_id"], "interaction.section_id"),
                "request_id": _id(event["request_id"], "interaction.request_id"),
                "workflow_id": event["workflow_id"],
            }
        )
    if len({event["id"] for event in result}) != len(result):
        raise LearnValidationError("interactions: duplicate identifier")
    return result


def validate_subject(  # ruff: ignore[too-many-branches]
    value,
):  # noqa: PLR0912 -- explicit bounded field validation
    """Return a fresh normalized subject with stable identifiers."""
    _object(
        value,
        (
            "id",
            "kind",
            "title",
            "lead",
            "summary",
            "domains",
            "related",
            "sections",
            "url",
            "created_at",
            "format",
            "publisher",
            "status",
            "media",
            "authors",
            "metrics",
            "provenance",
            "recipe",
        ),
        ("id", "kind", "title"),
        "subject",
    )
    if value["kind"] not in KINDS:
        raise LearnValidationError("subject.kind: unknown kind")
    result = {
        "id": _id(value["id"], "subject.id"),
        "kind": value["kind"],
        "title": _text(value["title"], "subject.title", 200),
        "summary": _text(
            value.get("summary", ""),
            "subject.summary",
            2000,
            empty=True,
            multiline=True,
        ),
        "domains": _ids(value.get("domains", []), "subject.domains", 20),
        "related": _ids(value.get("related", []), "subject.related", 100),
        "sections": [],
    }
    if "lead" in value:
        # The line below the title of the page. Empty, which is the default, means none.
        result["lead"] = _text(
            value["lead"], "subject.lead", MAX_LEAD_CHARS, empty=True
        )
    if "authors" in value:
        result["authors"] = _public_credits(value["authors"], "subject.authors", 32)
    if "metrics" in value:
        result["metrics"] = _metrics(value["metrics"])
    if "provenance" in value:
        result["provenance"] = checked_provenance(
            value["provenance"], "subject.provenance"
        )
    if "recipe" in value:
        result["recipe"] = checked_recipe(value["recipe"], "subject.recipe")
    seen = set()
    for section in _list(
        value.get("sections", []),
        "subject.sections",
        MAX_SUBJECT_SECTIONS,
    ):
        _object(
            section,
            (
                "id",
                "title",
                "body",
                "citations",
                "links",
                "instructions",
                "review",
                "contributors",
                "active_generation_id",
                "generations",
            ),
            ("id", "title", "body"),
            "section",
        )
        section_id = _id(section["id"], "section.id")
        if section_id in seen:
            raise LearnValidationError("section.id: duplicate identifier")
        seen.add(section_id)
        result["sections"].append(
            {
                "id": section_id,
                "title": _text(section["title"], "section.title", 200),
                "body": _text(
                    section["body"], "section.body", 50000, empty=True, multiline=True
                ),
                "citations": _citations(
                    section.get("citations", []), "section.citations"
                ),
                "links": _links(section.get("links", []), "section.links"),
            }
        )
        normalized = result["sections"][-1]
        if "instructions" in section:
            normalized["instructions"] = _text(
                section["instructions"],
                "section.instructions",
                2000,
                empty=True,
                multiline=True,
            )
        if "contributors" in section:
            normalized["contributors"] = _public_credits(
                section["contributors"], "section.contributors", 32
            )
        if "review" in section:
            review = section["review"]
            _object(
                review,
                ("at", "by", "revision"),
                ("at", "by", "revision"),
                "section.review",
            )
            if not normalized["citations"]:
                raise LearnValidationError(
                    "section.review: evidence citations required"
                )
            normalized["review"] = {
                "at": timestamp(review["at"]),
                "by": _text(review["by"], "review.by", 200),
                "revision": _text(review["revision"], "review.revision", 128),
            }
        if "generations" in section or "active_generation_id" in section:
            if not {"generations", "active_generation_id"}.issubset(section):
                raise LearnValidationError(
                    "section.generations: active_generation_id and generations are required together"
                )
            generations = _section_generations(
                section["generations"], "section.generations"
            )
            active_generation_id = _id(
                section["active_generation_id"], "section.active_generation_id"
            )
            active = next(
                (row for row in generations if row["id"] == active_generation_id),
                None,
            )
            if active is None:
                raise LearnValidationError(
                    "section.active_generation_id: unknown generation"
                )
            # The flattened fields remain the compatibility projection consumed by
            # existing directives/templates. They must be byte-semantically equal
            # to the explicitly active accepted generation so there is one source
            # of truth rather than two independently editable copies.
            for key in ("body", "citations", "links", "contributors"):
                if normalized.get(key, [] if key != "body" else "") != active.get(
                    key, [] if key != "body" else ""
                ):
                    raise LearnValidationError(
                        f"section.{key}: must match active generation"
                    )
            if normalized.get("review") != active.get("review"):
                raise LearnValidationError(
                    "section.review: must match active generation"
                )
            normalized["active_generation_id"] = active_generation_id
            normalized["generations"] = generations
    for field in ("format", "publisher"):
        if field in value:
            result[field] = _text(value[field], "subject." + field, 200)
    if "status" in value:
        if value["status"] not in (
            "unverified",
            "open",
            "partial",
            "resolved",
            "disputed",
            "stale",
        ):
            raise LearnValidationError("subject.status: unknown status")
        result["status"] = value["status"]
    if "media" in value:
        result["media"] = _media(value["media"], value["kind"])
    elif value["kind"] in ("audio", "document"):
        raise LearnValidationError(f"subject.media: a {value['kind']} needs a file")
    if "created_at" in value:
        result["created_at"] = timestamp(value["created_at"])
    # A film or a drawing without a file is only a link to a page elsewhere.
    links = value["kind"] in ("source", "whiteboard", "video")
    if links and (
        "url" in value or value["kind"] == "source" or not result.get("media")
    ):
        result["url"] = public_url(value.get("url"))
    elif "url" in value:
        raise LearnValidationError(
            "subject.url: only source, whiteboard, and video records have a resource URL"
        )
    return result


def published_only(subject):
    """
    Return a record with the published text of each part, without its other versions.

    Parameters
    ----------
    subject : dict
        A checked record.

    Returns
    -------
    dict
        The same record. A part whose text has versions says itself how the published one
        was made (``created_at``, ``provenance``, ``recipe``).

    Notes
    -----
    **Developer note** -- The pages, the lists and the search get this. With all versions
    in it, every page of a record grew with every version of every text of that record.
    """
    parts = []
    for section in subject["sections"]:
        part = {key: value for key, value in section.items() if key != "generations"}
        for row in section.get("generations", ()):
            if row["id"] == section["active_generation_id"]:
                made = ("created_at", "provenance", "recipe")
                part.update({key: row[key] for key in made if key in row})
        parts.append(part)
    return {**subject, "sections": parts}


def validate_catalog(value):
    """Validate the entire graph, including citation targets and duplicates."""
    _object(
        value,
        ("contract", "revision", "subjects"),
        ("contract", "revision", "subjects"),
        "catalog",
    )
    if value["contract"] != CATALOG_CONTRACT:
        raise LearnValidationError("catalog.contract: unsupported version")
    subjects = [
        validate_subject(x)
        for x in _list(value["subjects"], "catalog.subjects", MAX_SUBJECTS)
    ]
    by_id = {s["id"]: s for s in subjects}
    if len(by_id) != len(subjects):
        raise LearnValidationError("catalog.subjects: duplicate subject identifier")
    graph_errors = []
    for subject in subjects:
        graph_errors.extend(
            f"subject.related: {subject['id']} -> unknown target {target_id}"
            for target_id in subject["related"]
            if target_id not in by_id
        )
        for section in subject["sections"]:
            for citation in section["citations"]:
                target = by_id.get(citation["source_id"])
                if target is None:
                    graph_errors.append(
                        "section.citations: "
                        f"{subject['id']}#{section['id']} -> unknown source "
                        f"{citation['source_id']}"
                    )
                elif target["kind"] != "source":
                    graph_errors.append(
                        "section.citations: "
                        f"{subject['id']}#{section['id']} -> target "
                        f"{citation['source_id']} has kind {target['kind']}, expected source"
                    )
    if graph_errors:
        raise LearnValidationError(
            "catalog: invalid graph references:\n"
            + "\n".join(f"  - {message}" for message in graph_errors)
        )
    result = {
        "contract": CATALOG_CONTRACT,
        "revision": _text(value["revision"], "catalog.revision", 128),
        "subjects": subjects,
    }
    size = len(canonical_bytes([published_only(subject) for subject in subjects]))
    if size > MAX_BYTES:
        raise LearnValidationError(
            f"catalog: all records with their published texts have {size:,} bytes, and "
            f"{MAX_BYTES:,} are possible"
        )
    return result


def canonical_bytes(value):
    """Encode deterministic UTF-8 JSON for fingerprints and exports."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def validate_contribution(value):
    """Validate a local draft export; never grant publication or training rights."""
    _object(
        value,
        (
            "contract",
            "draft_id",
            "base_revision",
            "subject",
            "section",
            "authorship",
            "interactions",
        ),
        ("contract", "draft_id", "base_revision", "subject", "section", "authorship"),
        "contribution",
    )
    if value["contract"] != CONTRIBUTION_CONTRACT:
        raise LearnValidationError("contribution.contract: unsupported version")
    subject = validate_subject(value["subject"])
    if subject["sections"]:
        raise LearnValidationError(
            "contribution.subject: section revisions belong in section"
        )
    section = value["section"]
    probe = dict(subject, sections=[section])
    normalized = validate_subject(probe)["sections"][0]
    if value["authorship"] not in ("human", "ai-assisted"):
        raise LearnValidationError("contribution.authorship: unsupported value")
    result = {
        "contract": CONTRIBUTION_CONTRACT,
        "draft_id": _id(value["draft_id"], "contribution.draft_id"),
        "base_revision": _text(
            value["base_revision"], "contribution.base_revision", 128
        ),
        "subject": subject,
        "section": normalized,
        "authorship": value["authorship"],
    }
    if "interactions" in value:
        result["interactions"] = interactions(value["interactions"])
        if any(
            event["section_id"] != normalized["id"] for event in result["interactions"]
        ):
            raise LearnValidationError("interactions: section mismatch")
    return result
