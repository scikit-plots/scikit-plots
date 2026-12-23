"""Strict, privacy-minimal contracts for generic page feedback."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

REQUEST_CONTRACT = "page.feedback-request.v2"
EVENT_CONTRACT = "page.feedback-event.v2"
RECEIPT_CONTRACT = "page.feedback-receipt.v1"

# A 2,000-code-point Unicode comment can exceed 8 KiB once encoded. Keep the
# canonical envelope and transport limits aligned so the documented comment
# limit remains usable for non-ASCII text as well as ASCII prose.
MAX_REQUEST_BYTES = 16 * 1024
MAX_SITE_ID = 96
MAX_CHANNEL = 64
MAX_PAGE_ID = 512
MAX_PAGE_REVISION = 128
MAX_COMMENT = 2000
MAX_CONTRIBUTOR = 80

_SITE_ID_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?\Z")
#: Lower case only: a channel names a folder or a branch, and two spellings
#: of one channel must never become two folders on a case-insensitive disk.
_CHANNEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9._-]{0,62}[a-z0-9])?\Z")
_FEEDBACK_ID_RE = re.compile(r"feedback-[0-9a-f]{48}\Z")
_REQUEST_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_ALLOWED_TOP = frozenset(
    {
        "contract",
        "action",
        "site_id",
        "channel",
        "page_id",
        "page_revision",
        "feedback_id",
        "rating",
        "mode",
        "about",
        "comment",
        "contributor",
    }
)
_ALLOWED_CONTRIBUTOR = frozenset({"display_name"})
_ALLOWED_EVENT_TOP = frozenset(
    {
        "contract",
        "site_id",
        "channel",
        "page_id",
        "page_revision",
        "feedback",
    },
)
_ALLOWED_EVENT_FEEDBACK = frozenset(
    {
        "id",
        "rating",
        "mode",
        "about",
        "comment",
        "contributor",
    },
)


class FeedbackValidationError(ValueError):
    """Raised when a public feedback envelope violates the contract."""

    def __init__(self, message: str, *, code: str = "invalid_feedback") -> None:
        super().__init__(message)
        self.code = code


class FeedbackConflictError(RuntimeError):
    """Raised when an idempotency key is replayed with different content."""


def _reject_unknown_keys(
    value: dict[str, Any],
    allowed: frozenset[str],
    path: str,
) -> None:
    extras = sorted(str(key) for key in value if key not in allowed)
    if extras:
        raise FeedbackValidationError(
            f"{path}: unsupported field(s): {', '.join(extras)}",
            code="unexpected_field",
        )


def _nfc_text(value: Any, *, path: str, limit: int, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise FeedbackValidationError(f"{path}: must be a string")
    try:
        text = unicodedata.normalize("NFC", value)
        text.encode("utf-8", "strict")
    except (UnicodeError, ValueError) as exc:
        raise FeedbackValidationError(f"{path}: invalid Unicode text") from exc
    if len(text) > limit:
        raise FeedbackValidationError(f"{path}: exceeds {limit} characters")
    if not allow_empty and not text:
        raise FeedbackValidationError(f"{path}: must not be empty")
    return text


def _public_credit(value: Any) -> str:
    text = _nfc_text(
        value,
        path="contributor.display_name",
        limit=MAX_CONTRIBUTOR,
        allow_empty=True,
    )
    if any(
        ord(ch) < 32 or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
        for ch in text
    ):
        raise FeedbackValidationError(
            "contributor.display_name: control characters are not allowed"
        )
    text = re.sub(r" +", " ", text.strip(" "))
    if len(text) > MAX_CONTRIBUTOR:
        raise FeedbackValidationError(
            f"contributor.display_name: exceeds {MAX_CONTRIBUTOR} characters"
        )
    return text


def _comment(value: Any) -> str:
    text = _nfc_text(
        value,
        path="comment",
        limit=MAX_COMMENT,
        allow_empty=True,
    ).strip(" \t\n\r")
    # Preserve line breaks and tabs in deliberate prose, but reject the rest of
    # C0/DEL. This mirrors the AI Learn reviewed-comment boundary.
    for ch in text:
        code = ord(ch)
        if code == 127 or (  # ruff: ignore[magic-value-comparison]
            code < 32 and ch not in "\t\n\r"  # ruff: ignore[magic-value-comparison]
        ):
            raise FeedbackValidationError("comment: unsupported control characters")
    return text


def normalize_page_id(value: Any) -> str:
    """Validate a canonical page identity without interpreting it as a URL/path."""
    text = _nfc_text(
        value, path="page_id", limit=MAX_PAGE_ID, allow_empty=False
    ).strip()
    if (
        text.startswith("/")
        or text.endswith("/")
        or "\\" in text
        or "?" in text
        or "#" in text
        or any(
            ord(ch) < 32 or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
            for ch in text
        )
    ):
        raise FeedbackValidationError("page_id: invalid canonical page name")
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise FeedbackValidationError("page_id: invalid path segment")
    return text


def normalize_page_revision(value: Any) -> str:
    if value is None or value == "":
        return ""
    text = _nfc_text(
        value,
        path="page_revision",
        limit=MAX_PAGE_REVISION,
        allow_empty=True,
    ).strip()
    if any(
        ord(ch) < 32 or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
        for ch in text
    ):
        raise FeedbackValidationError(
            "page_revision: control characters are not allowed",
        )
    return text


def _site_id(value: Any) -> str:
    site_id = _nfc_text(
        value, path="site_id", limit=MAX_SITE_ID, allow_empty=False
    ).strip()
    if not _SITE_ID_RE.fullmatch(site_id):
        raise FeedbackValidationError("site_id: use a stable ASCII identifier")
    return site_id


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


def normalize_site_id(value: Any) -> str:
    """Validate and canonicalize a stable public site identifier."""
    return _site_id(value)


def normalize_channel(value: Any) -> str:
    """
    Validate one documentation channel: the line of docs a page belongs to.

    Parameters
    ----------
    value : str
        For example ``"dev"`` for the development docs or ``"0.5"`` for the
        0.5 release series. Lower-case ASCII letters, digits, ``.``, ``_``
        and ``-``; first and last character a letter or digit; at most
        :data:`MAX_CHANNEL` characters.

    Returns
    -------
    str
        The channel, unchanged.

    Raises
    ------
    FeedbackValidationError
        If *value* is not a string or breaks the rule above. Nothing is
        trimmed or lower-cased: the build and the service must agree on one
        exact spelling, so a different spelling is an error, not a variant.

    Notes
    -----
    **User notes.** Name a channel after a docs line that never changes its
    meaning (``"0.5"``), not after an alias that moves (``"stable"``), so
    feedback given on 0.5 stays with 0.5 after 0.6 becomes stable.

    **Developer notes.** The rule makes every channel a safe single path
    segment and a safe branch-name fragment: it cannot be ``.`` or ``..``,
    holds no ``/``, and has one spelling on case-insensitive file systems.

    Examples
    --------
    >>> normalize_channel("0.5")
    '0.5'
    >>> try:
    ...     normalize_channel("Dev")
    ... except FeedbackValidationError as exc:
    ...     exc.code
    'invalid_channel'
    """
    if not isinstance(value, str) or not _CHANNEL_RE.fullmatch(value):
        raise FeedbackValidationError(
            "channel: use 1-64 lower-case ASCII letters, digits, '.', '_' or '-', "
            "starting and ending with a letter or digit",
            code="invalid_channel",
        )
    return value


def _feedback_id(value: Any) -> str:
    if not isinstance(value, str) or not _FEEDBACK_ID_RE.fullmatch(value):
        raise FeedbackValidationError(
            "feedback_id: expected feedback- followed by 48 lowercase hexadecimal characters"
        )
    return value


def _rating(value: Any) -> int:
    _value = -5 <= value <= 5  # ruff: ignore[magic-value-comparison]
    if isinstance(value, bool) or not isinstance(value, int) or not _value:
        raise FeedbackValidationError("rating: expected an integer from -5 through +5")
    return value


def _mode(value: Any) -> str:
    if value not in {"quick", "detailed", "reason"}:
        raise FeedbackValidationError(
            "mode: expected 'quick', 'detailed' or 'reason'",
        )
    return value


def _about(value: Any, *, mode: str, feedback_id: str) -> str:
    """Return the rating a reason belongs to; only a reason names one."""
    if mode != "reason":
        if value is not None:
            raise FeedbackValidationError("about: only a reason belongs to a rating")
        return ""
    if not isinstance(value, str) or not _FEEDBACK_ID_RE.fullmatch(value):
        raise FeedbackValidationError("about: expected the feedback_id of the rating")
    if value == feedback_id:
        raise FeedbackValidationError("about: a reason needs an id of its own")
    return value


def _check_mode_content(mode: str, rating: int, comment: str, credit: str) -> None:
    """One press is a bare rating; a reason is the text that follows one."""
    if mode == "detailed":
        return
    if rating not in {-1, 1}:
        raise FeedbackValidationError(f"{mode} feedback rating must be -1 or +1")
    if mode == "quick" and (comment or credit):
        raise FeedbackValidationError(
            "quick feedback must not include comment or contributor content"
        )
    if mode == "reason" and not comment:
        raise FeedbackValidationError("comment: a reason must not be empty")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FeedbackValidationError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise FeedbackValidationError(f"non-finite JSON number is not allowed: {value}")


def decode_feedback_request(raw: bytes | str) -> dict[str, Any]:
    """
    Decode one wire request with strict JSON semantics, then validate it.

    Duplicate object keys and non-finite numeric spellings are rejected before
    contract normalization so different JSON parsers cannot disagree about the
    event that an idempotency key represents.
    """
    if not isinstance(raw, (bytes, str)):
        raise FeedbackValidationError("Feedback body must be JSON text")
    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except FeedbackValidationError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise FeedbackValidationError(
            "Invalid JSON",
            code="invalid_json",
        ) from exc
    return parse_feedback_request(payload)


def decode_feedback_event(raw: bytes | str) -> dict[str, Any]:
    """Decode one durable event with the same strict JSON semantics as requests."""
    if not isinstance(raw, (bytes, str)):
        raise FeedbackValidationError("Feedback event must be JSON text")
    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except FeedbackValidationError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise FeedbackValidationError(
            "Invalid feedback event JSON",
            code="invalid_event_json",
        ) from exc
    return parse_feedback_event(payload)


def parse_feedback_request(payload: Any) -> dict[str, Any]:
    """
    Validate and normalize one browser feedback request.

    Unknown fields are rejected deliberately. This prevents future browser,
    device, account, referrer, IP, or analytics fields from silently becoming
    durable feedback data.
    """
    if not isinstance(payload, dict):
        raise FeedbackValidationError("Feedback body must be a JSON object")
    _reject_unknown_keys(payload, _ALLOWED_TOP, "feedback")

    if payload.get("contract") != REQUEST_CONTRACT:
        raise FeedbackValidationError(
            "Unsupported feedback contract", code="unsupported_contract"
        )
    if payload.get("action") != "submit":
        raise FeedbackValidationError("Unsupported feedback action")

    site_id = normalize_site_id(payload.get("site_id"))
    channel = normalize_channel(payload.get("channel"))
    page_id = normalize_page_id(payload.get("page_id"))
    page_revision = normalize_page_revision(payload.get("page_revision", ""))
    feedback_id = _feedback_id(payload.get("feedback_id"))
    rating = _rating(payload.get("rating"))
    mode = _mode(payload.get("mode"))

    raw_contributor = payload.get("contributor", {})
    if raw_contributor is None:
        raw_contributor = {}
    if not isinstance(raw_contributor, dict):
        raise FeedbackValidationError("contributor: must be an object")
    _reject_unknown_keys(raw_contributor, _ALLOWED_CONTRIBUTOR, "contributor")
    contributor = _public_credit(raw_contributor.get("display_name", ""))
    if contributor.lower() == "anonymous":
        raise FeedbackValidationError(
            "contributor.display_name: 'Anonymous' is reserved; leave public credit blank instead"
        )
    comment = _comment(payload.get("comment", ""))

    about = _about(payload.get("about"), mode=mode, feedback_id=feedback_id)
    _check_mode_content(mode, rating, comment, contributor)

    normalized: dict[str, Any] = {
        "contract": REQUEST_CONTRACT,
        "action": "submit",
        "site_id": site_id,
        "channel": channel,
        "page_id": page_id,
        "feedback_id": feedback_id,
        "rating": rating,
        "mode": mode,
        "contributor": {"display_name": contributor},
    }
    if page_revision:
        normalized["page_revision"] = page_revision
    if about:
        normalized["about"] = about
    if comment:
        normalized["comment"] = comment
    return normalized


def canonical_feedback_bytes(request: dict[str, Any]) -> bytes:
    """Return canonical UTF-8 JSON used for request commitments/idempotency."""
    normalized = parse_feedback_request(request)
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > MAX_REQUEST_BYTES:
        raise FeedbackValidationError(
            f"feedback request exceeds {MAX_REQUEST_BYTES} canonical bytes"
        )
    return encoded


def feedback_request_hash(request: dict[str, Any]) -> str:
    """Return a deterministic commitment to the normalized feedback request."""
    return hashlib.sha256(canonical_feedback_bytes(request)).hexdigest()


def build_feedback_event(request: dict[str, Any]) -> dict[str, Any]:
    """Project a request into the minimal durable feedback event."""
    normalized = parse_feedback_request(request)
    feedback: dict[str, Any] = {
        "id": normalized["feedback_id"],
        "rating": normalized["rating"],
        "mode": normalized["mode"],
        "contributor": normalized["contributor"]["display_name"] or "Anonymous",
    }
    if normalized.get("about"):
        feedback["about"] = normalized["about"]
    if normalized.get("comment"):
        feedback["comment"] = normalized["comment"]
    event: dict[str, Any] = {
        "contract": EVENT_CONTRACT,
        "site_id": normalized["site_id"],
        "channel": normalized["channel"],
        "page_id": normalized["page_id"],
        "feedback": feedback,
    }
    if normalized.get("page_revision"):
        event["page_revision"] = normalized["page_revision"]
    return event


def feedback_request_from_event(event: dict[str, Any]) -> dict[str, Any]:
    """
    Reconstruct the unique normalized request represented by a durable event.

    This inverse projection is intentionally strict. It gives storage/provider
    adapters an independent way to verify that a supplied request commitment
    actually commits to the exact durable event they are about to accept.
    """
    normalized = parse_feedback_event(event)
    feedback = normalized["feedback"]
    contributor = feedback["contributor"]
    request: dict[str, Any] = {
        "contract": REQUEST_CONTRACT,
        "action": "submit",
        "site_id": normalized["site_id"],
        "channel": normalized["channel"],
        "page_id": normalized["page_id"],
        "feedback_id": feedback["id"],
        "rating": feedback["rating"],
        "mode": feedback["mode"],
        "contributor": {
            "display_name": "" if contributor == "Anonymous" else contributor
        },
    }
    if normalized.get("page_revision"):
        request["page_revision"] = normalized["page_revision"]
    if feedback.get("about"):
        request["about"] = feedback["about"]
    if feedback.get("comment"):
        request["comment"] = feedback["comment"]
    return parse_feedback_request(request)


def feedback_event_request_hash(event: dict[str, Any]) -> str:
    """Return the request commitment implied by one canonical durable event."""
    return feedback_request_hash(feedback_request_from_event(event))


def parse_feedback_event(  # ruff: ignore[too-many-branches]
    payload: Any,
) -> dict[str, Any]:
    """Validate one durable event and require canonical public text forms."""
    if not isinstance(payload, dict):
        raise FeedbackValidationError("feedback event must be an object")
    _reject_unknown_keys(payload, _ALLOWED_EVENT_TOP, "feedback event")
    if payload.get("contract") != EVENT_CONTRACT:
        raise FeedbackValidationError("Unsupported feedback event contract")

    site_id = normalize_site_id(payload.get("site_id"))
    channel = normalize_channel(payload.get("channel"))
    page_id = normalize_page_id(payload.get("page_id"))
    page_revision = normalize_page_revision(payload.get("page_revision", ""))
    raw_feedback = payload.get("feedback")
    if not isinstance(raw_feedback, dict):
        raise FeedbackValidationError("feedback event feedback must be an object")
    _reject_unknown_keys(
        raw_feedback,
        _ALLOWED_EVENT_FEEDBACK,
        "feedback event.feedback",
    )
    feedback_id = _feedback_id(raw_feedback.get("id"))
    rating = _rating(raw_feedback.get("rating"))
    mode = _mode(raw_feedback.get("mode"))

    raw_contributor = raw_feedback.get("contributor")
    if raw_contributor == "Anonymous":
        contributor = "Anonymous"
    else:
        contributor = _public_credit(raw_contributor)
        if contributor.lower() == "anonymous":
            raise FeedbackValidationError(
                "feedback event contributor reserves 'Anonymous' for the anonymity sentinel"
            )
        if not contributor:
            raise FeedbackValidationError(
                "feedback event contributor must be 'Anonymous' or a non-empty public credit"
            )
        if contributor != raw_contributor:
            raise FeedbackValidationError(
                "feedback event contributor must already be canonicalized"
            )

    comment = _comment(raw_feedback.get("comment", ""))
    if "comment" in raw_feedback and comment != raw_feedback.get("comment"):
        raise FeedbackValidationError(
            "feedback event comment must already be canonicalized",
        )
    about = _about(raw_feedback.get("about"), mode=mode, feedback_id=feedback_id)
    _check_mode_content(
        mode, rating, comment, "" if contributor == "Anonymous" else contributor
    )

    normalized_feedback: dict[str, Any] = {
        "id": feedback_id,
        "rating": rating,
        "mode": mode,
        "contributor": contributor,
    }
    if about:
        normalized_feedback["about"] = about
    if comment:
        normalized_feedback["comment"] = comment
    normalized: dict[str, Any] = {
        "contract": EVENT_CONTRACT,
        "site_id": site_id,
        "channel": channel,
        "page_id": page_id,
        "feedback": normalized_feedback,
    }
    if page_revision:
        normalized["page_revision"] = page_revision
    return normalized


def canonical_event_bytes(event: dict[str, Any]) -> bytes:
    """Return deterministic bytes for durable event equality checks."""
    normalized = parse_feedback_event(event)
    return (
        json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def repository_event_bytes(event: dict[str, Any]) -> bytes:
    """
    Return deterministic human-readable JSON for repository event files.

    Repository presentation is intentionally separate from
    :func:`canonical_event_bytes`: whitespace must never become feedback-event
    identity or alter request/idempotency commitments.
    """
    normalized = parse_feedback_event(event)
    return (
        json.dumps(
            normalized,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def validate_request_hash(value: Any) -> str:
    """Validate a lowercase SHA-256 request commitment."""
    if not isinstance(value, str) or not _REQUEST_HASH_RE.fullmatch(value):
        raise FeedbackValidationError(
            "request_hash must be 64 lowercase hexadecimal characters",
        )
    return value


def page_digest(site_id: str, page_id: str) -> str:
    """Return a filesystem-safe opaque page bucket without hiding page_id in JSON."""
    site = normalize_site_id(site_id)
    page = normalize_page_id(page_id)
    raw = f"{site}\0{page}".encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def tally_pages(events: Iterable[dict]) -> dict[str, dict[str, int]]:
    """
    Count ratings per page: total, score and the sign distribution.

    Parameters
    ----------
    events : iterable of dict
        Parsed ``page.feedback-event.v2`` events, already filtered to one
        site, channel and (optionally) revision, with no duplicates.

    Returns
    -------
    dict of str to dict
        ``{page_id: {"count", "score", "positive_count", "negative_count",
        "neutral_count"}}``, keyed in sorted page order.

    Notes
    -----
    **Developer notes.** The one counting rule; the docs build uses it
    through :func:`_aggregate.count_event_files`. A reason (``mode`` is
    ``"reason"``) belongs to a rating that is an event of its own, so it is not
    counted: one reader who presses a thumb and then says why is one. The sign counts are stored, never derived:
    a ``-5..+5`` score and a total cannot be inverted into them.

    Examples
    --------
    >>> event = {"page_id": "index", "feedback": {"rating": -2}}
    >>> tally_pages([event])["index"]["negative_count"]
    1
    """
    pages: dict[str, dict[str, int]] = {}
    for event in events:
        if event["feedback"].get("mode") == "reason":
            continue
        rating = int(event["feedback"]["rating"])
        state = pages.setdefault(
            event["page_id"],
            {
                "count": 0,
                "score": 0,
                "positive_count": 0,
                "negative_count": 0,
                "neutral_count": 0,
            },
        )
        state["count"] += 1
        state["score"] += rating
        if rating > 0:
            state["positive_count"] += 1
        elif rating < 0:
            state["negative_count"] += 1
        else:
            state["neutral_count"] += 1
    return {key: pages[key] for key in sorted(pages)}
