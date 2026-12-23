# scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_space/_utils/_storage.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Where the proxy keeps what readers give: ratings with their answer, and conversations.

A place is a repository, on Hugging Face, GitHub, GitLab or Bitbucket. Each site has its own.
What a reader sends is proposed there as a file, and a person merges it or not.

Notes
-----
**User notes.** A place is written as one word, ``huggingface``; the name follows from the
site: ``lab/course-records``. What comes after the first word is a copy. The proxy does not
write to copies: the main repository fills them with Git, so they have everything that was
merged and lose what was taken back. The rules, the names and the job:
https://github.com/scikit-plots/scikit-plots/blob/main/maintenances/_externals/_sphinx_ext/_notes/STORAGE.md

The browser never gets a key.

**Developer notes.** :func:`read_place` turns words into a :class:`StorageTarget`,
:class:`RecordStore` writes to it, :class:`RecordStores` knows which site has which.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Iterator, Literal, NamedTuple
from urllib.parse import quote, urlencode

import httpx

from .._page_feedback._stores import PLATFORMS, SITE, Store, StoreError, stores
from ._shared_logic import _resolve_first_env_value

Provider = Literal["huggingface", "github", "gitlab", "bitbucket"]
#: What a reader can give; each has a folder of its own.
Kind = Literal["feedback", "contributions"]

#: The names of the key of each platform. The first one that has a value is used.
TOKEN_ENVS: dict[str, tuple[str, ...]] = {
    "huggingface": ("RECORD_HF_TOKEN", "AI_RECORD_STORAGE_TOKEN_HF_PRIMARY"),
    "github": ("RECORD_GITHUB_TOKEN", "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR"),
    "gitlab": ("RECORD_GITLAB_TOKEN",),
    "bitbucket": ("RECORD_BITBUCKET_TOKEN",),
}

_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_CONTROL_RESPONSE_DEFAULT = 4 * 1024 * 1024
_CONTROL_RESPONSE_HARD_MAX = 16 * 1024 * 1024
_HF_FACTORY_LOCK = threading.RLock()


class _ProviderResponseTooLarge(  # ruff: ignore[error-suffix-on-exception-name]
    RuntimeError
):
    pass


def _control_response_limit() -> int:
    raw = os.environ.get("AI_RECORD_STORAGE_CONTROL_RESPONSE_MAX_BYTES", "").strip()
    try:
        value = int(raw) if raw else _CONTROL_RESPONSE_DEFAULT
    except ValueError:
        value = _CONTROL_RESPONSE_DEFAULT
    return max(1024, min(_CONTROL_RESPONSE_HARD_MAX, value))


class _BoundedSyncStream(httpx.SyncByteStream):
    def __init__(self, stream: httpx.SyncByteStream, limit: int) -> None:
        self._stream = stream
        self._limit = limit
        self._seen = 0

    def __iter__(self):
        for chunk in self._stream:
            self._seen += len(chunk)
            if self._seen > self._limit:
                raise _ProviderResponseTooLarge(
                    "provider control response exceeds configured limit"
                )
            yield chunk

    def close(self) -> None:
        self._stream.close()


class _BoundedTransport(httpx.BaseTransport):
    def __init__(self, transport: httpx.BaseTransport, limit: int) -> None:
        self._transport = transport
        self._limit = limit

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self._transport.handle_request(request)
        length = response.headers.get("content-length")
        if length and length.isdigit() and int(length) > self._limit:
            response.close()
            raise _ProviderResponseTooLarge(
                "provider control response exceeds configured limit"
            )
        response.stream = _BoundedSyncStream(response.stream, self._limit)
        return response

    def close(self) -> None:
        self._transport.close()


def _with_bounded_hf_client(call):
    """
    Run one huggingface_hub control-plane call with bounded HTTP bodies.

    Minimal test doubles and old SDK shims may not expose the factory module;
    production is pinned to a version that does. In that compatibility-only
    case there is no underlying SDK HTTP client to wrap, so execute directly.
    """
    try:
        from huggingface_hub.utils import _http as hf_http  # noqa: PLC0415
    except (ImportError, ModuleNotFoundError):
        return call()

    with _HF_FACTORY_LOCK:
        previous = hf_http._GLOBAL_CLIENT_FACTORY

        def factory():
            client = previous()
            transport = getattr(client, "_transport", None)
            if transport is None:
                client.close()
                raise RuntimeError("HF_CLIENT_TRANSPORT")
            client._transport = _BoundedTransport(transport, _control_response_limit())
            return client

        hf_http.set_client_factory(factory)
        try:
            return call()
        finally:
            hf_http.set_client_factory(previous)


class StorageWriteError(RuntimeError):
    """Raised when a storage target cannot persist a record."""

    def __init__(self, code: str, *, transient: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.transient = transient


#: ``dataclass(slots=True)`` exists from Python 3.10 on. On 3.8 and 3.9 the
#: classes below are ordinary dataclasses: same fields and behaviour, only
#: without the memory saving, so the module stays importable there.
_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(frozen=True, **_SLOTS)
class StorageTarget:
    """
    One repository that the proxy writes to.

    Attributes
    ----------
    provider : str
        A key of :data:`TOKEN_ENVS`.
    repo, branch, folder : str
        Where in the platform. An empty folder is the top of the repository.
    server : str
        ``https://host`` of a GitLab of one's own, else empty.
    """

    provider: Provider
    repo: str
    branch: str = "main"
    folder: str = ""
    server: str = ""

    @property
    def id(self) -> str:
        """The place as a word; :func:`read_place` reads it again."""
        name = f"{self.server}/{self.repo}" if self.server else self.repo
        folder = f":{self.folder}" if self.folder else ""
        return f"{self.provider}:{name}@{self.branch}{folder}"

    @property
    def token(self) -> str:
        """The key of the platform, or ""."""
        return _resolve_first_env_value(TOKEN_ENVS[self.provider])[0]

    @property
    def api_base(self) -> str:
        """The API of the GitLab server."""
        return f"{self.server or 'https://gitlab.com'}/api/v4"

    def folder_for(self, kind: Kind) -> str:
        """Return the folder of one kind of record."""
        return f"{self.folder}/{kind}" if self.folder else kind


class Place(NamedTuple):
    """The repository that a site writes to, and those that are filled from it."""

    target: StorageTarget
    copies: tuple[Store, ...] = ()


def read_place(places=None, *, site: str = "") -> Place:
    """
    Read where the records of one site are kept.

    Parameters
    ----------
    places : str or sequence of str, optional
        Words, or one text with commas between them. The first is the main place, the others
        are its copies.

        - ``huggingface``, ``github``, ``gitlab``, ``bitbucket``: the repository
          ``<owner>/<site>-records`` there;
        - ``huggingface:lab``, ``huggingface:lab/answers``: another owner, this repository;
        - ``gitlab:https://git.example.org/lab/answers``: this repository on a GitLab of
          one's own;
        - ``site@main:docs/_records``: a folder in the repository of the site.

        By default the platform of the site.
    site : str, optional
        The address of the repository of the site, ``https://github.com/lab/course``. A place
        that is named after the site needs it.

    Returns
    -------
    Place

    Raises
    ------
    StoreError
        When a word cannot be read, or the proxy cannot propose a file there.

    See Also
    --------
    .._page_feedback._stores.stores : The rule for names.

    Examples
    --------
    >>> place = read_place("huggingface, github", site="https://github.com/lab/course")
    >>> place.target.id
    'huggingface:lab/course-records@main'
    >>> [copy.label for copy in place.copies]
    ['GitHub: lab/course-records-backup']
    """
    words = places.split(",") if isinstance(places, str) else places
    main, *copies = stores("records", words, site=site)
    if main.platform not in TOKEN_ENVS:
        raise StoreError(
            f"records: nothing can be proposed on {main.label}; write one of "
            f"{', '.join(TOKEN_ENVS)}. A repository elsewhere can be a copy, after it"
        )
    if main.server and main.platform != "gitlab":
        raise StoreError(
            f"records: of servers of one's own only GitLab, not {main.label}"
        )
    if words and words[0].strip().startswith(SITE) and not main.folder:
        raise StoreError(
            f"records: say in which folder of the site, for example {SITE}@main:docs/_records"
        )
    for copy in copies:
        if copy.platform not in PLATFORMS:
            raise StoreError(
                f"records: {copy.label} is no repository; the main one fills its copies with Git"
            )
    return Place(
        StorageTarget(
            main.platform, main.repository, main.branch, main.folder, main.server
        ),
        tuple(copies),
    )


@dataclass(**_SLOTS)
class TargetRuntimeState:
    """What the proxy knows about a place since it started."""

    write_capability: str = "unknown"
    failures: int = 0
    open_until: float = 0.0
    last_error_code: str = ""
    last_success_ms: int | None = None
    last_failure_ms: int | None = None


@dataclass(**_SLOTS)
class StorageReceipt:
    """A record that was written: its number, its place and its path there."""

    record_id: str
    place: str
    path: str

    def storage_metadata(self) -> dict[str, Any]:
        """Return what the receipt of the reader keeps about it. No key, no content."""
        return {"recordId": self.record_id, "paths": {self.place: self.path}}


@dataclass(**_SLOTS)
class ReviewReceipt:
    """Provider-neutral code-review receipt for one quarantined contribution."""

    provider: Provider
    target_id: str
    repo: str
    base_branch: str
    review_branch: str
    review_key: str
    review_id: str
    review_url: str
    status: str
    record_id: str
    path: str

    def storage_metadata(self) -> dict[str, Any]:
        """Return what the receipt of the reader keeps about it. No key, no content."""
        return {
            "recordId": self.record_id,
            "paths": {self.target_id: self.path},
            "review": {
                "provider": self.provider,
                "targetId": self.target_id,
                "repo": self.repo,
                "baseBranch": self.base_branch,
                "reviewBranch": self.review_branch,
                "reviewKey": self.review_key,
                "reviewId": self.review_id,
                "reviewUrl": self.review_url,
                "status": self.status,
            },
        }


def review_key_for(receipt_id: str) -> str:
    """Return a non-identifying deterministic key safe for refs and titles."""
    raw = str(receipt_id or "").encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:24]


def review_branch_for(receipt_id: str) -> str:
    return f"ai-contrib-{review_key_for(receipt_id)}"


def review_title_for(receipt_id: str) -> str:
    return f"Dataset contribution {review_key_for(receipt_id)}"


def review_description_for(
    review_identity: str,
    base_branch: str,
    reject_word: str = "close",
    *,
    review_kind: str = "contribution",
) -> str:
    raw = str(review_identity or "")
    key = raw if re.fullmatch(r"[0-9a-f]{24}", raw) else review_key_for(raw)
    if review_kind == "feedback":
        return (
            "Automated maintainer feedback review.\n\n"
            f"- Review key: `{key}`\n"
            f"- Canonical branch: `{base_branch}`\n"
            "- Training eligible while this review is open: **No**\n"
            "- Merge = approve this Q&A + quality signal for the canonical training view.\n"
            "- Repeated quick/detailed updates from the same management receipt update this same review as new commits.\n"
            "- Review the latest revision; earlier commits are the feedback edit history.\n"
            "- The latest merged revision becomes training eligible; close/reject never does.\n"
            f"- {reject_word.capitalize()} without merge = reject the feedback review.\n\n"
            "A participant may withdraw the feedback later; provider Git history is not claimed physically erased."
        )
    return (
        "Automated dataset contribution review.\n\n"
        f"- Review key: `{key}`\n"
        f"- Canonical branch: `{base_branch}`\n"
        "- Training eligible while this review is open: **No**\n"
        "- Repeated submissions from the same management receipt update this same review as new commits.\n"
        "- Merge = approve and make the reviewed record eligible on the canonical branch.\n"
        f"- {reject_word.capitalize()} without merge = reject.\n\n"
        "Review the latest revision; earlier commits are retained as review history."
    )


def feedback_review_key_for(receipt_id: str) -> str:
    """Return a non-identifying stable key for one feedback-review lifecycle."""
    raw = ("feedback:" + str(receipt_id or "")).encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:24]


def feedback_review_branch_for(receipt_id: str) -> str:
    return f"ai-feedback-{feedback_review_key_for(receipt_id)}"


def feedback_review_title_for(receipt_id: str) -> str:
    return f"Feedback review {feedback_review_key_for(receipt_id)}"


def _github_content_bytes(payload: Any) -> bytes | None:
    """
    Decode the file content of a GitHub contents-API response.

    Parameters
    ----------
    payload : object
        The parsed JSON body; any JSON value.

    Returns
    -------
    bytes or None
        The decoded file, or ``None`` when ``payload`` is not an object, has no
        string ``content``, or that string is not base64 (GitHub wraps it in
        newlines, which are removed first).

    Notes
    -----
    Used to confirm an idempotent retry: only equal bytes count as written, so
    every other shape is ``None`` rather than an exception, and only the decode
    error is caught.

    Only canonical base64 is accepted: the decoded bytes must encode back to
    exactly the text received. ``b64decode(..., validate=True)`` alone is not
    enough, because Python 3.8-3.12 accept excess padding (``"QUJD="``) that
    3.13 and newer reject, so the answer would depend on the interpreter.
    """
    text = payload.get("content") if isinstance(payload, dict) else None
    if not isinstance(text, str):
        return None
    encoded = text.replace("\n", "")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except ValueError:  # binascii.Error, and a non-ASCII str
        return None
    if base64.b64encode(decoded).decode("ascii") != encoded:
        return None
    return decoded


def _repository_api(target: StorageTarget) -> tuple[str, dict[str, str]]:
    """Return the address of a repository in the API of its platform, and who asks."""
    if target.provider == "gitlab":
        project = quote(target.repo, safe="")
        return f"{target.api_base}/projects/{project}", {"PRIVATE-TOKEN": target.token}
    headers = {"Authorization": f"Bearer {target.token}", "Accept": "application/json"}
    if target.provider == "bitbucket":
        return (
            f"https://api.bitbucket.org/2.0/repositories/{quote(target.repo)}",
            headers,
        )
    headers["Accept"] = "application/vnd.github+json"
    headers["X-GitHub-Api-Version"] = "2022-11-28"
    return f"https://api.github.com/repos/{quote(target.repo)}", headers


def _dated_path(target: StorageTarget, kind: Kind, name: str, now: float | None) -> str:
    """Return the path of a record that came at *now*."""
    day = datetime.fromtimestamp(now or time.time(), tz=timezone.utc)
    prefix = "fb" if kind == "feedback" else "ct"
    return f"{target.folder_for(kind)}/{day:%Y/%m/%d}/{prefix}_{name}.jsonl"


def canonical_record_path(
    target: StorageTarget, kind: Kind, record_id: str, now: float | None = None
) -> str:
    """Return the path of a record that is named after its content."""
    return _dated_path(target, kind, record_id, now)


def review_record_path(
    target: StorageTarget, receipt_id: str, now: float | None = None
) -> str:
    """Return the stable canonical path owned by one contribution review.

    Review payloads are mutable until approval.  A receipt-derived path lets
    subsequent revisions replace the same logical file on the provider review
    ref instead of accumulating one content-addressed file per resubmission.
    The receipt itself never appears in the path; :func:`review_key_for` hashes it.
    """
    return _dated_path(target, "contributions", review_key_for(receipt_id), now)


def feedback_review_record_path(
    target: StorageTarget, receipt_id: str, now: float | None = None
) -> str:
    """Return the stable canonical path owned by one reviewable feedback item."""
    return _dated_path(target, "feedback", feedback_review_key_for(receipt_id), now)


def record_id_for(content: bytes) -> str:
    """Return the number of a record, made from its content."""
    return hashlib.sha256(content).hexdigest()[:24]


class _Names(NamedTuple):
    """How the review of one receipt is called at the platform."""

    key: str
    branch: str
    title: str


def _names_for(kind: Kind, receipt_id: str) -> _Names:
    if kind == "feedback":
        return _Names(
            feedback_review_key_for(receipt_id),
            feedback_review_branch_for(receipt_id),
            feedback_review_title_for(receipt_id),
        )
    return _Names(
        review_key_for(receipt_id),
        review_branch_for(receipt_id),
        review_title_for(receipt_id),
    )


#: What an answer says about the key. Platforms also answer 404 for a repository that the
#: key cannot see.
_REFUSALS = {401: "denied", 403: "denied", 404: "not-found"}
#: What makes a place one that cannot be written to.
_SHUT = frozenset({"missing-token", *_REFUSALS.values()})
#: After this many seconds a place that took nothing is asked once more.
_ASK_AGAIN_SECONDS = 300.0


class RecordStore:
    """
    One repository with the records of one site, or of several that share it.

    Parameters
    ----------
    place : Place
        From :func:`read_place`.
    client : httpx.AsyncClient, optional
        Set by the server when it starts.

    Notes
    -----
    **Developer notes.** One request at a time goes to a repository: two commits at once
    refuse each other at every platform. There is no queue of failed writes. A record is
    accepted when the repository has it, and copies are not written here.
    """

    def __init__(self, place: Place, client: httpx.AsyncClient | None = None) -> None:
        self.target, self.copies = place
        self.client = client
        self.state = TargetRuntimeState()
        self._lock = asyncio.Lock()
        self._max_attempts = 2
        self._circuit_seconds = 60.0
        self._asked = 0.0
        self._asking: asyncio.Task[None] | None = None

    def ready(self) -> bool:
        """Tell whether a record can be written, as far as is known."""
        return bool(self.target.token) and self.state.write_capability not in _SHUT

    def set_client(self, client: httpx.AsyncClient | None) -> None:
        """Use *client* for requests."""
        self.client = client

    async def initialize(self) -> None:
        """Ask whether the key can write.  Never raises at application startup."""
        self._asked = time.monotonic()
        if not self.target.token:
            self.state.write_capability = "missing-token"
        elif self.target.provider == "huggingface":
            self.state.write_capability = await self._hf_write_capability()
        else:
            self.state.write_capability = await self._repository_answers()

    def ask_again(self) -> None:
        """
        Ask a place that took nothing once more, beside the present request.

        Notes
        -----
        The repository may exist by now, or the key may have got access: nobody has to start
        the proxy again for it. GitHub also answers 403 when it was asked too often.
        """
        waited = time.monotonic() - self._asked >= _ASK_AGAIN_SECONDS
        if self.target.token and not self.ready() and waited:
            self._asked = time.monotonic()
            self._asking = asyncio.get_running_loop().create_task(self.initialize())

    async def _hf_write_capability(self) -> str:
        """Ask Hugging Face whether the key can write to the dataset, without writing."""
        target = self.target
        try:
            from huggingface_hub import HfApi  # noqa: PLC0415

            api = HfApi(token=target.token)
            await asyncio.to_thread(
                _with_bounded_hf_client,
                lambda: api.auth_check(
                    repo_id=target.repo, repo_type="dataset", write=True
                ),
            )
            return "verified"
        except Exception as exc:  # ruff: ignore[blind-except]
            # Only the number: the text of an answer may name what is private. A dataset
            # that does not exist answers 404, and so does one that the key cannot see.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            return _REFUSALS.get(status, "unverified")

    async def _repository_answers(self) -> str:
        """Ask the platform for the repository. It does not say whether the key can write."""
        url, headers = _repository_api(self.target)
        try:
            status = await self._request_no_body(
                "GET", url, headers=headers, timeout=5.0
            )
        except (StorageWriteError, httpx.HTTPError):
            return "unverified"
        return _REFUSALS.get(status, "unverified")

    async def write(
        self,
        *,
        kind: Kind,
        content: bytes,
        commit_message: str,
        path_timestamp: float | None = None,
    ) -> StorageReceipt:
        """
        Write a record to the branch that counts, without a review.

        Parameters
        ----------
        kind : str
            ``"feedback"`` or ``"contributions"``.
        content : bytes
            The record.
        commit_message : str
            For the history of the repository.
        path_timestamp : float, optional
            The time that the path names. With the time of the receipt, a second try after a
            restart writes the same file again, and not one of the next day.

        Returns
        -------
        StorageReceipt

        Raises
        ------
        StorageWriteError
            When the repository did not take it.
        """
        rid = record_id_for(content)
        path = canonical_record_path(self.target, kind, rid, now=path_timestamp)
        now = time.time()
        if self.state.open_until > now:
            raise StorageWriteError("CIRCUIT_OPEN", transient=True)
        if not self.target.token:
            self._mark_failure("MISSING_TOKEN")
            raise StorageWriteError("MISSING_TOKEN")
        async with self._lock:
            for attempt in range(1, self._max_attempts + 1):
                try:
                    await self._dispatch(self.target, path, content, commit_message)
                    break
                except StorageWriteError as exc:  # ruff: ignore[try-except-in-loop]
                    if not exc.transient or attempt == self._max_attempts:
                        self._mark_failure(exc.code)
                        raise
                    await asyncio.sleep(0.001 * 2**attempt)
        self._mark_success()
        return StorageReceipt(rid, self.target.id, path)

    def _mark_success(self) -> None:
        state = self.state
        state.failures = 0
        state.open_until = 0.0
        state.last_error_code = ""
        state.last_success_ms = int(time.time() * 1000)
        if state.write_capability == "unverified":
            state.write_capability = "verified"

    def _mark_failure(self, code: str) -> None:
        state = self.state
        state.failures += 1
        state.last_error_code = code
        state.last_failure_ms = int(time.time() * 1000)
        if state.failures >= 3:  # ruff: ignore[magic-value-comparison]
            state.open_until = time.time() + self._circuit_seconds

    # Reviews: a proposal at the platform for each receipt.

    async def open_review(
        self,
        kind: Kind,
        receipt_id: str,
        *,
        content: bytes,
        commit_message: str,
        path_timestamp: float | None = None,
    ) -> ReviewReceipt:
        """
        Propose a record, or find the proposal that a former try has made.

        Notes
        -----
        The record is written to its last path on a branch of its own. Only what is merged
        into the branch of the place counts. Branch and title are made from the receipt, so
        a second try finds the first one.
        """
        target = self._with_token()
        names = _names_for(kind, receipt_id)
        async with self._lock:
            return await self._open_review_target(
                target,
                branch=names.branch,
                key=names.key,
                title=names.title,
                path=self._review_path(kind, receipt_id, path_timestamp),
                record_id=record_id_for(content),
                content=content,
                message=commit_message,
                description=review_description_for(
                    names.key,
                    target.branch,
                    review_kind="feedback" if kind == "feedback" else "contribution",
                ),
            )

    async def update_review(
        self,
        kind: Kind,
        receipt_id: str,
        *,
        content: bytes,
        commit_message: str,
        path_timestamp: float | None = None,
        review_hint: dict[str, Any] | None = None,
    ) -> ReviewReceipt:
        """
        Replace the content of a proposal that is still open.

        Notes
        -----
        It stays the same proposal, with one more commit: on ``refs/pr/N`` at Hugging Face,
        on its branch elsewhere. What is merged or closed cannot be changed.
        """
        target = self._with_token()
        path = self._review_path(kind, receipt_id, path_timestamp)
        async with self._lock:
            review = await self._find_review(kind, receipt_id, review_hint)
            _refuse_finished(review)
            await self._update_review_target(
                target,
                review=review,
                path=path,
                content=content,
                message=commit_message,
            )
            return replace(review, record_id=record_id_for(content), path=path)

    async def get_review(
        self,
        kind: Kind,
        receipt_id: str,
        *,
        review_hint: dict[str, Any] | None = None,
    ) -> ReviewReceipt | None:
        """
        Return how a proposal stands now, or None when there is none.

        Notes
        -----
        *review_hint* is what the receipt kept when the proposal was opened. With it the
        proposal is asked for by its number, and not looked for among all of them.
        """
        if not self.target.token:
            return None
        async with self._lock:
            return await self._find_review(kind, receipt_id, review_hint)

    async def close_review(
        self,
        kind: Kind,
        receipt_id: str,
        *,
        review_hint: dict[str, Any] | None = None,
    ) -> str:
        """Close a proposal that is still open and remove its branch."""
        target = self._with_token()
        async with self._lock:
            review = await self._find_review(kind, receipt_id, review_hint)
            if review is None:
                return "already-absent"
            if review.status == "merged":
                return "already-merged"
            if review.status not in {"closed", "rejected"}:
                await self._close_review_target(target, review)
            await self._delete_review_branch(target, review.review_branch)
            return "closed"

    async def merge_review(
        self,
        kind: Kind,
        receipt_id: str,
        *,
        review_hint: dict[str, Any] | None = None,
    ) -> ReviewReceipt:
        """
        Merge a proposal through the API, for owners who do not use the web page.

        Raises
        ------
        StorageWriteError
            When there is none, when it was closed, or when the platform does not say that
            it is merged.
        """
        target = self._with_token()
        async with self._lock:
            review = await self._find_review(kind, receipt_id, review_hint)
            if review is not None and review.status == "merged":
                return review
            _refuse_finished(review)
            await self._merge_review_target(target, review)
            merged = await self._refresh_review_target(target, review)
            if merged is None:
                raise StorageWriteError("REVIEW_MERGE_CONFIRM", transient=True)
            if merged.status != "merged":
                raise StorageWriteError("REVIEW_MERGE_PENDING", transient=True)
            await self._delete_review_branch(target, merged.review_branch)
            return merged

    def _with_token(self) -> StorageTarget:
        """Return the target, when there is a key for it."""
        if not self.target.token:
            raise StorageWriteError("MISSING_TOKEN")
        return self.target

    def _review_path(self, kind: Kind, receipt_id: str, now: float | None) -> str:
        path = feedback_review_record_path if kind == "feedback" else review_record_path
        return path(self.target, receipt_id, now)

    async def _find_review(
        self, kind: Kind, receipt_id: str, review_hint: dict[str, Any] | None
    ) -> ReviewReceipt | None:
        """Return the proposal of a receipt, by its number or else by its title."""
        names = _names_for(kind, receipt_id)
        hinted = self._review_from_hint(
            self.target, branch=names.branch, key=names.key, review_hint=review_hint
        )
        if hinted is not None:
            return await self._refresh_review_target(self.target, hinted)
        return await self._discover_review_target(
            self.target, branch=names.branch, key=names.key, title=names.title
        )

    @staticmethod
    def _review_from_hint(  # ruff: ignore[too-many-return-statements]
        target: StorageTarget,
        *,
        branch: str,
        key: str,
        review_hint: dict[str, Any] | None,
    ) -> ReviewReceipt | None:
        if not isinstance(review_hint, dict):
            return None
        raw = (
            review_hint.get("review")
            if isinstance(review_hint.get("review"), dict)
            else review_hint
        )
        if not isinstance(raw, dict):
            return None
        review_id = str(raw.get("reviewId") or "").strip()
        if not re.fullmatch(r"[0-9]{1,20}", review_id):
            return None
        if str(raw.get("provider") or "") != target.provider:
            return None
        if str(raw.get("targetId") or "") != target.id:
            return None
        if str(raw.get("repo") or "") != target.repo:
            return None
        if str(raw.get("baseBranch") or "") != target.branch:
            return None
        if str(raw.get("reviewKey") or "") != key:
            return None
        hinted_branch = str(raw.get("reviewBranch") or branch)
        if target.provider != "huggingface" and hinted_branch != branch:
            return None
        return ReviewReceipt(
            provider=target.provider,
            target_id=target.id,
            repo=target.repo,
            base_branch=target.branch,
            review_branch=branch,
            review_key=key,
            review_id=review_id,
            review_url=str(raw.get("reviewUrl") or "")[:2048],
            status=str(raw.get("status") or "unknown").lower(),
            record_id=str(review_hint.get("recordId") or ""),
            path=str((review_hint.get("paths") or {}).get(target.id) or ""),
        )

    async def _refresh_review_target(  # ruff: ignore[too-many-branches, too-many-return-statements]
        self,
        target: StorageTarget,
        review: ReviewReceipt,
    ) -> ReviewReceipt | None:
        """Refresh one known review directly by provider-native review ID."""
        if target.provider == "huggingface":
            try:
                from huggingface_hub import HfApi  # noqa: PLC0415

                api = HfApi(token=target.token)
                details = await asyncio.to_thread(
                    _with_bounded_hf_client,
                    lambda: api.get_discussion_details(
                        target.repo, int(review.review_id), repo_type="dataset"
                    ),
                )
                if not bool(getattr(details, "is_pull_request", False)):
                    return None
                return replace(
                    review,
                    review_url=str(getattr(details, "url", "") or review.review_url)[
                        :2048
                    ],
                    status=str(
                        getattr(details, "status", "unknown") or "unknown"
                    ).lower(),
                )
            except ValueError:
                return None
            except Exception as exc:  # noqa: BLE001
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status == 404:  # ruff: ignore[magic-value-comparison]
                    return None
                raise StorageWriteError(
                    "HF_REVIEW_LOOKUP",
                    transient=status is None or status in _TRANSIENT_STATUS,
                ) from exc
        if target.provider == "github":
            api, headers = _repository_api(target)
            status, data = await self._request_bounded_json(
                "GET",
                f"{api}/pulls/{quote(review.review_id)}",
                headers=headers,
                timeout=5.0,
            )
            if status == 404:  # ruff: ignore[magic-value-comparison]
                return None
            if status != 200:  # ruff: ignore[magic-value-comparison]
                raise StorageWriteError(
                    "GITHUB_REVIEW_LOOKUP", transient=status in _TRANSIENT_STATUS
                )
            data = data or {}
            state = (
                "merged"
                if data.get("merged_at")
                else (
                    "draft"
                    if data.get("draft") and data.get("state") == "open"
                    else str(data.get("state") or "unknown")
                )
            )
            return replace(
                review,
                review_url=str(data.get("html_url") or review.review_url)[:2048],
                status=state,
            )
        if target.provider == "gitlab":
            api, headers = _repository_api(target)
            status, data = await self._request_bounded_json(
                "GET",
                f"{api}/merge_requests/{quote(review.review_id)}",
                headers=headers,
                timeout=5.0,
            )
            if status == 404:  # ruff: ignore[magic-value-comparison]
                return None
            if status != 200:  # ruff: ignore[magic-value-comparison]
                raise StorageWriteError(
                    "GITLAB_REVIEW_LOOKUP", transient=status in _TRANSIENT_STATUS
                )
            data = data or {}
            state = str(data.get("state") or "unknown")
            if state == "opened":
                state = "open"
            return replace(
                review,
                review_url=str(data.get("web_url") or review.review_url)[:2048],
                status=state,
            )
        api, headers = _repository_api(target)
        status, data = await self._request_bounded_json(
            "GET",
            f"{api}/pullrequests/{quote(review.review_id)}",
            headers=headers,
            timeout=5.0,
        )
        if status == 404:  # ruff: ignore[magic-value-comparison]
            return None
        if status != 200:  # ruff: ignore[magic-value-comparison]
            raise StorageWriteError(
                "BITBUCKET_REVIEW_LOOKUP", transient=status in _TRANSIENT_STATUS
            )
        data = data or {}
        state = str(data.get("state") or "unknown").upper()
        mapped = {
            "OPEN": "open",
            "MERGED": "merged",
            "DECLINED": "closed",
            "SUPERSEDED": "closed",
        }.get(state, state.lower())
        html_url = ((data.get("links") or {}).get("html") or {}).get(
            "href"
        ) or review.review_url
        return replace(review, review_url=str(html_url)[:2048], status=mapped)

    async def _open_review_target(
        self,
        target: StorageTarget,
        *,
        branch: str,
        key: str,
        title: str,
        path: str,
        record_id: str,
        content: bytes,
        message: str,
        description: str | None = None,
    ) -> ReviewReceipt:
        existing = await self._discover_review_target(
            target, branch=branch, key=key, title=title
        )
        if existing is not None:
            return replace(existing, record_id=record_id, path=path)
        if target.provider == "huggingface":
            return await self._open_hf_review(
                target,
                branch,
                key,
                title,
                path,
                record_id,
                content,
                message,
                description,
            )
        if target.provider == "github":
            return await self._open_github_review(
                target,
                branch,
                key,
                title,
                path,
                record_id,
                content,
                message,
                description,
            )
        if target.provider == "gitlab":
            return await self._open_gitlab_review(
                target,
                branch,
                key,
                title,
                path,
                record_id,
                content,
                message,
                description,
            )
        return await self._open_bitbucket_review(
            target, branch, key, title, path, record_id, content, message
        )

    async def _update_review_target(
        self,
        target: StorageTarget,
        *,
        review: ReviewReceipt,
        path: str,
        content: bytes,
        message: str,
    ) -> None:
        if target.provider == "huggingface":
            await self._write_hf(
                replace(target, branch=f"refs/pr/{review.review_id}"),
                path,
                content,
                message,
            )
            return
        if target.provider == "github":
            await self._write_github_review_update(
                replace(target, branch=review.review_branch), path, content, message
            )
            return
        if target.provider == "gitlab":
            await self._write_gitlab_review_update(
                replace(target, branch=review.review_branch), path, content, message
            )
            return
        await self._write_bitbucket(
            replace(target, branch=review.review_branch), path, content, message
        )

    async def _discover_review_target(
        self,
        target: StorageTarget,
        *,
        branch: str,
        key: str,
        title: str,
    ) -> ReviewReceipt | None:
        if target.provider == "huggingface":
            return await self._discover_hf_review(target, branch, key, title)
        if target.provider == "github":
            return await self._discover_github_review(target, branch, key, title)
        if target.provider == "gitlab":
            return await self._discover_gitlab_review(target, branch, key, title)
        return await self._discover_bitbucket_review(target, branch, key, title)

    @staticmethod
    def _review_receipt(
        target: StorageTarget,
        *,
        branch: str,
        key: str,
        review_id: Any,
        review_url: Any,
        status: str,
        record_id: str = "",
        path: str = "",
    ) -> ReviewReceipt:
        return ReviewReceipt(
            provider=target.provider,
            target_id=target.id,
            repo=target.repo,
            base_branch=target.branch,
            review_branch=branch,
            review_key=key,
            review_id=str(review_id or ""),
            review_url=str(review_url or "")[:2048],
            status=str(status or "unknown").lower(),
            record_id=record_id,
            path=path,
        )

    async def _open_hf_review(  # ruff: ignore[too-many-positional-arguments]
        self,
        target,
        branch,
        key,
        title,
        path,
        record_id,
        content,
        message,
        description=None,
    ):
        try:
            from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

            api = HfApi(token=target.token)
            info = await asyncio.to_thread(
                _with_bounded_hf_client,
                lambda: api.create_commit(
                    repo_id=target.repo,
                    repo_type="dataset",
                    revision=target.branch,
                    operations=[
                        CommitOperationAdd(path_in_repo=path, path_or_fileobj=content)
                    ],
                    commit_message=f"{title} · revision 1",
                    commit_description=description
                    or review_description_for(key, target.branch),
                    create_pr=True,
                ),
            )
            url = str(getattr(info, "pr_url", "") or "")
            match = re.search(r"/(?:discussions|pulls?)/(\d+)(?:[/?#]|$)", url)
            rid = match.group(1) if match else ""
            if not rid:
                found = await self._discover_hf_review(target, branch, key, title)
                if found is None:
                    raise StorageWriteError("HF_REVIEW_DISCOVERY", transient=True)
                return replace(found, record_id=record_id, path=path)
            return self._review_receipt(
                target,
                branch=branch,
                key=key,
                review_id=rid,
                review_url=url,
                status="open",
                record_id=record_id,
                path=path,
            )
        except StorageWriteError:
            raise
        except Exception as exc:  # noqa: BLE001
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise StorageWriteError(
                "HF_REVIEW_OPEN",
                transient=status is None or status in _TRANSIENT_STATUS,
            ) from exc

    async def _discover_hf_review(self, target, branch, key, title):
        try:
            from huggingface_hub import HfApi  # noqa: PLC0415

            api = HfApi(token=target.token)

            def _scan():
                out = []
                for i, item in enumerate(
                    api.get_repo_discussions(
                        target.repo, repo_type="dataset", discussion_type="pull_request"
                    )
                ):
                    # Legacy/unbound receipts only. New reviews persist their
                    # provider-native review ID and use direct lookup instead.
                    if i >= 1000:  # ruff: ignore[magic-value-comparison]
                        break
                    out.append(item)
                return out

            items = await asyncio.to_thread(_with_bounded_hf_client, _scan)
            for item in items:
                if getattr(item, "title", "") == title and bool(
                    getattr(item, "is_pull_request", False)
                ):
                    num = int(getattr(item, "num", 0) or 0)
                    url = f"https://huggingface.co/datasets/{target.repo}/discussions/{num}"
                    return self._review_receipt(
                        target,
                        branch=branch,
                        key=key,
                        review_id=num,
                        review_url=url,
                        status=str(getattr(item, "status", "unknown")),
                    )
            return None
        except Exception as exc:  # noqa: BLE001
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise StorageWriteError(
                "HF_REVIEW_LOOKUP",
                transient=status is None or status in _TRANSIENT_STATUS,
            ) from exc

    async def _open_github_review(  # ruff: ignore[too-many-positional-arguments]
        self,
        target,
        branch,
        key,
        title,
        path,
        record_id,
        content,
        message,
        description=None,
    ):
        api, headers = _repository_api(target)
        ref_url = f"{api}/git/ref/heads/{quote(target.branch, safe='')}"
        status, data = await self._request_bounded_json(
            "GET", ref_url, headers=headers, timeout=5.0
        )
        if status != 200:  # ruff: ignore[magic-value-comparison]
            raise StorageWriteError(
                "GITHUB_REVIEW_BASE", transient=status in _TRANSIENT_STATUS
            )
        sha = str(((data or {}).get("object") or {}).get("sha") or "")
        if not sha:
            raise StorageWriteError("GITHUB_REVIEW_BASE_SHA")
        create_ref = f"{api}/git/refs"
        status = await self._request_no_body(
            "POST",
            create_ref,
            headers=headers,
            json={"ref": f"refs/heads/{branch}", "sha": sha},
            timeout=5.0,
        )
        if status not in {201, 422}:
            raise StorageWriteError(
                "GITHUB_REVIEW_BRANCH", transient=status in _TRANSIENT_STATUS
            )
        await self._write_github(
            replace(target, branch=branch), path, content, f"{title} · revision 1"
        )
        pulls = f"{api}/pulls"
        status, data = await self._request_bounded_json(
            "POST",
            pulls,
            headers=headers,
            json={
                "title": title,
                "head": branch,
                "base": target.branch,
                "body": description or review_description_for(key, target.branch),
            },
            timeout=5.0,
        )
        if status == 201:  # ruff: ignore[magic-value-comparison]
            return self._review_receipt(
                target,
                branch=branch,
                key=key,
                review_id=(data or {}).get("number"),
                review_url=(data or {}).get("html_url"),
                status="open",
                record_id=record_id,
                path=path,
            )
        if status in {409, 422}:
            found = await self._discover_github_review(target, branch, key, title)
            if found is not None:
                return replace(found, record_id=record_id, path=path)
        raise StorageWriteError(
            "GITHUB_REVIEW_OPEN", transient=status in _TRANSIENT_STATUS
        )

    async def _discover_github_review(self, target, branch, key, title):
        api, headers = _repository_api(target)
        url = f"{api}/pulls"
        status, data = await self._request_bounded_json(
            "GET",
            url,
            headers=headers,
            params={
                "state": "all",
                "head": f"{target.repo.split('/', maxsplit=1)[0]}:{branch}",
                "base": target.branch,
                "per_page": 10,
            },
            timeout=5.0,
        )
        if status != 200:  # ruff: ignore[magic-value-comparison]
            raise StorageWriteError(
                "GITHUB_REVIEW_LOOKUP", transient=status in _TRANSIENT_STATUS
            )
        for item in data if isinstance(data, list) else []:
            if str((item.get("head") or {}).get("ref") or "") != branch:
                continue
            state = (
                "merged"
                if item.get("merged_at")
                else (
                    "draft"
                    if item.get("draft") and item.get("state") == "open"
                    else str(item.get("state") or "unknown")
                )
            )
            return self._review_receipt(
                target,
                branch=branch,
                key=key,
                review_id=item.get("number"),
                review_url=item.get("html_url"),
                status=state,
            )
        return None

    async def _open_gitlab_review(  # ruff: ignore[too-many-positional-arguments]
        self,
        target,
        branch,
        key,
        title,
        path,
        record_id,
        content,
        message,
        description=None,
    ):
        api, headers = _repository_api(target)
        branch_url = f"{api}/repository/branches"
        status = await self._request_no_body(
            "POST",
            branch_url,
            headers=headers,
            params={"branch": branch, "ref": target.branch},
            timeout=5.0,
        )
        if status not in {201, 400}:
            raise StorageWriteError(
                "GITLAB_REVIEW_BRANCH", transient=status in _TRANSIENT_STATUS
            )
        await self._write_gitlab(
            replace(target, branch=branch), path, content, f"{title} · revision 1"
        )
        mr_url = f"{api}/merge_requests"
        status, data = await self._request_bounded_json(
            "POST",
            mr_url,
            headers=headers,
            json={
                "source_branch": branch,
                "target_branch": target.branch,
                "title": title,
                "description": (
                    description or review_description_for(key, target.branch)
                ),
                "remove_source_branch": True,
            },
            timeout=5.0,
        )
        if status == 201:  # ruff: ignore[magic-value-comparison]
            return self._review_receipt(
                target,
                branch=branch,
                key=key,
                review_id=(data or {}).get("iid"),
                review_url=(data or {}).get("web_url"),
                status="open",
                record_id=record_id,
                path=path,
            )
        if status in {400, 409}:
            found = await self._discover_gitlab_review(target, branch, key, title)
            if found is not None:
                return replace(found, record_id=record_id, path=path)
        raise StorageWriteError(
            "GITLAB_REVIEW_OPEN", transient=status in _TRANSIENT_STATUS
        )

    async def _discover_gitlab_review(self, target, branch, key, title):
        api, headers = _repository_api(target)
        url = f"{api}/merge_requests"
        status, data = await self._request_bounded_json(
            "GET",
            url,
            headers=headers,
            params={
                "scope": "all",
                "state": "all",
                "source_branch": branch,
                "target_branch": target.branch,
                "per_page": 20,
            },
            timeout=5.0,
        )
        if status != 200:  # ruff: ignore[magic-value-comparison]
            raise StorageWriteError(
                "GITLAB_REVIEW_LOOKUP", transient=status in _TRANSIENT_STATUS
            )
        for item in data if isinstance(data, list) else []:
            if str(item.get("source_branch") or "") != branch:
                continue
            state = str(item.get("state") or "unknown")
            if state == "opened":
                state = "open"
            return self._review_receipt(
                target,
                branch=branch,
                key=key,
                review_id=item.get("iid"),
                review_url=item.get("web_url"),
                status=state,
            )
        return None

    async def _open_bitbucket_review(  # ruff: ignore[too-many-positional-arguments]
        self,
        target,
        branch,
        key,
        title,
        path,
        record_id,
        content,
        message,
        description=None,
    ):
        api, headers = _repository_api(target)
        branch_url = f"{api}/refs/branches"
        status = await self._request_no_body(
            "POST",
            branch_url,
            headers=headers,
            json={"name": branch, "target": {"hash": target.branch}},
            timeout=5.0,
        )
        if status not in {201, 400}:
            raise StorageWriteError(
                "BITBUCKET_REVIEW_BRANCH", transient=status in _TRANSIENT_STATUS
            )
        await self._write_bitbucket(
            replace(target, branch=branch), path, content, f"{title} · revision 1"
        )
        pr_url = f"{api}/pullrequests"
        status, data = await self._request_bounded_json(
            "POST",
            pr_url,
            headers=headers,
            json={
                "title": title,
                "source": {"branch": {"name": branch}},
                "destination": {"branch": {"name": target.branch}},
                "close_source_branch": True,
                "description": (
                    description or review_description_for(key, target.branch, "decline")
                ),
            },
            timeout=5.0,
        )
        if status == 201:  # ruff: ignore[magic-value-comparison]
            html_url = (((data or {}).get("links") or {}).get("html") or {}).get(
                "href"
            ) or ""
            return self._review_receipt(
                target,
                branch=branch,
                key=key,
                review_id=(data or {}).get("id"),
                review_url=html_url,
                status="open",
                record_id=record_id,
                path=path,
            )
        if status in {400, 409}:
            found = await self._discover_bitbucket_review(target, branch, key, title)
            if found is not None:
                return replace(found, record_id=record_id, path=path)
        raise StorageWriteError(
            "BITBUCKET_REVIEW_OPEN", transient=status in _TRANSIENT_STATUS
        )

    async def _discover_bitbucket_review(self, target, branch, key, title):
        api, headers = _repository_api(target)
        url = f"{api}/pullrequests"
        query = f'source.branch.name="{branch}"'
        for state in ("OPEN", "MERGED", "DECLINED", "SUPERSEDED"):
            status, data = await self._request_bounded_json(
                "GET",
                url,
                headers=headers,
                params={"state": state, "q": query, "pagelen": 10},
                timeout=5.0,
            )
            if status != 200:  # ruff: ignore[magic-value-comparison]
                raise StorageWriteError(
                    "BITBUCKET_REVIEW_LOOKUP", transient=status in _TRANSIENT_STATUS
                )
            for item in (
                (data or {}).get("values", []) if isinstance(data, dict) else []
            ):
                if (
                    str(
                        ((item.get("source") or {}).get("branch") or {}).get("name")
                        or ""
                    )
                    != branch
                ):
                    continue
                raw = str(item.get("state") or state).upper()
                mapped = {
                    "OPEN": "open",
                    "MERGED": "merged",
                    "DECLINED": "closed",
                    "SUPERSEDED": "closed",
                }.get(raw, "unknown")
                html_url = ((item.get("links") or {}).get("html") or {}).get(
                    "href"
                ) or ""
                return self._review_receipt(
                    target,
                    branch=branch,
                    key=key,
                    review_id=item.get("id"),
                    review_url=html_url,
                    status=mapped,
                )
        return None

    async def _close_review_target(
        self, target: StorageTarget, review: ReviewReceipt
    ) -> None:
        if target.provider == "huggingface":
            try:
                from huggingface_hub import HfApi  # noqa: PLC0415

                api = HfApi(token=target.token)
                await asyncio.to_thread(
                    _with_bounded_hf_client,
                    lambda: api.change_discussion_status(
                        target.repo,
                        int(review.review_id),
                        "closed",
                        repo_type="dataset",
                    ),
                )
                return
            except Exception as exc:  # noqa: BLE001
                raise StorageWriteError("HF_REVIEW_CLOSE", transient=True) from exc
        if target.provider == "github":
            api, headers = _repository_api(target)
            url = f"{api}/pulls/{quote(review.review_id)}"
            status = await self._request_no_body(
                "PATCH", url, headers=headers, json={"state": "closed"}, timeout=5.0
            )
        elif target.provider == "gitlab":
            api, headers = _repository_api(target)
            url = f"{api}/merge_requests/{quote(review.review_id)}"
            status = await self._request_no_body(
                "PUT", url, headers=headers, json={"state_event": "close"}, timeout=5.0
            )
        else:
            api, headers = _repository_api(target)
            url = f"{api}/pullrequests/{quote(review.review_id)}/decline"
            status = await self._request_no_body(
                "POST", url, headers=headers, timeout=5.0
            )
        if status not in {200, 201, 204}:
            raise StorageWriteError(
                f"{target.provider.upper()}_REVIEW_CLOSE",
                transient=status in _TRANSIENT_STATUS,
            )

    async def _merge_review_target(
        self, target: StorageTarget, review: ReviewReceipt
    ) -> None:
        if target.provider == "huggingface":
            try:
                from huggingface_hub import HfApi  # noqa: PLC0415

                api = HfApi(token=target.token)
                await asyncio.to_thread(
                    _with_bounded_hf_client,
                    lambda: api.merge_pull_request(
                        target.repo, int(review.review_id), repo_type="dataset"
                    ),
                )
                return
            except Exception as exc:  # noqa: BLE001
                raise StorageWriteError("HF_REVIEW_MERGE", transient=True) from exc
        if target.provider == "github":
            api, headers = _repository_api(target)
            url = f"{api}/pulls/{quote(review.review_id)}/merge"
            status = await self._request_no_body(
                "PUT",
                url,
                headers=headers,
                json={
                    "commit_title": f"Merge dataset contribution {review.review_key}"
                },
                timeout=5.0,
            )
        elif target.provider == "gitlab":
            api, headers = _repository_api(target)
            url = f"{api}/merge_requests/{quote(review.review_id)}/merge"
            status = await self._request_no_body(
                "PUT", url, headers=headers, timeout=5.0
            )
        else:
            api, headers = _repository_api(target)
            url = f"{api}/pullrequests/{quote(review.review_id)}/merge"
            status = await self._request_no_body(
                "POST", url, headers=headers, timeout=5.0
            )
        if status not in {200, 201, 202}:
            raise StorageWriteError(
                f"{target.provider.upper()}_REVIEW_MERGE",
                transient=status in _TRANSIENT_STATUS,
            )

    async def _delete_review_branch(self, target: StorageTarget, branch: str) -> None:
        try:
            if target.provider == "huggingface":
                # HF pull requests use refs/pr/* rather than ordinary source branches.
                return
            if target.provider == "github":
                api, headers = _repository_api(target)
                url = f"{api}/git/refs/heads/{quote(branch, safe='')}"
            elif target.provider == "gitlab":
                api, headers = _repository_api(target)
                url = f"{api}/repository/branches/{quote(branch, safe='')}"
            else:
                api, headers = _repository_api(target)
                url = f"{api}/refs/branches/{quote(branch, safe='')}"
            status = await self._request_no_body(
                "DELETE", url, headers=headers, timeout=5.0
            )
            if status not in {200, 204, 404}:
                raise StorageWriteError(
                    f"{target.provider.upper()}_REVIEW_BRANCH_DELETE",
                    transient=status in _TRANSIENT_STATUS,
                )
        except StorageWriteError:
            raise
        except Exception:  # ruff: ignore[blind-except]
            # Source-branch cleanup is hygiene, not review-state authority.
            return

    async def remove(self, path: str, commit_message: str) -> str:
        """
        Remove a record from the branch that counts, after a reader took it back.

        Parameters
        ----------
        path : str
            Where the receipt says that it is.
        commit_message : str
            For the history of the repository.

        Returns
        -------
        str
            ``"removed-current-view"``, ``"already-absent"``, ``"unknown-path"``, or
            ``"degraded"`` when the platform did not do it.

        Notes
        -----
        Every platform keeps the history. The copies lose the file with their next update.
        """
        target = self.target
        if not path:
            return "unknown-path"
        delete = {
            "huggingface": self._delete_hf,
            "github": self._delete_github,
            "gitlab": self._delete_gitlab,
            "bitbucket": self._delete_bitbucket,
        }[target.provider]
        try:
            async with self._lock:
                return await delete(self._with_token(), path, commit_message)
        except StorageWriteError:
            return "degraded"

    async def _delete_hf(self, target: StorageTarget, path: str, message: str) -> str:
        try:
            from huggingface_hub import CommitOperationDelete, HfApi  # noqa: PLC0415

            api = HfApi(token=target.token)
            await asyncio.to_thread(
                _with_bounded_hf_client,
                lambda: api.create_commit(
                    repo_id=target.repo,
                    repo_type="dataset",
                    revision=target.branch,
                    operations=[CommitOperationDelete(path_in_repo=path)],
                    commit_message=message,
                ),
            )
            return "removed-current-view"
        except Exception as exc:  # noqa: BLE001
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 404:  # ruff: ignore[magic-value-comparison]
                return "already-absent"
            raise StorageWriteError(
                "HF_DELETE", transient=status in _TRANSIENT_STATUS
            ) from exc

    async def _delete_github(
        self, target: StorageTarget, path: str, message: str
    ) -> str:
        api, headers = _repository_api(target)
        url = f"{api}/contents/{quote(path, safe='/')}"
        current_status, current_json = await self._request_bounded_json(
            "GET", url, headers=headers, params={"ref": target.branch}, timeout=5.0
        )
        if current_status == 404:  # ruff: ignore[magic-value-comparison]
            return "already-absent"
        if current_status != 200:  # ruff: ignore[magic-value-comparison]
            raise StorageWriteError(
                "GITHUB_DELETE_LOOKUP", transient=current_status in _TRANSIENT_STATUS
            )
        sha = str((current_json or {}).get("sha") or "")
        if not sha:
            raise StorageWriteError("GITHUB_DELETE_SHA")
        status = await self._request_no_body(
            "DELETE",
            url,
            headers=headers,
            json={"message": message, "sha": sha, "branch": target.branch},
            timeout=5.0,
        )
        if status in {200, 204}:
            return "removed-current-view"
        if status == 404:  # ruff: ignore[magic-value-comparison]
            return "already-absent"
        raise StorageWriteError("GITHUB_DELETE", transient=status in _TRANSIENT_STATUS)

    async def _delete_gitlab(
        self, target: StorageTarget, path: str, message: str
    ) -> str:
        api, headers = _repository_api(target)
        file_path = quote(path, safe="")
        url = f"{api}/repository/files/{file_path}"
        status = await self._request_no_body(
            "DELETE",
            url,
            headers=headers,
            json={"branch": target.branch, "commit_message": message},
            timeout=5.0,
        )
        if status in {200, 204}:
            return "removed-current-view"
        if status == 404:  # ruff: ignore[magic-value-comparison]
            return "already-absent"
        raise StorageWriteError("GITLAB_DELETE", transient=status in _TRANSIENT_STATUS)

    async def _delete_bitbucket(
        self, target: StorageTarget, path: str, message: str
    ) -> str:
        api, headers = _repository_api(target)
        read_url = f"{api}/src/{quote(target.branch, safe='')}/{quote(path, safe='/')}"
        current_status = await self._request_no_body(
            "GET", read_url, headers=headers, timeout=5.0
        )
        if current_status == 404:  # ruff: ignore[magic-value-comparison]
            return "already-absent"
        if current_status != 200:  # ruff: ignore[magic-value-comparison]
            raise StorageWriteError(
                "BITBUCKET_DELETE_LOOKUP", transient=current_status in _TRANSIENT_STATUS
            )
        url = f"{api}/src"
        form = urlencode(
            [("branch", target.branch), ("message", message), ("files", "/" + path)]
        )
        delete_headers = {
            **headers,
            "Content-Type": "application/x-www-form-urlencoded",
        }
        status = await self._request_no_body(
            "POST",
            url,
            headers=delete_headers,
            content=form.encode("utf-8"),
            timeout=5.0,
        )
        if status in {200, 201}:
            return "removed-current-view"
        raise StorageWriteError(
            "BITBUCKET_DELETE", transient=status in _TRANSIENT_STATUS
        )

    async def _dispatch(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        try:
            if target.provider == "huggingface":
                await self._write_hf(target, path, content, message)
            elif target.provider == "github":
                await self._write_github(target, path, content, message)
            elif target.provider == "gitlab":
                await self._write_gitlab(target, path, content, message)
            else:
                await self._write_bitbucket(target, path, content, message)
        except StorageWriteError:
            raise
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            # A transport failure can happen after the provider accepted the
            # mutation but before this process received the response. Treat the
            # outcome as ambiguous so the contribution lifecycle fails safe to
            # reconciliation instead of reopening quarantine/re-promotion.
            raise StorageWriteError(
                f"{target.provider.upper()}_TRANSPORT", transient=True
            ) from exc

    async def _write_hf(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        try:
            from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

            api = HfApi(token=target.token)
            await asyncio.to_thread(
                _with_bounded_hf_client,
                lambda: api.create_commit(
                    repo_id=target.repo,
                    repo_type="dataset",
                    revision=target.branch,
                    operations=[
                        CommitOperationAdd(path_in_repo=path, path_or_fileobj=content)
                    ],
                    commit_message=message,
                ),
            )
        except Exception as exc:  # noqa: BLE001
            # Keep the exception private.  HTTP permission/transient distinction is
            # intentionally coarse here because huggingface_hub exception classes
            # differ across supported versions.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            text = str(status or "")
            # No response status means the commit outcome is unknown (timeout,
            # connection reset, provider client transport failure). Conservatively
            # classify that as ambiguous/transient rather than retry-safe failure.
            transient = status is None or text in {
                "408",
                "409",
                "425",
                "429",
                "500",
                "502",
                "503",
                "504",
            }
            raise StorageWriteError("HF_WRITE", transient=transient) from exc

    def _client(self) -> httpx.AsyncClient:
        if self.client is None:
            raise StorageWriteError("NO_HTTP_CLIENT", transient=True)
        return self.client

    async def _request_no_body(self, method: str, url: str, **kwargs: Any) -> int:
        client = self._client()
        request = client.build_request(method, url, **kwargs)
        response = await client.send(request, stream=True)
        try:
            return response.status_code
        finally:
            await response.aclose()

    async def _request_bounded_json(
        self, method: str, url: str, **kwargs: Any
    ) -> tuple[int, Any]:
        client = self._client()
        request = client.build_request(method, url, **kwargs)
        response = await client.send(request, stream=True)
        try:
            limit = _control_response_limit()
            declared = response.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > limit:
                raise StorageWriteError("PROVIDER_RESPONSE_TOO_LARGE")
            buf = bytearray()
            async for chunk in response.aiter_bytes():
                buf.extend(chunk)
                if len(buf) > limit:
                    raise StorageWriteError("PROVIDER_RESPONSE_TOO_LARGE")
            if not buf:
                payload = {}
            else:
                try:
                    payload = json.loads(bytes(buf))
                except Exception as exc:
                    raise StorageWriteError("PROVIDER_RESPONSE_JSON") from exc
            return response.status_code, payload
        finally:
            await response.aclose()

    async def _write_github(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        api, headers = _repository_api(target)
        url = f"{api}/contents/{quote(path, safe='/')}"
        payload = {
            "message": message,
            "content": base64.b64encode(content).decode("ascii"),
            "branch": target.branch,
        }
        status = await self._request_no_body(
            "PUT", url, headers=headers, json=payload, timeout=5.0
        )
        if status in {200, 201}:
            return
        # A retry may encounter an already-created idempotent path.  Confirm
        # content equality before treating the conflict as success.
        if status in {409, 422}:
            get_status, get_json = await self._request_bounded_json(
                "GET", url, headers=headers, params={"ref": target.branch}, timeout=5.0
            )
            if (
                get_status == 200  # ruff: ignore[magic-value-comparison]
                and _github_content_bytes(get_json) == content
            ):
                return
        raise StorageWriteError("GITHUB_WRITE", transient=status in _TRANSIENT_STATUS)

    async def _write_github_review_update(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        api, headers = _repository_api(target)
        url = f"{api}/contents/{quote(path, safe='/')}"
        status, current = await self._request_bounded_json(
            "GET", url, headers=headers, params={"ref": target.branch}, timeout=5.0
        )
        if status not in {200, 404}:
            raise StorageWriteError(
                "GITHUB_REVIEW_UPDATE_LOOKUP", transient=status in _TRANSIENT_STATUS
            )
        payload = {
            "message": message,
            "content": base64.b64encode(content).decode("ascii"),
            "branch": target.branch,
        }
        if status == 200:  # ruff: ignore[magic-value-comparison]
            sha = str((current or {}).get("sha") or "")
            if not sha:
                raise StorageWriteError("GITHUB_REVIEW_UPDATE_SHA")
            payload["sha"] = sha
        write_status = await self._request_no_body(
            "PUT", url, headers=headers, json=payload, timeout=5.0
        )
        if write_status not in {200, 201}:
            raise StorageWriteError(
                "GITHUB_REVIEW_UPDATE", transient=write_status in _TRANSIENT_STATUS
            )

    async def _write_gitlab_review_update(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        api, headers = _repository_api(target)
        file_path = quote(path, safe="")
        url = f"{api}/repository/files/{file_path}"
        get_status, _ = await self._request_bounded_json(
            "GET", url, headers=headers, params={"ref": target.branch}, timeout=5.0
        )
        if get_status not in {200, 404}:
            raise StorageWriteError(
                "GITLAB_REVIEW_UPDATE_LOOKUP", transient=get_status in _TRANSIENT_STATUS
            )
        payload = {
            "branch": target.branch,
            "commit_message": message,
            "content": content.decode("utf-8"),
        }
        method = (
            "PUT"
            if get_status == 200  # ruff: ignore[magic-value-comparison]
            else "POST"
        )
        write_status = await self._request_no_body(
            method, url, headers=headers, json=payload, timeout=5.0
        )
        if write_status not in {200, 201}:
            raise StorageWriteError(
                "GITLAB_REVIEW_UPDATE", transient=write_status in _TRANSIENT_STATUS
            )

    async def _write_gitlab(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        api, headers = _repository_api(target)
        file_path = quote(path, safe="")
        url = f"{api}/repository/files/{file_path}"
        payload = {
            "branch": target.branch,
            "commit_message": message,
            "content": content.decode("utf-8"),
        }
        status = await self._request_no_body(
            "POST", url, headers=headers, json=payload, timeout=5.0
        )
        if status in {200, 201}:
            return
        if status == 400:  # ruff: ignore[magic-value-comparison]
            get_status, get_json = await self._request_bounded_json(
                "GET", url, headers=headers, params={"ref": target.branch}, timeout=5.0
            )
            if (
                get_status == 200  # ruff: ignore[magic-value-comparison]
                and isinstance(get_json, dict)
                and get_json.get("content_sha256")
                == hashlib.sha256(content).hexdigest()
            ):
                return
        raise StorageWriteError("GITLAB_WRITE", transient=status in _TRANSIENT_STATUS)

    async def _write_bitbucket(
        self, target: StorageTarget, path: str, content: bytes, message: str
    ) -> None:
        api, headers = _repository_api(target)
        url = f"{api}/src"
        files = {"/" + path: (path.rsplit("/", 1)[-1], content, "application/x-ndjson")}
        data = {"branch": target.branch, "message": message}
        status = await self._request_no_body(
            "POST", url, headers=headers, data=data, files=files, timeout=5.0
        )
        if status in {200, 201}:
            return
        raise StorageWriteError(
            "BITBUCKET_WRITE", transient=status in _TRANSIENT_STATUS
        )


def _refuse_finished(review: ReviewReceipt | None) -> None:
    """Refuse to change what is not there, merged or closed."""
    if review is None:
        raise StorageWriteError("REVIEW_NOT_FOUND")
    if review.status == "merged":
        raise StorageWriteError("REVIEW_MERGED")
    if review.status in {"closed", "rejected"}:
        raise StorageWriteError("REVIEW_CLOSED")


class RecordStores:
    """
    The places of all sites of one proxy.

    Notes
    -----
    **Developer notes.** Sites that name the same repository share one
    :class:`RecordStore`, and with it the lock: two would refuse each other's commits.
    """

    def __init__(self) -> None:
        self._of_site: dict[str, RecordStore] = {}
        self._by_place: dict[str, RecordStore] = {}
        self._client: httpx.AsyncClient | None = None

    def __iter__(self) -> Iterator[RecordStore]:
        return iter(self._by_place.values())

    def add(self, site_id: str, place: Place) -> RecordStore:
        """Give a site its place. ``""`` stands for every site that has none."""
        store = self._shared(place)
        self._of_site[site_id] = store
        return store

    def of_site(self, site_id: str | None) -> RecordStore | None:
        """Return the place of a site, or None when nothing is kept for it."""
        return self._of_site.get(site_id or "", self._of_site.get(""))

    def at(self, place: str) -> RecordStore:
        """
        Return the place that an older receipt names.

        Notes
        -----
        A site can have moved since. What a reader takes back is where it was put.

        Raises
        ------
        StoreError
            When *place* is not the :attr:`StorageTarget.id` of a place.
        """
        return self._by_place.get(place) or self._shared(read_place([place]))

    def _shared(self, place: Place) -> RecordStore:
        store = self._by_place.get(place.target.id)
        if store is None:
            store = self._by_place[place.target.id] = RecordStore(place, self._client)
        return store

    def set_client(self, client: httpx.AsyncClient | None) -> None:
        """Use *client* for the requests of every place."""
        self._client = client
        for store in self:
            store.set_client(client)

    async def initialize(self) -> None:
        """Ask every place whether it can be written to."""
        await asyncio.gather(*(store.initialize() for store in self))
