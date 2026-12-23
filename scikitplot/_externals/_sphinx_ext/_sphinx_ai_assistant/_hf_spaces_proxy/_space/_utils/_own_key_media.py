# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Images, speech and video with a reader's own key: what they have in common.

One request makes one file, on the reader's account. A :class:`MediaMaker` says
which providers make a kind of file, how each is asked, and what in its answer
is the file. :mod:`._own_key_image`, :mod:`._own_key_speech` and :mod:`._own_key_video` have
one each.

Notes
-----
**User note** -- Nothing is kept here, and Google is asked to keep nothing
either (it does by default).

**Developer note** -- What a file is, is read from its first bytes. The
provider's word for it is not used, and an address in an answer is never opened.

**Developer note** -- A new kind is a module with a :class:`MediaMaker`, one
route and one row in the panel's ``_ANSWER_KINDS``.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ._availability import Refusal
from ._backend_model_catalog import MODEL_ID
from ._own_key import own_refusal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ._model_endpoints import ModelEndpoint

__all__ = [
    "INTERACTIONS_URL",
    "MAX_ANSWER_BYTES",
    "Interface",
    "MediaMaker",
    "OwnKeyMediaError",
    "decoded",
    "interactions_file",
    "interactions_request",
    "media_refusal",
    "request_fields",
]

#: Largest file passed on, and the largest answer read for it (Base64 is a
#: third longer, and answers have some text beside it).
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_ANSWER_BYTES = 24 * 1024 * 1024
MAX_LISTED = 1000

#: Google's interface for every kind of answer. ``generateContent`` and the
#: OpenAI-compatible one exist too; this is the one it recommends, and the one
#: that can be told not to store the request.
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


class OwnKeyMediaError(ValueError):
    """The request cannot be sent. The message is for the reader."""


@dataclass(frozen=True)
class Interface:
    """
    How one provider makes one kind of file.

    Parameters
    ----------
    url : str
        Where it is asked; the host its chat address has.
    ask : callable
        ``(url, endpoint, asked) -> (url, headers, body)``.
    read : callable
        ``answer bytes -> file``, as bytes or Base64 text; None without one.
    models_url : str, optional
        A list with models of this kind only.
    """

    url: str
    ask: Callable[[str, ModelEndpoint, Any], tuple[str, dict, dict]]
    read: Callable[[bytes], bytes | str | None]
    models_url: str | None = None


@dataclass(frozen=True)
class MediaMaker:
    """
    One kind of file that a reader's key can make.

    Parameters
    ----------
    name : str
        What readers call it, in the plural.
    providers : dict of str to Interface
        By the ids of :data:`._own_key.PROVIDERS`.
    parse : callable
        Reads the request of the browser; raises :class:`OwnKeyMediaError`.
    type_of : callable
        ``first bytes -> media type``; None for what is not passed on.
    likely : re.Pattern
        Words that names of such models have. They only put likely names first.
    max_request_bytes : int
        Largest request of the browser.
    max_file_bytes : int, optional
        Largest file passed on.
    voices : callable, optional
        ``(provider, list) -> {model: voices}`` for a kind that has voices.
    """

    name: str
    providers: dict[str, Interface]
    parse: Callable[[bytes], Any]
    type_of: Callable[[bytes], str | None]
    likely: re.Pattern[str] = field(repr=False)
    max_request_bytes: int
    max_file_bytes: int = MAX_FILE_BYTES
    voices: Callable[[str, Any], Mapping[str, list[str]]] | None = None

    def request(
        self, endpoint: ModelEndpoint, asked: Any
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """
        Return how the provider is asked.

        Parameters
        ----------
        endpoint : ModelEndpoint
            From :func:`._own_key.own_endpoint`.
        asked : object
            From ``parse``.

        Returns
        -------
        tuple of (str, dict, dict)
            Address, headers and JSON body.

        Raises
        ------
        OwnKeyMediaError
            If this provider makes no such file here.
        """
        interface = self.providers.get(endpoint.provider)
        if interface is None:
            raise OwnKeyMediaError(
                f"{self.name} are not possible with {endpoint.label} here. Choose "
                "another provider."
            )
        return interface.ask(interface.url, endpoint, asked)

    def file(self, provider: str, answer: bytes) -> tuple[bytes, str] | None:
        """
        Return the file of a provider's answer.

        Parameters
        ----------
        provider : str
            A key of ``providers``.
        answer : bytes
            The whole answer.

        Returns
        -------
        tuple of (bytes, str) or None
            The file and its media type; None when the answer has none, which
            is how a model declines.

        Raises
        ------
        ValueError
            If something else is in its place, or it is too large.
        TypeError
            If the answer has another shape.
        """
        try:
            data = self.providers[provider].read(answer)
        except (AttributeError, IndexError, KeyError) as exc:
            raise TypeError("not an answer of this interface") from exc
        if data is None:
            return None
        if isinstance(data, str):
            if len(data) > self.max_file_bytes * 4 // 3 + 4:
                raise ValueError("the file is too large")
            data = decoded(data)
        kind = self.type_of(data) if isinstance(data, bytes) else None
        if kind is None or len(data) > self.max_file_bytes:
            raise ValueError("not a file of this kind, or too large")
        return data, kind

    def models_url(self, provider: str) -> str | None:
        """
        Return the address of a list with models of this kind only.

        Parameters
        ----------
        provider : str
            A provider's id.

        Returns
        -------
        str or None
            None: the provider's general list has them.
        """
        interface = self.providers.get(provider)
        return interface.models_url if interface else None

    def models(self, answer: Any) -> list[str]:
        """
        Return the names in a provider's list, likely ones first.

        Parameters
        ----------
        answer : object
            The decoded list.

        Returns
        -------
        list of str
            Lists do not say what a model makes, so no name is left out.

        Raises
        ------
        TypeError
            If the answer is not a model list.
        """
        rows = answer.get("data") if isinstance(answer, dict) else None
        if not isinstance(rows, list):
            raise TypeError("not a model list")
        names = dict.fromkeys(
            row["id"].removeprefix("models/")
            for row in rows
            if isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and MODEL_ID.fullmatch(row["id"])
        )
        return sorted(names, key=lambda name: not self.likely.search(name))[:MAX_LISTED]


def decoded(text: str) -> bytes:
    """
    Decode Base64; anything else is empty.

    Parameters
    ----------
    text : str
        Base64 without line breaks.

    Returns
    -------
    bytes

    Examples
    --------
    >>> decoded("aGk="), decoded("no!")
    (b'hi', b'')
    """
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return b""


def request_fields(
    body: bytes, text_field: str, max_chars: int, others: frozenset[str]
) -> tuple[str, str, dict[str, Any]]:
    """
    Read the fields that every request has.

    Parameters
    ----------
    body : bytes
        The JSON of the browser.
    text_field : str
        Name of the field with the reader's words.
    max_chars : int
        Its longest length.
    others : frozenset of str
        Further fields that are allowed.

    Returns
    -------
    tuple of (str, str, dict)
        The model, the words, and the whole request.

    Raises
    ------
    OwnKeyMediaError
        If a field is missing, unknown, too long or not what it should be.
    """
    try:
        raw = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise OwnKeyMediaError("The request is not JSON.") from None
    if not isinstance(raw, dict) or set(raw) - {"model", text_field} - others:
        raise OwnKeyMediaError("The request has a field that is not known here.")
    model, text = raw.get("model"), raw.get(text_field)
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        raise OwnKeyMediaError("The model's name is missing or not a name.")
    if not isinstance(text, str) or not text.strip():
        raise OwnKeyMediaError("The text is empty.")
    if len(text) > max_chars:
        raise OwnKeyMediaError(f"The text is longer than {max_chars:,} characters.")
    return model, text.strip(), raw


def interactions_request(
    url: str, endpoint: ModelEndpoint, model: str, content: Any, kind: str, **more: Any
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """
    Return a request of Google's Interactions interface.

    Parameters
    ----------
    url : str
        Its address.
    endpoint : ModelEndpoint
        From :func:`._own_key.own_endpoint`.
    model : str
        The model's name.
    content : str or list
        What the model gets.
    kind : str
        ``"image"``, ``"audio"`` or ``"video"``.
    **more
        Further fields of the body.

    Returns
    -------
    tuple of (str, dict, dict)
        Address, headers and JSON body. ``store`` is on by default there.
    """
    body = {
        "model": model,
        "input": content,
        "response_format": {"type": kind},
        "store": False,
        **more,
    }
    return url, {"x-goog-api-key": endpoint.token}, body


def interactions_file(answer: bytes, kind: str) -> str | None:
    """
    Return the file in an answer of Google's Interactions interface.

    Parameters
    ----------
    answer : bytes
        The JSON.
    kind : str
        ``"image"``, ``"audio"`` or ``"video"``.

    Returns
    -------
    str or None
        The last one, as Base64: the ones before it are drafts of it.
    """
    files = [
        part["data"]
        for step in json.loads(answer)["steps"]
        if step.get("type") == "model_output"
        for part in step.get("content") or ()
        if part.get("type") == kind and part.get("data")
    ]
    return files[-1] if files else None


def media_refusal(status: int, body: bytes = b"") -> Refusal:
    """
    Classify a refusal, in the reader's terms.

    Parameters
    ----------
    status : int
        The provider's HTTP status.
    body : bytes, optional
        The start of its body; only known marks in it are looked for.

    Returns
    -------
    Refusal

    Notes
    -----
    Google answers "429, try again" to a key without billing, whose limit is
    zero. Waiting never helps there, so it has its own code.

    Examples
    --------
    >>> media_refusal(429, b"Quota exceeded ... limit: 0, model: x").code
    'OWN_KEY_NO_MEDIA_QUOTA'
    >>> media_refusal(429).code
    'UPSTREAM_RATE_LIMITED'
    >>> media_refusal(400, b'{"error": {"code": "moderation_blocked"}}').code
    'OWN_KEY_NO_MEDIA'
    """
    marks = body.lower()
    if status == 429 and re.search(rb"limit: 0\b", marks):  # noqa: PLR2004
        return Refusal("OWN_KEY_NO_MEDIA_QUOTA")
    if status == 400 and b"moderation" in marks:  # noqa: PLR2004
        return Refusal("OWN_KEY_NO_MEDIA")
    return own_refusal(status, body)
