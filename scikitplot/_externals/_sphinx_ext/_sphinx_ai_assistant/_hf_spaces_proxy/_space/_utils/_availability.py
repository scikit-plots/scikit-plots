# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
What an upstream just refused, and for how long to believe it.

A provider that answers "payment required" or "model not supported" will
answer the same to the next reader. :func:`classify_refusal` turns such an
answer into one public code and says what it is about (the whole provider, or
one model); :class:`RefusalBoard` remembers it for a few minutes, so the
proxy can offer something that works and say why the rest is missing.

Notes
-----
**User note** -- Nothing here is permanent. A refusal is forgotten after
:data:`REFUSAL_TTL_S` seconds or on the next success, so topping up an
account or fixing a token needs no restart.

**Developer note** -- Only refusals that do not depend on the reader's text
are remembered: 401, 402, 404 and "this model is not served". A plain 400, a
403, a 429 and every 5xx may be about one request or one moment, so they are
reported but not remembered. The upstream body is read (bounded) to recognise
an error *code*; it is never returned or logged.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

__all__ = [
    "MAX_REFUSAL_BODY_BYTES",
    "REFUSAL_TTL_S",
    "UNBILLED",
    "Refusal",
    "RefusalBoard",
    "classify_refusal",
    "refusal_in",
]

#: Seconds a refusal is believed.
REFUSAL_TTL_S = 300.0

#: Most refusals remembered at once; the oldest is dropped first.
MAX_REFUSALS = 1024

#: Most bytes of a refusal read to find its error code.
MAX_REFUSAL_BODY_BYTES = 16 * 1024

#: What each public code means: what the reader can do, then what the site's
#: owner can. Every client shows this text, also one that knows no codes.
_MESSAGES = {
    "UPSTREAM_OUT_OF_CREDIT": (
        "The AI provider's account for this site has no credit left. Choose another "
        "model or try again later. Site owner: top up the provider account."
    ),
    "UPSTREAM_AUTH_OR_ACCESS_REJECTED": (
        "The AI provider did not accept this site's key for this model. Choose another "
        "model. Site owner: check the provider key and its access."
    ),
    "UPSTREAM_MODEL_NOT_AVAILABLE": (
        "The AI provider no longer serves this model. Choose another model. Site owner: "
        "replace it in the site's model list."
    ),
    "UPSTREAM_RATE_LIMITED": (
        "The AI provider is busy. Wait a moment and try again, or choose another model."
    ),
    "UPSTREAM_SERVICE_ERROR": (
        "The AI provider has a problem right now. Try again later, or choose another "
        "model."
    ),
    "UPSTREAM_REQUEST_REJECTED": (
        "The AI provider could not process this request. Shorten the text or its "
        "context, or choose another model."
    ),
    # A reader's own key (see _own_key): the site's owner can do nothing.
    "OWN_KEY_REJECTED": (
        "The AI provider did not accept your key for this model. Check the key and "
        "what it may use, or choose another model."
    ),
    "OWN_KEY_OUT_OF_CREDIT": (
        "Your account at the AI provider has no credit left. Top it up, or choose "
        "another model."
    ),
    "OWN_KEY_MODEL_NOT_AVAILABLE": (
        "The AI provider has no model with this name for your key. Choose one from "
        "its list."
    ),
    "OWN_KEY_NO_MEDIA_QUOTA": (
        "The AI provider allows your key none of these. Google, for one, makes images "
        "and speech only with billing switched on; waiting does not help."
    ),
    "OWN_KEY_NO_MEDIA": (
        "The model made no file. It may have declined, or it answers in text only. "
        "Say it differently, or choose a model made for this."
    ),
    "OWN_KEY_MEDIA_TIMEOUT": (
        "It took too long. The AI provider may still have made and billed it, so look "
        "at your account before you try again."
    ),
    "OWN_KEY_JOB_GONE": (
        "The AI provider does not have this video any more, or it was made with another "
        "key."
    ),
    "OWN_KEY_MEDIA_UNREADABLE": (
        "The AI provider's answer could not be read. It may have been billed, so look "
        "at your account before you try again."
    ),
}

#: Provider error codes that mean "this model is not served here".
_MODEL_CODES = frozenset(
    {"model_not_supported", "model_not_found", "model_not_available"}
)


@dataclass(frozen=True)
class Refusal:
    """
    One classified upstream refusal.

    Parameters
    ----------
    code : str
        Public error code the browser explains.
    scope : str or None
        ``"endpoint"`` when every request to this provider will fail the same
        way, ``"model"`` when this model's will, None when it may be about
        this request only.
    reason : str or None
        Public reason for the generation catalog; set with ``scope``.
    """

    code: str
    scope: str | None = None
    reason: str | None = None

    @property
    def message(self) -> str:
        """What the refusal means, for the reader; never the provider's words."""
        return _MESSAGES[self.code]


def _names_a_missing_model(body: bytes) -> bool:
    """Return whether an OpenAI-style error body says the model is not served."""
    try:
        error = json.loads(body.decode("utf-8")).get("error")
    except (UnicodeDecodeError, ValueError, AttributeError, RecursionError):
        return False
    return isinstance(error, dict) and error.get("code") in _MODEL_CODES


def classify_refusal(status: int, body: bytes = b"") -> Refusal:  # noqa: PLR0911
    """
    Classify a non-success upstream answer.

    Parameters
    ----------
    status : int
        The upstream HTTP status.
    body : bytes, optional
        The start of the upstream body; only its error code is looked at.

    Returns
    -------
    Refusal

    Examples
    --------
    >>> classify_refusal(402).reason
    'provider-out-of-credit'
    >>> classify_refusal(400, b'{"error": {"code": "model_not_supported"}}').scope
    'model'
    >>> classify_refusal(400).scope is None
    True
    """
    if status == 402:  # noqa: PLR2004
        return Refusal("UPSTREAM_OUT_OF_CREDIT", "endpoint", "provider-out-of-credit")
    if status == 401:  # noqa: PLR2004
        return Refusal(
            "UPSTREAM_AUTH_OR_ACCESS_REJECTED", "endpoint", "provider-key-rejected"
        )
    if status == 404 or (  # noqa: PLR2004
        status in {400, 422} and _names_a_missing_model(body)
    ):
        return Refusal("UPSTREAM_MODEL_NOT_AVAILABLE", "model", "model-not-served")
    if status == 403:  # noqa: PLR2004
        return Refusal("UPSTREAM_AUTH_OR_ACCESS_REJECTED")
    if status == 429:  # noqa: PLR2004
        return Refusal("UPSTREAM_RATE_LIMITED")
    if 500 <= status <= 599:  # noqa: PLR2004
        return Refusal("UPSTREAM_SERVICE_ERROR")
    return Refusal("UPSTREAM_REQUEST_REJECTED")


def refusal_in(body: object) -> Refusal | None:
    """
    Read back the refusal from an error answer of this proxy.

    Parameters
    ----------
    body : object
        Body of a response written with :attr:`Refusal.code`.

    Returns
    -------
    Refusal or None
        None when the body names no known code; nothing else of it is used.

    Examples
    --------
    >>> refusal_in(b'{"code": "UPSTREAM_OUT_OF_CREDIT"}').code
    'UPSTREAM_OUT_OF_CREDIT'
    >>> refusal_in(b'{"code": "SOMETHING_ELSE"}') is None
    True
    """
    if not isinstance(body, (bytes, bytearray)):
        return None
    try:
        code = json.loads(bytes(body)).get("code")
    except (UnicodeDecodeError, ValueError, AttributeError, RecursionError):
        return None
    return Refusal(code) if isinstance(code, str) and code in _MESSAGES else None


#: Refusals that cost nothing: another provider of the same model may be asked.
UNBILLED = frozenset(
    {
        "UPSTREAM_OUT_OF_CREDIT",
        "UPSTREAM_MODEL_NOT_AVAILABLE",
        "UPSTREAM_AUTH_OR_ACCESS_REJECTED",
    }
)


class RefusalBoard:
    """
    Recent refusals, by what was refused.

    Parameters
    ----------
    ttl_s : float, optional
        Seconds a refusal is believed.
    limit : int, optional
        Most entries kept.
    clock : callable, optional
        Monotonic clock; tests pass a stub.

    Notes
    -----
    **Developer note** -- Each process keeps its own board. It is advice about
    where to send the next request, not a permission, so replicas need not
    agree.
    """

    def __init__(
        self,
        *,
        ttl_s: float = REFUSAL_TTL_S,
        limit: int = MAX_REFUSALS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_s = float(ttl_s)
        self._limit = int(limit)
        self._clock = clock
        self._entries: OrderedDict[Hashable, tuple[str, float]] = OrderedDict()

    def note(self, key: Hashable, reason: str) -> None:
        """
        Remember that *key* was refused.

        Parameters
        ----------
        key : hashable
            What was refused.
        reason : str
            Public reason.
        """
        self._entries[key] = (reason, self._clock())
        self._entries.move_to_end(key)
        while len(self._entries) > self._limit:
            self._entries.popitem(last=False)

    def forget(self, *keys: Hashable) -> None:
        """
        Forget refusals, after a success.

        Parameters
        ----------
        *keys : hashable
            What works again.
        """
        for key in keys:
            self._entries.pop(key, None)

    def reason(self, key: Hashable) -> str | None:
        """
        Return why *key* was refused recently.

        Parameters
        ----------
        key : hashable
            What is about to be used.

        Returns
        -------
        str or None
            None when it was not refused, or long enough ago.
        """
        entry = self._entries.get(key)
        if entry is None:
            return None
        reason, noted = entry
        if self._clock() - noted >= self._ttl_s:
            del self._entries[key]
            return None
        return reason
