# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
A live, bounded model list for an OpenAI-compatible Path-1 backend.

Hosted OpenAI-compatible providers (Nebius Token Factory among them) add and
retire models several times a year, so a hard-coded ``ALLOWED_MODELS`` goes
stale. With ``BACKEND_MODEL_CATALOG=live`` the proxy reads the backend's own
``GET .../v1/models`` with the server-held ``BACKEND_AUTH_TOKEN`` and accepts
exactly the text models listed there (optionally narrowed by an explicit
``ALLOWED_MODELS``).

Rules
-----
* The models URL is derived from ``BACKEND_URL`` by replacing its
  ``/chat/completions`` suffix with ``/models``; any other ``BACKEND_URL``
  cannot use the live catalog (refused at startup, never guessed).
* The response is read with a byte ceiling and a timeout. Ids must match a
  conservative pattern; at most :data:`MAX_MODELS` are kept, in the backend's
  order, without duplicates.
* With ``verbose=true`` providers describe ``architecture.modality`` (for
  example ``"text->text"`` or ``"text+image->text"``). Only models whose output
  is text are kept; embedding, rerank and image models never become chat
  models. Items without a modality are kept (non-verbose providers).
* A failed refresh keeps the last good list (state ``stale``); before the
  first success the list is empty (state ``failed``), so the proxy fails
  closed. Nothing here is ever logged with the token or the response body.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import httpx

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_MODELS",
    "MODEL_ID",
    "BackendModelCatalog",
    "models_url",
    "parse_model_ids",
]

#: Most model ids kept from one backend; every id is checked per request.
MAX_MODELS = 256
#: Largest models response read (verbose lists carry pricing and limits).
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_CHAT_SUFFIX = "/chat/completions"
#: What a model id looks like; anything else is never sent, listed or logged.
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")


def models_url(chat_url: str) -> str | None:
    """
    Return the models URL beside a chat-completions URL, or ``None``.

    Parameters
    ----------
    chat_url : str
        ``BACKEND_URL``, for example
        ``https://api.tokenfactory.nebius.com/v1/chat/completions``.

    Returns
    -------
    str or None
        ``.../v1/models``; ``None`` when ``chat_url`` does not end with
        ``/chat/completions`` or carries a query or fragment.

    Examples
    --------
    >>> models_url("https://api.example.org/v1/chat/completions")
    'https://api.example.org/v1/models'
    >>> models_url("https://api.example.org/v1") is None
    True
    """
    url = str(chat_url or "").strip()
    if "?" in url or "#" in url or not url.endswith(_CHAT_SUFFIX):
        return None
    base = url[: -len(_CHAT_SUFFIX)]
    if not base.startswith(("https://", "http://")) or base.endswith("/"):
        return None
    return base + "/models"


def _outputs_text(item: Mapping[str, Any]) -> bool:
    """Return whether a model item produces text (unknown modality counts as text)."""
    architecture = item.get("architecture")
    modality = (
        architecture.get("modality") if isinstance(architecture, Mapping) else None
    )
    if not isinstance(modality, str) or "->" not in modality:
        return True
    output = modality.split("->", 1)[1]
    return {part.strip().lower() for part in output.split("+")} == {"text"}


def parse_model_ids(payload: Any, *, max_models: int = MAX_MODELS) -> tuple[str, ...]:
    """
    Return the text model ids of an OpenAI-compatible ``/v1/models`` response.

    Parameters
    ----------
    payload : object
        Decoded JSON: ``{"object": "list", "data": [{"id": ...}, ...]}``.
    max_models : int, optional
        Cap on the number of ids returned.

    Returns
    -------
    tuple of str
        Ids in the backend's order, without duplicates or invalid ids.

    Raises
    ------
    TypeError
        When ``payload`` does not have the list shape.

    Examples
    --------
    >>> parse_model_ids(
    ...     {
    ...         "data": [
    ...             {
    ...                 "id": "org/chat",
    ...                 "architecture": {"modality": "text+image->text"},
    ...             },
    ...             {
    ...                 "id": "org/embed",
    ...                 "architecture": {"modality": "text->embedding"},
    ...             },
    ...             {"id": "org/chat"},
    ...             {"id": "bad id"},
    ...         ]
    ...     }
    ... )
    ('org/chat',)
    """
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, list):
        raise TypeError("models response has no data list")
    seen: dict[str, None] = {}
    for item in data:
        if not isinstance(item, Mapping):
            continue
        model = item.get("id")
        if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
            continue
        if not _outputs_text(item):
            continue
        seen[model] = None
        if len(seen) >= max_models:
            break
    return tuple(seen)


class BackendModelCatalog:
    """
    The current model list of one backend, refreshed on a schedule.

    Parameters
    ----------
    url : str
        The models URL (from :func:`models_url`).
    token : str
        Bearer token sent to ``url`` only; may be empty for a keyless backend.
    ttl_s : float
        Seconds between refreshes.
    restrict : iterable of str, optional
        When given, only these ids are accepted even if the backend lists more.
    timeout_s : float, optional
        Request timeout.
    clock : callable, optional
        Monotonic clock; tests pass a stub.

    Notes
    -----
    **Developer note.** :meth:`models` is synchronous and never waits, so
    request handlers read the last good list without I/O; :meth:`run` refreshes
    in the background. One lock prevents overlapping refreshes.
    """

    def __init__(
        self,
        *,
        url: str,
        token: str,
        ttl_s: float,
        restrict: Iterable[str] | None = None,
        timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = url
        self._token = token
        self.ttl_s = float(ttl_s)
        self._restrict = frozenset(restrict) if restrict is not None else None
        self._timeout_s = float(timeout_s)
        self._clock = clock
        self._models: tuple[str, ...] = ()
        self._fetched_at: float | None = None
        self._failed_at: float | None = None
        self._lock = asyncio.Lock()

    def models(self) -> tuple[str, ...]:
        """Return the last good list (empty before the first success)."""
        return self._models

    def state(self) -> str:
        """Return ``pending``, ``ready``, ``stale`` or ``failed``."""
        if self._fetched_at is None:
            return "failed" if self._failed_at is not None else "pending"
        if self._failed_at is not None and self._failed_at > self._fetched_at:
            return "stale"
        return "ready"

    def public_status(self) -> dict[str, Any]:
        """Return browser-safe facts: no URL, no token, no model ids."""
        age = (
            None
            if self._fetched_at is None
            else round(self._clock() - self._fetched_at)
        )
        return {
            "source": "live",
            "state": self.state(),
            "models": len(self._models),
            "age_s": age,
            "ttl_s": round(self.ttl_s),
            "restricted": self._restrict is not None,
        }

    async def refresh(self, client: Any) -> bool:
        """
        Read the backend's model list once; keep the last good list on failure.

        Parameters
        ----------
        client : httpx.AsyncClient
            The proxy's shared client (redirects are not followed).

        Returns
        -------
        bool
            Whether the list was replaced.
        """
        async with self._lock:
            try:
                headers = {"Accept": "application/json"}
                if self._token:
                    headers["Authorization"] = f"Bearer {self._token}"
                async with client.stream(
                    "GET",
                    self._url,
                    params={"verbose": "true"},
                    headers=headers,
                    timeout=self._timeout_s,
                    follow_redirects=False,
                ) as response:
                    if response.status_code != 200:  # noqa: PLR2004
                        raise ValueError(f"HTTP {response.status_code}")
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_RESPONSE_BYTES:
                            raise ValueError("models response too large")
                        chunks.append(chunk)
                payload = json.loads(b"".join(chunks).decode("utf-8"))
                # Narrow before bounding: a long list must not push an allowed
                # model past the bound.
                models = parse_model_ids(
                    payload,
                    max_models=MAX_MODELS if self._restrict is None else sys.maxsize,
                )
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                # ValueError: HTTP status, size, JSON; TypeError: response shape.
                # Only the type is logged: never the URL's token or the body.
                logger.warning(
                    "AI proxy: backend model catalog refresh failed (%s).",
                    type(exc).__name__,
                )
                self._failed_at = self._clock()
                return False
            if self._restrict is not None:
                models = tuple(m for m in models if m in self._restrict)[:MAX_MODELS]
            self._models = models
            self._fetched_at = self._clock()
            return True

    async def run(self, client: Any) -> None:
        """Refresh every ``ttl_s`` until cancelled (the first refresh is the caller's)."""
        while True:
            await asyncio.sleep(self.ttl_s)
            await self.refresh(client)
