# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Images with a reader's own key: one request, one image, on the reader's account.

:mod:`._own_key` knows the providers and the key. This module knows the two
interfaces that make images, and what in their answers is an image.

Notes
-----
**User note** -- A description goes in, optionally with an image to change. One
PNG, JPEG or WebP comes back. Nothing is kept here, and Google is asked to keep
nothing either (it does by default).

**Developer note** -- What the bytes are is read from the bytes. The provider's
word for the type is not used, an SVG (which can hold scripts) is refused, and
an address in an answer is never opened.

**Developer note** -- Gemini has an OpenAI-compatible address for images too.
Google recommends the Interactions interface for new work, and only that one can
change an image and be told not to store the request.

References
----------
.. [1] https://ai.google.dev/gemini-api/docs/image-generation
.. [2] https://ai.google.dev/gemini-api/docs/migrate-to-interactions
.. [3] https://developers.openai.com/api/reference/resources/images
.. [4] https://openrouter.ai/docs/api/api-reference/images/generate-an-image
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._availability import Refusal
from ._backend_model_catalog import MODEL_ID
from ._own_key import own_refusal

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._model_endpoints import ModelEndpoint

__all__ = [
    "IMAGE_PROVIDERS",
    "MAX_ANSWER_BYTES",
    "MAX_REQUEST_BYTES",
    "ImageRequest",
    "OwnKeyImageError",
    "image_from",
    "image_models",
    "image_models_url",
    "image_refusal",
    "image_request",
    "image_type",
    "parse_image_request",
]

#: Longest description; the shortest limit of the providers is 32,000.
MAX_PROMPT_CHARS = 12_000
#: Longest image to change, as Base64. OpenAI takes 20,971,520 characters with
#: the ``data:`` prefix.
MAX_SOURCE_CHARS = 20_000_000
MAX_REQUEST_BYTES = MAX_SOURCE_CHARS + 128 * 1024
#: Largest image passed on, and the largest answer read for it (Base64 is a
#: third longer, and answers have some text beside it).
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_ANSWER_BYTES = 24 * 1024 * 1024
MAX_LISTED = 1000

_DATA_URL = re.compile(r"data:image/(?:png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})")
#: Words that names of image models have. They only put likely names first.
_LIKELY = re.compile(r"image|banana|imagen|flux|dall-e|seedream", re.IGNORECASE)


class OwnKeyImageError(ValueError):
    """The request cannot be sent. The message is for the reader."""


@dataclass(frozen=True)
class ImageRequest:
    """
    What a reader asks for.

    Parameters
    ----------
    model : str
        The provider's name of the model.
    prompt : str
        The description, or the change to make.
    source : bytes
        The image to change; empty for a new one.
    """

    model: str
    prompt: str
    source: bytes = b""


@dataclass(frozen=True)
class _Interface:
    """Where a provider makes images, and how it is asked and read."""

    url: str
    ask: Callable[[str, ModelEndpoint, ImageRequest], tuple[str, dict, dict]]
    read: Callable[[Any], Any]
    models_url: str | None = None


def image_type(data: bytes) -> str | None:
    r"""
    Return the media type of an image, read from its first bytes.

    Parameters
    ----------
    data : bytes
        The image, or its first 12 bytes.

    Returns
    -------
    str or None
        None for anything but PNG, JPEG and WebP.

    Examples
    --------
    >>> image_type(b"\x89PNG\r\n\x1a\n....")
    'image/png'
    >>> image_type(b"<svg onload='...'/>") is None
    True
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _data_url(data: bytes) -> str:
    return f"data:{image_type(data)};base64,{base64.b64encode(data).decode('ascii')}"


def _ask_interactions(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    """Ask Google. ``store`` is on by default there."""
    content: Any = asked.prompt
    if asked.source:
        content = [
            {"type": "text", "text": asked.prompt},
            {
                "type": "image",
                "mime_type": image_type(asked.source),
                "data": base64.b64encode(asked.source).decode("ascii"),
            },
        ]
    return (
        url,
        {"x-goog-api-key": endpoint.token},
        {
            "model": asked.model,
            "input": content,
            "response_format": {"type": "image"},
            "store": False,
        },
    )


def _read_interactions(answer: Any) -> Any:
    """Return the last image: the ones before it are drafts of the same answer."""
    images = [
        part["data"]
        for step in answer["steps"]
        if step.get("type") == "model_output"
        for part in step.get("content") or ()
        if part.get("type") == "image" and part.get("data")
    ]
    return images[-1] if images else None


def _ask_openai(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    body: dict[str, Any] = {"model": asked.model, "prompt": asked.prompt, "n": 1}
    if asked.source:
        url = url.replace("/images/generations", "/images/edits")
        body["images"] = [{"image_url": _data_url(asked.source)}]
    return url, {"Authorization": f"Bearer {endpoint.token}"}, body


def _ask_openrouter(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    body: dict[str, Any] = {"model": asked.model, "prompt": asked.prompt, "n": 1}
    if asked.source:
        body["input_references"] = [
            {"type": "image_url", "image_url": {"url": _data_url(asked.source)}}
        ]
    return url, {"Authorization": f"Bearer {endpoint.token}"}, body


def _read_images(answer: Any) -> Any:
    return answer["data"][0].get("b64_json") if answer["data"] else None


#: The providers of :data:`._own_key.PROVIDERS` that make images.
IMAGE_PROVIDERS: dict[str, _Interface] = {
    "gemini": _Interface(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        _ask_interactions,
        _read_interactions,
    ),
    "openai": _Interface(
        "https://api.openai.com/v1/images/generations", _ask_openai, _read_images
    ),
    "openrouter": _Interface(
        "https://openrouter.ai/api/v1/images",
        _ask_openrouter,
        _read_images,
        # The general list leaves out models that make nothing but images.
        models_url="https://openrouter.ai/api/v1/images/models",
    ),
}


def parse_image_request(body: bytes) -> ImageRequest:
    """
    Read a reader's request.

    Parameters
    ----------
    body : bytes
        JSON with ``model``, ``prompt`` and optionally ``image``, a ``data:``
        address of the image to change.

    Returns
    -------
    ImageRequest

    Raises
    ------
    OwnKeyImageError
        If a field is missing, unknown, too long or not what it should be.
    """
    try:
        raw = json.loads(body)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise OwnKeyImageError("The request is not JSON.") from None
    if not isinstance(raw, dict) or set(raw) - {"model", "prompt", "image"}:
        raise OwnKeyImageError("The request has a field that is not known here.")
    model, prompt, image = raw.get("model"), raw.get("prompt"), raw.get("image")
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
        raise OwnKeyImageError("The model's name is missing or not a name.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise OwnKeyImageError("Describe the image first.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise OwnKeyImageError(
            f"The description is longer than {MAX_PROMPT_CHARS:,} characters."
        )
    if image is None:
        return ImageRequest(model, prompt.strip())
    found = (
        _DATA_URL.fullmatch(image)
        if isinstance(image, str) and len(image) <= MAX_SOURCE_CHARS
        else None
    )
    source = _decoded(found.group(1)) if found else b""
    if image_type(source) is None:
        raise OwnKeyImageError(
            "The image to change is too large, or not a PNG, JPEG or WebP image."
        )
    return ImageRequest(model, prompt.strip(), source)


def _decoded(text: str) -> bytes:
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return b""


def image_request(
    endpoint: ModelEndpoint, asked: ImageRequest
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """
    Return how the provider is asked for the image.

    Parameters
    ----------
    endpoint : ModelEndpoint
        From :func:`._own_key.own_endpoint`.
    asked : ImageRequest
        What the reader wants.

    Returns
    -------
    tuple of (str, dict, dict)
        Address, headers and JSON body.

    Raises
    ------
    OwnKeyImageError
        If this provider makes no images here.
    """
    interface = IMAGE_PROVIDERS.get(endpoint.provider)
    if interface is None:
        raise OwnKeyImageError(
            f"Images are not possible with {endpoint.label} here. Choose another "
            "provider."
        )
    return interface.ask(interface.url, endpoint, asked)


def image_from(provider: str, answer: Any) -> tuple[bytes, str] | None:
    """
    Return the image of a provider's answer.

    Parameters
    ----------
    provider : str
        A key of :data:`IMAGE_PROVIDERS`.
    answer : object
        The decoded JSON.

    Returns
    -------
    tuple of (bytes, str) or None
        The image and its media type; None when the answer has none, which is
        how a model declines.

    Raises
    ------
    ValueError
        If there is something in the image's place that is not a PNG, JPEG or
        WebP image, or it is too large.
    TypeError
        If the answer has another shape.
    """
    try:
        encoded = IMAGE_PROVIDERS[provider].read(answer)
    except (AttributeError, IndexError, KeyError) as exc:
        raise TypeError("not an answer of this interface") from exc
    if encoded is None:
        return None
    if not isinstance(encoded, str) or len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ValueError("the image is too large or not text")
    data = _decoded(encoded)
    kind = image_type(data)
    if kind is None:
        raise ValueError("not a PNG, JPEG or WebP image")
    return data, kind


def image_refusal(status: int, body: bytes = b"") -> Refusal:
    """
    Classify a refusal of an image, in the reader's terms.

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
    Google answers "429, try again" to a key without billing, whose limit for
    images is zero. Waiting never helps there, so it has its own code.

    Examples
    --------
    >>> image_refusal(429, b"Quota exceeded ... limit: 0, model: x").code
    'OWN_KEY_NO_IMAGE_QUOTA'
    >>> image_refusal(429).code
    'UPSTREAM_RATE_LIMITED'
    >>> image_refusal(400, b'{"error": {"code": "moderation_blocked"}}').code
    'OWN_KEY_NO_IMAGE'
    """
    marks = body.lower()
    if status == 429 and re.search(rb"limit: 0\b", marks):  # noqa: PLR2004
        return Refusal("OWN_KEY_NO_IMAGE_QUOTA")
    if status == 400 and b"moderation" in marks:  # noqa: PLR2004
        return Refusal("OWN_KEY_NO_IMAGE")
    return own_refusal(status, body)


def image_models_url(provider: str) -> str | None:
    """
    Return the address of a list with image models only, if there is one.

    Parameters
    ----------
    provider : str
        A provider's id.

    Returns
    -------
    str or None
        None: the provider's general list has them.
    """
    interface = IMAGE_PROVIDERS.get(provider)
    return interface.models_url if interface else None


def image_models(answer: Any) -> list[str]:
    """
    Return the names in a provider's list, likely image models first.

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

    Examples
    --------
    >>> image_models({"data": [{"id": "gpt-x"}, {"id": "models/nano-banana"}]})
    ['nano-banana', 'gpt-x']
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
    return sorted(names, key=lambda name: not _LIKELY.search(name))[:MAX_LISTED]
