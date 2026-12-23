# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Images with a reader's own key.

Notes
-----
**User note** -- A description goes in, optionally with an image to change. One
PNG, JPEG or WebP comes back.

**Developer note** -- An SVG is refused: it can hold scripts.

References
----------
.. [1] https://ai.google.dev/gemini-api/docs/image-generation
.. [2] https://ai.google.dev/gemini-api/docs/migrate-to-interactions
.. [3] https://developers.openai.com/api/reference/resources/images
.. [4] https://openrouter.ai/docs/api/api-reference/images/generate-an-image
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._own_key_media import (
    INTERACTIONS_URL,
    Interface,
    MediaMaker,
    OwnKeyMediaError,
    decoded,
    interactions_file,
    interactions_request,
    request_fields,
)

if TYPE_CHECKING:
    from ._model_endpoints import ModelEndpoint

__all__ = [
    "IMAGES",
    "MAX_SOURCE_CHARS",
    "ImageRequest",
    "data_url",
    "google_content",
    "image_type",
    "parse_image_request",
]

#: Longest description; the shortest limit of the providers is 32,000.
MAX_PROMPT_CHARS = 12_000
#: Longest image to change, as Base64. OpenAI takes 20,971,520 characters with
#: the ``data:`` prefix.
MAX_SOURCE_CHARS = 20_000_000

_DATA_URL = re.compile(r"data:image/(?:png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})")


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


def parse_image_request(body: bytes) -> ImageRequest:
    """
    Read a reader's request.

    Parameters
    ----------
    body : bytes
        JSON with ``model``, ``prompt`` and optionally ``image``, a ``data:``
        address of the image to change, or to begin a video with.

    Returns
    -------
    ImageRequest

    Raises
    ------
    OwnKeyMediaError
        If a field is missing, unknown, too long or not what it should be.
    """
    model, prompt, raw = request_fields(
        body, "prompt", MAX_PROMPT_CHARS, frozenset({"image"})
    )
    image = raw.get("image")
    if image is None:
        return ImageRequest(model, prompt)
    found = (
        _DATA_URL.fullmatch(image)
        if isinstance(image, str) and len(image) <= MAX_SOURCE_CHARS
        else None
    )
    source = decoded(found.group(1)) if found else b""
    if image_type(source) is None:
        raise OwnKeyMediaError(
            "The image is too large, or not a PNG, JPEG or WebP image."
        )
    return ImageRequest(model, prompt, source)


def data_url(data: bytes) -> str:
    """
    Return an image as a ``data:`` address.

    Parameters
    ----------
    data : bytes
        PNG, JPEG or WebP.

    Returns
    -------
    str
    """
    return f"data:{image_type(data)};base64,{base64.b64encode(data).decode('ascii')}"


def google_content(asked: ImageRequest) -> Any:
    """
    Return the words, and the image if there is one, as Google takes them.

    Parameters
    ----------
    asked : ImageRequest
        What the reader wants.

    Returns
    -------
    str or list
    """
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
    return content


def _ask_google(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    return interactions_request(
        url, endpoint, asked.model, google_content(asked), "image"
    )


def _ask_openai(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    body: dict[str, Any] = {"model": asked.model, "prompt": asked.prompt, "n": 1}
    if asked.source:
        url = url.replace("/images/generations", "/images/edits")
        body["images"] = [{"image_url": data_url(asked.source)}]
    return url, {"Authorization": f"Bearer {endpoint.token}"}, body


def _ask_openrouter(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    body: dict[str, Any] = {"model": asked.model, "prompt": asked.prompt, "n": 1}
    if asked.source:
        body["input_references"] = [
            {"type": "image_url", "image_url": {"url": data_url(asked.source)}}
        ]
    return url, {"Authorization": f"Bearer {endpoint.token}"}, body


def _read_images(answer: bytes) -> Any:
    rows = json.loads(answer)["data"]
    return rows[0].get("b64_json") if rows else None


#: Everything the proxy needs to make images.
IMAGES = MediaMaker(
    name="Images",
    providers={
        "gemini": Interface(
            INTERACTIONS_URL,
            _ask_google,
            lambda answer: interactions_file(answer, "image"),
        ),
        "openai": Interface(
            "https://api.openai.com/v1/images/generations", _ask_openai, _read_images
        ),
        "openrouter": Interface(
            "https://openrouter.ai/api/v1/images",
            _ask_openrouter,
            _read_images,
            # The general list leaves out models that make nothing but images.
            models_url="https://openrouter.ai/api/v1/images/models",
        ),
    },
    parse=parse_image_request,
    type_of=image_type,
    likely=re.compile(r"image|banana|imagen|flux|dall-e|seedream", re.IGNORECASE),
    max_request_bytes=MAX_SOURCE_CHARS + 128 * 1024,
)
