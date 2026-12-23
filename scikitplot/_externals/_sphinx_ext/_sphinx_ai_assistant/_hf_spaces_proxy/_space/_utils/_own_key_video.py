# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Video with a reader's own key: a job at the provider, fetched when it is done.

Making a video takes minutes, which is longer than a connection lives and
longer than a reader stays on a page. So the first request returns the name of
the job, and the browser asks for it until the file is there.

Notes
-----
**User note** -- A description goes in, optionally with an image that the video
begins with. One MP4 or WebM comes back. The name of a job opens nothing without
the key it was made with.

**Developer note** -- Nothing about a job is kept here, so a restart of the proxy
loses none. Google must store a request that runs in the background; the browser
has it deleted there as soon as it has the file.

**Developer note** -- OpenAI is not here: its video interface ended on
2026-09-24. Google's Veo models have another interface than Gemini Omni; Google
names Omni as the one to use.

References
----------
.. [1] https://ai.google.dev/gemini-api/docs/omni
.. [2] https://ai.google.dev/gemini-api/docs/background-execution
.. [3] https://openrouter.ai/docs/api/reference/videos
.. [4] https://developers.openai.com/api/docs/deprecations
"""

from __future__ import annotations

import ipaddress
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ._own_key_image import (
    MAX_SOURCE_CHARS,
    ImageRequest,
    data_url,
    google_content,
    parse_image_request,
)
from ._own_key_media import (
    INTERACTIONS_URL,
    Interface,
    MediaMaker,
    interactions_file,
    interactions_request,
)

if TYPE_CHECKING:
    from ._model_endpoints import ModelEndpoint

__all__ = [
    "JOB_ID",
    "MAX_VIDEO_ANSWER_BYTES",
    "VIDEOS",
    "JobInterface",
    "job_name",
    "job_state",
    "storage_url",
    "video_type",
]

#: Largest video passed on: a minute of 1080p. The answer for it is a third
#: longer, because Google sends Base64.
MAX_VIDEO_BYTES = 64 * 1024 * 1024
MAX_VIDEO_ANSWER_BYTES = 88 * 1024 * 1024

#: Names of jobs become part of an address, so no dot in front and no slash.
JOB_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.:=~-]{0,511}")

_RUNNING = frozenset({"pending", "queued", "in_progress"})
_FAILED = frozenset({"failed", "cancelled", "expired"})


@dataclass(frozen=True)
class JobInterface(Interface):
    """
    How one provider makes a file as a job.

    ``url`` starts one, ``url/<job>`` tells how it goes, and ``read`` gets the
    answer that has the file.

    Parameters
    ----------
    content_path : str
        Where the file is, behind ``url/<job>``; empty when the answer about the
        job has it.
    removable : bool
        Whether ``POST url/<job>/cancel`` and ``DELETE url/<job>`` exist.
    """

    content_path: str = ""
    removable: bool = False


def video_type(data: bytes) -> str | None:
    r"""
    Return the media type of a video, read from its first bytes.

    Parameters
    ----------
    data : bytes
        The file, or its first 12 bytes.

    Returns
    -------
    str or None
        None for anything but MP4 and WebM.

    Examples
    --------
    >>> video_type(b"\x00\x00\x00\x20ftypisom"), video_type(b"\x1a\x45\xdf\xa3")
    ('video/mp4', 'video/webm')
    >>> video_type(b"<html>") is None
    True
    """
    if data[4:8] == b"ftyp":
        return "video/mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    return None


def job_name(answer: bytes) -> str:
    """
    Return the name of the job that a provider started.

    Parameters
    ----------
    answer : bytes
        Its JSON.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If there is none that can be used.

    Examples
    --------
    >>> job_name(b'{"id": "job-1", "status": "pending"}')
    'job-1'
    """
    found = json.loads(answer)
    name = found.get("id") if isinstance(found, dict) else None
    if not isinstance(name, str) or not JOB_ID.fullmatch(name):
        raise ValueError("no name of a job")
    return name


def job_state(answer: bytes) -> str:
    """
    Return how a job goes.

    Parameters
    ----------
    answer : bytes
        The provider's JSON about it.

    Returns
    -------
    str
        ``"running"``, ``"failed"``, or ``"done"``. An unknown state is
        ``"done"``: if the file is there it counts, and if not, that shows.

    Raises
    ------
    ValueError
        If this is not JSON.
    TypeError
        If it is no answer about a job.

    Examples
    --------
    >>> job_state(b'{"status": "pending"}'), job_state(b'{"status": "expired"}')
    ('running', 'failed')
    """
    found = json.loads(answer)
    status = found.get("status") if isinstance(found, dict) else None
    if not isinstance(status, str):
        raise TypeError("no state of a job")
    if status in _RUNNING:
        return "running"
    return "failed" if status in _FAILED else "done"


def storage_url(value: str | None) -> str | None:
    """
    Return where a provider keeps the file, if the proxy may go there.

    Parameters
    ----------
    value : str or None
        The ``Location`` of its redirect.

    Returns
    -------
    str or None
        None unless it is HTTPS on a public name: never an IP address, this
        computer or a name of an internal network.

    Examples
    --------
    >>> storage_url("https://files.example.com/v.mp4?sig=1")
    'https://files.example.com/v.mp4?sig=1'
    >>> storage_url("https://169.254.169.254/latest") is None
    True
    """
    try:
        parts = urlsplit(value or "")
        host, port = (parts.hostname or "").rstrip("."), parts.port
    except ValueError:
        return None
    if parts.scheme != "https" or port not in {None, 443} or parts.username:
        return None
    if "." not in host or host.endswith((".local", ".internal", ".localhost")):
        return None
    try:
        ipaddress.ip_address(host)
    except ValueError:
        # A last part without a letter is an IP address in another notation.
        return value if re.search(r"[a-z]", host.rsplit(".", 1)[1]) else None
    return None


def _ask_google(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    # Only a stored request can run in the background.
    return interactions_request(
        url,
        endpoint,
        asked.model,
        google_content(asked),
        "video",
        background=True,
        store=True,
    )


def _ask_openrouter(url: str, endpoint: ModelEndpoint, asked: ImageRequest):
    body: dict[str, Any] = {"model": asked.model, "prompt": asked.prompt}
    if asked.source:
        body["frame_images"] = [
            {
                "type": "image_url",
                "frame_type": "first_frame",
                "image_url": {"url": data_url(asked.source)},
            }
        ]
    return url, {"Authorization": f"Bearer {endpoint.token}"}, body


#: Everything the proxy needs to make videos.
VIDEOS = MediaMaker(
    name="Videos",
    providers={
        "gemini": JobInterface(
            INTERACTIONS_URL,
            _ask_google,
            lambda answer: interactions_file(answer, "video"),
            removable=True,
        ),
        "openrouter": JobInterface(
            "https://openrouter.ai/api/v1/videos",
            _ask_openrouter,
            lambda answer: answer or None,
            models_url="https://openrouter.ai/api/v1/videos/models",
            content_path="/content",
        ),
    },
    parse=parse_image_request,
    type_of=video_type,
    likely=re.compile(r"omni|video", re.IGNORECASE),
    max_request_bytes=MAX_SOURCE_CHARS + 128 * 1024,
    max_file_bytes=MAX_VIDEO_BYTES,
)
