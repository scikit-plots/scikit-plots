# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Speech with a reader's own key: a text goes in, an audio file comes back.

Notes
-----
**User note** -- The voice is made by an AI. The text is spoken as it is.

**Developer note** -- OpenAI is not here on purpose: it switches off every model
of its speech interface on 2027-01-06, and names a replacement that does not
have this interface.

References
----------
.. [1] https://ai.google.dev/gemini-api/docs/speech-generation
.. [2] https://openrouter.ai/docs/api/api-reference/tts/create-speech
.. [3] https://developers.openai.com/api/docs/deprecations
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._own_key_media import (
    INTERACTIONS_URL,
    Interface,
    MediaMaker,
    OwnKeyMediaError,
    interactions_file,
    interactions_request,
    request_fields,
)

if TYPE_CHECKING:
    from ._model_endpoints import ModelEndpoint

__all__ = ["SPEECH", "SpeechRequest", "parse_speech_request", "speech_type"]

#: Longest text: some five minutes. Google answers with WAV, of which five
#: minutes are 14 MB. A longer one would be made, billed and then be too large.
MAX_TEXT_CHARS = 4_000
#: A Chinese, Japanese or Korean character takes about as long to say as three
#: letters.
WIDE_CHAR_LENGTH = 3
MAX_VOICES = 200

_VOICE = re.compile(r"[\w][\w .:/-]{0,99}")

#: Google's prebuilt voices. Its list of models does not name them.
GOOGLE_VOICES = (
    *("Kore", "Puck", "Zephyr", "Charon", "Fenrir", "Leda", "Orus", "Aoede"),
    *("Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba"),
    *("Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar"),
    *("Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi"),
    *("Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat"),
)


@dataclass(frozen=True)
class SpeechRequest:
    """
    What a reader asks for.

    Parameters
    ----------
    model : str
        The provider's name of the model.
    text : str
        What is said.
    voice : str
        The provider's name of the voice; empty for its first one.
    """

    model: str
    text: str
    voice: str = ""


def speech_type(data: bytes) -> str | None:
    """
    Return the media type of an audio file, read from its first bytes.

    Parameters
    ----------
    data : bytes
        The file, or its first 12 bytes.

    Returns
    -------
    str or None
        None for anything but WAV and MP3. Raw samples are not a file.

    Examples
    --------
    >>> speech_type(b"RIFF....WAVEfmt "), speech_type(b"ID3..........")
    ('audio/wav', 'audio/mpeg')
    >>> speech_type(b"<html>") is None
    True
    """
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    # A tag, or the first frame: eleven bits that are set, then layer III.
    if data[:3] == b"ID3" or (
        len(data) > 1 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2  # noqa: PLR2004
    ):
        return "audio/mpeg"
    return None


def parse_speech_request(body: bytes) -> SpeechRequest:
    """
    Read a reader's request.

    Parameters
    ----------
    body : bytes
        JSON with ``model``, ``text`` and optionally ``voice``.

    Returns
    -------
    SpeechRequest

    Raises
    ------
    OwnKeyMediaError
        If a field is missing, unknown, too long or not what it should be.
    """
    model, text, raw = request_fields(
        body, "text", MAX_TEXT_CHARS, frozenset({"voice"})
    )
    wide = sum(unicodedata.east_asian_width(char) in "WF" for char in text)
    if len(text) + (WIDE_CHAR_LENGTH - 1) * wide > MAX_TEXT_CHARS:
        raise OwnKeyMediaError(
            f"The text takes too long to say. The limit is {MAX_TEXT_CHARS:,} letters, "
            f"or {MAX_TEXT_CHARS // WIDE_CHAR_LENGTH:,} Chinese, Japanese or Korean "
            "characters."
        )
    voice = raw.get("voice") or ""
    if voice and (not isinstance(voice, str) or not _VOICE.fullmatch(voice)):
        raise OwnKeyMediaError("This is not the name of a voice.")
    return SpeechRequest(model, text, voice)


def _ask_google(url: str, endpoint: ModelEndpoint, asked: SpeechRequest):
    return interactions_request(
        url,
        endpoint,
        asked.model,
        [{"type": "user_input", "content": [{"type": "text", "text": asked.text}]}],
        "audio",
        generation_config={
            "speech_config": [{"voice": asked.voice or GOOGLE_VOICES[0]}]
        },
    )


def _ask_openrouter(url: str, endpoint: ModelEndpoint, asked: SpeechRequest):
    body = {"model": asked.model, "input": asked.text, "response_format": "mp3"}
    if asked.voice:
        body["voice"] = asked.voice
    return url, {"Authorization": f"Bearer {endpoint.token}"}, body


def _voices(provider: str, answer: Any) -> dict[str, list[str]]:
    """Return the voices of each model; ``*`` stands for every model."""
    if provider == "gemini":
        return {"*": list(GOOGLE_VOICES)}
    found: dict[str, list[str]] = {}
    for row in answer["data"]:
        for output in (
            row.get("output_modalities") or () if isinstance(row, dict) else ()
        ):
            parameters = (
                output.get("supported_parameters") if isinstance(output, dict) else None
            )
            voice = parameters.get("voice") if isinstance(parameters, dict) else None
            values = voice.get("values") if isinstance(voice, dict) else None
            if isinstance(values, list) and isinstance(row.get("id"), str):
                found[row["id"]] = [
                    v for v in values if isinstance(v, str) and _VOICE.fullmatch(v)
                ][:MAX_VOICES]
    return found


#: Everything the proxy needs to make speech.
SPEECH = MediaMaker(
    name="Audio files",
    providers={
        "gemini": Interface(
            INTERACTIONS_URL,
            _ask_google,
            lambda answer: interactions_file(answer, "audio"),
        ),
        "openrouter": Interface(
            "https://openrouter.ai/api/v1/audio/speech",
            _ask_openrouter,
            lambda answer: answer or None,
            models_url="https://openrouter.ai/api/v1/audio/speech/models",
        ),
    },
    parse=parse_speech_request,
    type_of=speech_type,
    likely=re.compile(r"tts|speech|voice", re.IGNORECASE),
    max_request_bytes=64 * 1024,
    voices=_voices,
)
