# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Speech with a reader's own key: what is sent, what comes back, what does not."""

from __future__ import annotations

import base64
import json

import pytest

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils import _own_key_speech as oks
from ....._hf_spaces_proxy._space._utils._own_key import PROVIDERS
from .test__own_key import KEY, own, proxy  # noqa: F401

WAV = b"RIFF\x00\x00\x00\x00WAVEfmt samples"
MP3 = b"\xff\xfb\x90\x00frames"
TAGGED = b"ID3\x04\x00frames"
PAGE = b"<html><script>alert(1)</script>"


def answer_with(provider, data):
    if provider == "openrouter":
        return {"content": data}
    part = {"type": "audio", "data": base64.b64encode(data).decode()}
    return {"json": {"steps": [{"type": "model_output", "content": [part]}]}}


def ask(client, provider="gemini", headers=None, **body):
    body = {"model": "some-tts", "text": "Hello there.", **body}
    return client.post(
        "/v1/own-key/speech", headers=headers or own(provider), json=body
    )


def test_every_speech_provider_is_one_that_takes_a_key():
    # OpenAI switches its speech interface off on 2027-01-06.
    assert set(oks.SPEECH.providers) == {"gemini", "openrouter"}
    for name, interface in oks.SPEECH.providers.items():
        host = PROVIDERS[name].url.split("/")[2]
        for url in filter(None, (interface.url, interface.models_url)):
            assert url.split("/")[:3] == ["https:", "", host]


@pytest.mark.parametrize("provider", list(oks.SPEECH.providers))
@pytest.mark.parametrize(
    ("data", "kind"), [(WAV, "audio/wav"), (MP3, "audio/mpeg"), (TAGGED, "audio/mpeg")]
)
def test_speech_comes_back_as_what_it_is(proxy, provider, data, kind):  # noqa: F811
    client, sent, reply = proxy
    reply.update(answer_with(provider, data))
    got = ask(client, provider)
    assert (got.status_code, got.content) == (200, data)
    assert got.headers["content-type"] == kind
    assert got.headers["x-content-type-options"] == "nosniff"
    assert got.headers["cache-control"] == "no-store"
    assert KEY in " ".join(sent[0].headers.values())


def test_what_google_is_asked(proxy):  # noqa: F811
    client, sent, reply = proxy
    reply.update(answer_with("gemini", WAV))
    ask(client)
    ask(client, voice="Puck")
    said = [json.loads(request.content) for request in sent]
    assert said[0] == {
        "model": "some-tts",
        "input": [
            {
                "type": "user_input",
                "content": [{"type": "text", "text": "Hello there."}],
            }
        ],
        "response_format": {"type": "audio"},
        "store": False,
        "generation_config": {"speech_config": [{"voice": "Kore"}]},
    }
    assert said[1]["generation_config"]["speech_config"] == [{"voice": "Puck"}]


def test_what_openrouter_is_asked(proxy):  # noqa: F811
    client, sent, reply = proxy
    reply.update(answer_with("openrouter", MP3))
    ask(client, "openrouter")
    ask(client, "openrouter", voice="en-US-Chirp3:Kore")
    said = [json.loads(request.content) for request in sent]
    # Raw samples are the default there, and no file that a browser plays.
    plain = {"model": "some-tts", "input": "Hello there.", "response_format": "mp3"}
    assert said == [plain, {**plain, "voice": "en-US-Chirp3:Kore"}]
    assert str(sent[0].url) == "https://openrouter.ai/api/v1/audio/speech"


@pytest.mark.parametrize(
    "body",
    [
        {"text": " "},
        {"text": None},
        {"text": "x" * (oks.MAX_TEXT_CHARS + 1)},
        {"text": "\u8a9e" * 1334},
        {"model": "bad model"},
        {"speed": 2},
        {"voice": "<b>"},
        {"voice": "x" * 101},
        {"voice": ["Kore"]},
        {"voice": 7},
    ],
)
def test_a_wrong_request_reaches_nobody(proxy, body):  # noqa: F811
    client, sent, _reply = proxy
    got = ask(client, **body)
    assert (got.status_code, sent) == (400, [])
    assert got.json()["code"] == "OWN_KEY_MEDIA_REQUEST" and got.json()["message"]


def test_the_longest_texts_go_through(proxy):  # noqa: F811
    client, _sent, reply = proxy
    reply.update(answer_with("gemini", WAV))
    for text in ("\u00e9" * oks.MAX_TEXT_CHARS, "\u8a9e" * 1333):
        assert ask(client, text=text).status_code == 200


def test_a_provider_that_ends_its_speech_is_not_asked(proxy):  # noqa: F811
    client, sent, _reply = proxy
    got = ask(client, "openai")
    assert (got.status_code, sent) == (400, [])
    assert "OpenAI" in got.json()["message"]


@pytest.mark.parametrize("provider", list(oks.SPEECH.providers))
@pytest.mark.parametrize("data", [PAGE, b"\x00\x01" * 50, b"\xff\xfe<\x00"])
def test_what_is_no_audio_is_never_passed_on(proxy, provider, data):  # noqa: F811
    client, _sent, reply = proxy
    reply.update(answer_with(provider, data))
    got = ask(client, provider)
    assert (got.status_code, got.json()["code"]) == (502, "OWN_KEY_MEDIA_UNREADABLE")


def test_an_empty_answer_is_no_file(proxy):  # noqa: F811
    client, _sent, reply = proxy
    reply.update(answer_with("openrouter", b""))
    got = ask(client, "openrouter")
    assert (got.status_code, got.json()["code"]) == (422, "OWN_KEY_NO_MEDIA")


def test_the_rules_of_an_own_key_hold(proxy, monkeypatch, caplog):  # noqa: F811
    client, sent, reply = proxy
    assert ask(client, headers=own(origin="")).status_code == 403
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", False)
    assert ask(client).status_code == 403
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", True)
    assert sent == []
    reply.update(status=401, json={"error": f"wrong key {KEY}"})
    assert KEY not in ask(client, text="secret plan").text
    assert KEY not in caplog.text and "secret plan" not in caplog.text
    monkeypatch.setattr(app, "CHAT_RATE_LIMIT_PER_HOUR", 1)
    assert 429 in {ask(client).status_code for _ in range(2)}


def test_the_list_of_voices(proxy):  # noqa: F811
    client, sent, reply = proxy

    def row(name, values):
        voice = {"type": "enum", "values": values}
        output = {"supported_parameters": {"voice": voice}}
        return {"id": name, "output_modalities": [output]}

    reply["json"] = {
        "data": [
            {"id": "some-chat"},
            row("lab/one-tts", ["alloy", "<b>", 7]),
            row("lab/two-tts", None),
            {"id": "lab/three-tts", "output_modalities": ["speech"]},
        ]
    }
    url = "/v1/own-key/models?answers=speech"
    got = client.get(url, headers=own("openrouter")).json()
    assert got["voices"] == {"lab/one-tts": ["alloy"]}
    assert got["models"][-1] == "some-chat"  # likely ones first
    assert str(sent[-1].url) == "https://openrouter.ai/api/v1/audio/speech/models"
    got = client.get(url, headers=own("gemini")).json()
    assert got["voices"]["*"][0] == "Kore" and len(got["voices"]["*"]) == 30
    plain = client.get("/v1/own-key/models", headers=own("gemini")).json()
    assert "voices" not in plain
