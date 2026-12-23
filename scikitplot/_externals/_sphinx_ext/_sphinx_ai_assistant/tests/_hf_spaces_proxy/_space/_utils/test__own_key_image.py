# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Images with a reader's own key: what is sent, what comes back, what does not."""

from __future__ import annotations

import base64
import json
import logging

import httpx
import pytest

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils import _own_key_image as oki
from ....._hf_spaces_proxy._space._utils._own_key import PROVIDERS
from .test__own_key import KEY, own, proxy  # noqa: F401

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"
JPEG = b"\xff\xd8\xff" + b"pixels"
WEBP = b"RIFF\x00\x00\x00\x00WEBPpixels"
SVG = b"<svg onload='alert(1)'/>"


def b64(data):
    return base64.b64encode(data).decode()


def answer_with(provider, data):
    if provider != "gemini":
        return {"data": [{"b64_json": b64(data), "media_type": "image/svg+xml"}]}
    return {
        "status": "completed",
        "steps": [
            {"type": "thought", "content": [{"type": "image", "data": b64(SVG)}]},
            {
                "type": "model_output",
                "content": [
                    {"type": "text", "text": "Here it is."},
                    {"type": "image", "mime_type": "text/html", "data": b64(data)},
                ],
            },
        ],
    }


def ask(client, provider="gemini", headers=None, **body):
    body = {"model": "some-image", "prompt": "A red fox", **body}
    return client.post(
        "/v1/own-key/image", headers=headers or own(provider), json=body
    )


def test_every_image_provider_is_one_that_takes_a_key():
    assert set(oki.IMAGES.providers) <= set(PROVIDERS)
    for name, interface in oki.IMAGES.providers.items():
        # The key goes to the host it goes to for chat, and to no other.
        host = PROVIDERS[name].url.split("/")[2]
        for url in filter(None, (interface.url, interface.models_url)):
            assert url.split("/")[:3] == ["https:", "", host]


@pytest.mark.parametrize("provider", list(oki.IMAGES.providers))
@pytest.mark.parametrize(
    ("data", "kind"), [(PNG, "image/png"), (JPEG, "image/jpeg"), (WEBP, "image/webp")]
)
def test_an_image_comes_back_as_what_it_is(proxy, provider, data, kind):  # noqa: F811
    client, sent, reply = proxy
    reply["json"] = answer_with(provider, data)
    got = ask(client, provider)
    assert (got.status_code, got.content) == (200, data)
    assert got.headers["content-type"] == kind
    assert got.headers["x-content-type-options"] == "nosniff"
    assert got.headers["cache-control"] == "no-store"
    assert KEY in " ".join(sent[0].headers.values())
    assert "x-model-key" not in sent[0].headers


def test_google_is_asked_to_keep_nothing(proxy):  # noqa: F811
    client, sent, reply = proxy
    reply["json"] = answer_with("gemini", PNG)
    ask(client)
    assert sent[0].headers["x-goog-api-key"] == KEY
    assert "authorization" not in sent[0].headers
    assert json.loads(sent[0].content) == {
        "model": "some-image",
        "input": "A red fox",
        "response_format": {"type": "image"},
        "store": False,
    }


def test_an_image_can_be_changed(proxy):  # noqa: F811
    client, sent, reply = proxy
    source = f"data:image/webp;base64,{b64(PNG)}"  # the type is read, not believed
    right = f"data:image/png;base64,{b64(PNG)}"
    bodies = {}
    for provider in oki.IMAGES.providers:
        reply["json"] = answer_with(provider, JPEG)
        assert ask(client, provider, image=source).status_code == 200
        bodies[provider] = (str(sent[-1].url), json.loads(sent[-1].content))
    assert bodies["gemini"][1]["input"][1] == {
        "type": "image",
        "mime_type": "image/png",
        "data": b64(PNG),
    }
    assert bodies["openai"][0].endswith("/v1/images/edits")
    assert bodies["openai"][1]["images"] == [{"image_url": right}]
    assert bodies["openrouter"][1]["input_references"] == [
        {"type": "image_url", "image_url": {"url": right}}
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": "  "},
        {"prompt": 7},
        {"prompt": "x" * (oki.MAX_PROMPT_CHARS + 1)},
        {"model": "bad model"},
        {"model": None},
        {"size": "1x1"},
        {"image": "https://evil.example.org/a.png"},
        {"image": f"data:image/svg+xml;base64,{b64(SVG)}"},
        {"image": f"data:image/png;base64,{b64(SVG)}"},
        {"image": "data:image/png;base64,===="},
        {"image": 7},
    ],
)
def test_a_wrong_request_reaches_nobody(proxy, body):  # noqa: F811
    client, sent, _reply = proxy
    got = ask(client, **body)
    assert (got.status_code, sent) == (400, [])
    assert got.json()["code"] == "OWN_KEY_MEDIA_REQUEST" and got.json()["message"]


def test_a_provider_without_images_says_so(proxy):  # noqa: F811
    client, sent, _reply = proxy
    got = ask(client, "anthropic")
    assert (got.status_code, sent) == (400, [])
    assert "Claude" in got.json()["message"]


@pytest.mark.parametrize("provider", list(oki.IMAGES.providers))
def test_an_svg_or_an_address_is_never_passed_on(proxy, provider):  # noqa: F811
    client, sent, reply = proxy
    reply["json"] = answer_with(provider, SVG)
    got = ask(client, provider)
    assert (got.status_code, got.json()["code"]) == (502, "OWN_KEY_MEDIA_UNREADABLE")
    reply["json"] = {"data": [{"url": "http://169.254.169.254/"}]}
    assert ask(client, provider).status_code in {422, 502}
    assert len(sent) == 2


def test_a_model_that_declines_is_no_error_of_the_provider(proxy):  # noqa: F811
    client, _sent, reply = proxy
    said = [{"type": "model_output", "content": [{"type": "text", "text": "No."}]}]
    reply["json"] = {"status": "completed", "steps": said}
    got = ask(client)
    assert (got.status_code, got.json()["code"]) == (422, "OWN_KEY_NO_MEDIA")


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (429, {"error": {"message": "... limit: 0, model: x"}}, "OWN_KEY_NO_MEDIA_QUOTA"),
        (429, {"error": {"message": "... limit: 05"}}, "UPSTREAM_RATE_LIMITED"),
        (429, {"error": {"message": "slow down"}}, "UPSTREAM_RATE_LIMITED"),
        (400, {"error": {"code": "moderation_blocked"}}, "OWN_KEY_NO_MEDIA"),
        (401, {}, "OWN_KEY_REJECTED"),
        (402, {}, "OWN_KEY_OUT_OF_CREDIT"),
        (404, {}, "OWN_KEY_MODEL_NOT_AVAILABLE"),
        (500, {}, "UPSTREAM_SERVICE_ERROR"),
        (302, {}, "UPSTREAM_REQUEST_REJECTED"),
    ],
)
def test_a_refusal_is_said_in_the_readers_terms(proxy, status, body, code):  # noqa: F811
    client, sent, reply = proxy
    reply.update(status=status, json=body)
    got = ask(client)
    assert (got.status_code, got.json()["code"]) == (502, code)
    assert got.json()["message"]
    assert len(sent) == 1  # never asked twice: it may be billed


def test_a_slow_provider_is_a_warning_about_the_bill(proxy, monkeypatch):  # noqa: F811
    client, _sent, _reply = proxy

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    monkeypatch.setattr(
        app, "_http_client", httpx.AsyncClient(transport=httpx.MockTransport(slow))
    )
    got = ask(client)
    assert (got.status_code, got.json()["code"]) == (504, "OWN_KEY_MEDIA_TIMEOUT")
    assert "billed" in got.json()["message"]


def test_the_rules_of_an_own_key_hold(proxy, monkeypatch, caplog):  # noqa: F811
    client, sent, reply = proxy
    assert ask(client, headers=own(origin="")).status_code == 403
    assert ask(client, headers=own(key="short")).status_code == 400
    assert ask(client, headers={"Origin": own()["Origin"]}).status_code == 400
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", False)
    assert ask(client).status_code == 403
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", True)
    assert sent == []
    reply.update(status=401, json={"error": f"wrong key {KEY}"})
    with caplog.at_level(logging.DEBUG):
        assert KEY not in ask(client, prompt="secret plan").text
    assert KEY not in caplog.text and "secret plan" not in caplog.text


def test_an_image_counts_as_a_request(proxy, monkeypatch):  # noqa: F811
    client, _sent, reply = proxy
    monkeypatch.setattr(app, "CHAT_RATE_LIMIT_PER_HOUR", 1)
    reply["json"] = answer_with("gemini", PNG)
    assert [ask(client).status_code for _ in range(2)] == [200, 429]


def test_the_list_of_image_models(proxy):  # noqa: F811
    client, sent, reply = proxy
    reply["json"] = {
        "data": [
            {"id": "models/gemini-x"},
            {"id": "models/gemini-nano-banana-2"},
            {"id": "flux-1", "architecture": {"output_modalities": ["image"]}},
            {"id": "<b>"},
        ]
    }
    url = "/v1/own-key/models?answers=image"
    got = client.get(url, headers=own("openrouter")).json()["models"]
    assert got == ["gemini-nano-banana-2", "flux-1", "gemini-x"]
    assert str(sent[-1].url) == "https://openrouter.ai/api/v1/images/models"
    client.get(url, headers=own("gemini"))
    assert str(sent[-1].url).endswith("/v1beta/openai/models")


def test_readers_learn_who_makes_images(proxy):  # noqa: F811
    client, _sent, _reply = proxy
    said = client.get("/health").json()["capabilities"]["own_key"]
    assert said["image_endpoint"] == "/v1/own-key/image"
    answers = {row["id"]: row["answers"] for row in said["providers"]}
    assert answers["gemini"] == ["text", "image", "speech", "video"]
    assert answers["openai"] == ["text", "image"]
    assert answers["anthropic"] == ["text"]
