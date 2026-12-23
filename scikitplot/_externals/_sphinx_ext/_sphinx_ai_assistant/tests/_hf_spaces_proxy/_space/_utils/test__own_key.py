# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""A reader's own key: where it goes, what it may do and who never sees it."""

from __future__ import annotations

import json
import logging
from urllib.parse import urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils import _own_key as ok
from ....._hf_spaces_proxy._space._utils._availability import RefusalBoard
from ....._hf_spaces_proxy._space._utils._paid_access import (
    PaidAccessGate,
    PaidAccessSettings,
)

SITE = "https://scikit-plots.github.io"
KEY = "test-key-of-a-reader-0123456789"


@pytest.fixture
def proxy(monkeypatch):
    """The proxy in standby, with a provider that records what it gets."""
    sent, reply = (
        [],
        {"status": 200, "json": {"choices": [{"message": {"content": "hi"}}]}},
    )

    def answer(request):
        sent.append(request)
        if "content" in reply:
            return httpx.Response(reply["status"], content=reply["content"])
        return httpx.Response(reply["status"], json=reply["json"])

    monkeypatch.setattr(app, "OWN_KEY_ENABLED", True)
    monkeypatch.setattr(app, "_SHARED_RATE_LIMITER", None)
    monkeypatch.setattr(app, "RATE_LIMIT_BACKEND", "local")
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", True)
    monkeypatch.setattr(app, "_REFUSALS", RefusalBoard())
    monkeypatch.setattr(
        app, "_PAID_ACCESS", PaidAccessGate(PaidAccessSettings("window", b"", 240, 0))
    )
    monkeypatch.setattr(app, "_live_catalogs", dict)
    monkeypatch.setattr(app, "_configure_resource_executors", lambda _client: None)
    app._chat_rl.clear()
    app._paid_rl.clear()
    with TestClient(app.app) as client:
        monkeypatch.setattr(
            app,
            "_http_client",
            httpx.AsyncClient(transport=httpx.MockTransport(answer)),
        )
        yield client, sent, reply
    app._chat_rl.clear()


def own(provider="openai", key=KEY, origin=SITE):
    headers = {"Origin": origin, "X-Model-Provider": provider, "X-Model-Key": key}
    return {name: value for name, value in headers.items() if value}


def chat(client, headers, model="some-model", stream=False):
    return client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "contract": "scikitplot-chat-v1",
            "model": model,
            "user_message": "hi",
            "context": {"page_text": "", "page_descriptor": "Docs"},
            "max_tokens": 64,
            "stream": stream,
        },
    )


def test_the_table_is_fixed_https_and_complete():
    for name, provider in ok.PROVIDERS.items():
        url = urlsplit(provider.url)
        assert name == provider.id and url.scheme == "https" and url.hostname
        assert not (url.username or url.query or url.port)
        assert ok.models_url(provider.url)
        assert urlsplit(provider.keys_url).scheme == "https"
    assert {"anthropic", "gemini", "openai", "mistral", "deepseek", "moonshot"} <= set(
        ok.PROVIDERS
    )
    # One entry is one company: no key can reach another one by a typing error.
    hosts = [urlsplit(provider.url).hostname for provider in ok.PROVIDERS.values()]
    names = [provider.name for provider in ok.PROVIDERS.values()]
    assert len(set(hosts)) == len(hosts) and len(set(names)) == len(names)


@pytest.mark.parametrize("provider", list(ok.PROVIDERS))
def test_the_key_goes_to_its_provider_only(proxy, provider):
    client, sent, _reply = proxy
    assert chat(client, own(provider)).status_code == 200
    (request,) = sent
    assert str(request.url) == ok.PROVIDERS[provider].url
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert "x-model-key" not in request.headers
    assert json.loads(request.content)["model"] == "some-model"


def test_it_works_in_standby_and_leaves_the_budget_alone(proxy, monkeypatch):
    client, sent, _reply = proxy
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 1)
    assert chat(client, {"Origin": SITE}, app.DEFAULT_MODEL).status_code == 503
    assert [chat(client, own()).status_code for _ in range(3)] == [200, 200, 200]
    assert len(sent) == 3
    assert not app._paid_rl


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        (own(provider="evil.example.org"), 400),
        (own(provider="https://evil.example.org/v1/chat/completions"), 400),
        (own(provider=""), 400),
        (own(key=""), 400),
        (own(key="short"), 400),
        (own(key="has a space in it"), 400),
        (own(key="k" * 513), 400),
        (own(origin=""), 403),
        (own(origin="https://evil.example.org"), 403),
    ],
)
def test_what_is_refused_reaches_nobody(proxy, headers, status):
    client, sent, _reply = proxy
    answer = chat(client, headers)
    assert (answer.status_code, sent) == (status, [])
    assert KEY not in answer.text


def test_the_owner_can_switch_it_off(proxy, monkeypatch):
    client, sent, _reply = proxy
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", False)
    assert chat(client, own()).status_code == 403
    assert client.get("/v1/own-key/models", headers=own()).status_code == 403
    assert client.get("/health").json()["capabilities"]["own_key"] == {
        "enabled": False,
        "models_endpoint": "/v1/own-key/models",
        "image_endpoint": "/v1/own-key/image",
        "speech_endpoint": "/v1/own-key/speech",
        "video_endpoint": "/v1/own-key/video",
        "providers": [],
    }
    assert sent == []


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (401, {}, "OWN_KEY_REJECTED"),
        (403, {}, "OWN_KEY_REJECTED"),
        (
            400,
            [{"error": {"message": "API key not valid. Please pass a valid API key."}}],
            "OWN_KEY_REJECTED",
        ),
        (402, {}, "OWN_KEY_OUT_OF_CREDIT"),
        (429, {"error": {"code": "insufficient_quota"}}, "OWN_KEY_OUT_OF_CREDIT"),
        (429, {}, "UPSTREAM_RATE_LIMITED"),
        (404, {}, "OWN_KEY_MODEL_NOT_AVAILABLE"),
        (400, {}, "UPSTREAM_REQUEST_REJECTED"),
        (500, {}, "UPSTREAM_SERVICE_ERROR"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_a_refusal_is_about_this_reader(proxy, status, body, code, stream):
    client, _sent, reply = proxy
    reply.update(status=status, json=body)
    answer = chat(client, own("huggingface"), stream=stream).json()
    assert answer["code"] == code
    assert "Site owner" not in answer["error"]["message"]
    # The next reader, and the site's own account, are not affected.
    assert app._REFUSALS.reason(("endpoint", "huggingface")) is None
    assert app._REFUSALS.reason(("endpoint", "own_key_huggingface")) is None


def test_the_key_is_never_logged_or_returned(proxy, caplog):
    client, _sent, reply = proxy
    caplog.set_level(logging.DEBUG)
    texts = [
        chat(client, own()).text,
        client.get("/v1/own-key/models", headers=own()).text,
    ]
    reply.update(status=401, json={"error": {"message": f"wrong key {KEY}"}})
    texts += [
        chat(client, own()).text,
        client.get("/v1/own-key/models", headers=own()).text,
    ]
    texts.append(chat(client, own(), "stub/mirror").text)
    assert KEY not in "".join(texts)
    assert KEY not in caplog.text
    assert KEY not in repr(ok.own_endpoint(own(), timeout_s=1))


def test_the_answer_limit_has_the_name_and_room_a_provider_needs(proxy):
    client, sent, _reply = proxy
    chat(client, own("openai"))
    chat(client, own("mistral"))
    first, second = (json.loads(r.content) for r in sent)
    assert (
        first["max_completion_tokens"] == ok.MIN_TOKEN_LIMIT
        and "max_tokens" not in first
    )
    assert (
        second["max_tokens"] == ok.MIN_TOKEN_LIMIT
        and "max_completion_tokens" not in second
    )


def test_the_list_of_models(proxy):
    client, sent, reply = proxy
    reply["json"] = {
        "data": [{"id": "models/gemini-x"}, {"id": "a/b"}, {"id": "a/b"}, {"id": "<b>"}]
    }
    answer = client.get("/v1/own-key/models", headers=own("anthropic"))
    assert answer.json() == {"provider": "anthropic", "models": ["gemini-x", "a/b"]}
    assert answer.headers["cache-control"] == "no-store"
    (request,) = sent
    assert str(request.url) == "https://api.anthropic.com/v1/models?limit=1000"
    assert request.headers["x-api-key"] == KEY and request.headers["anthropic-version"]
    reply["json"] = {"unexpected": True}
    assert (
        client.get("/v1/own-key/models", headers=own()).json()["code"]
        == "OWN_KEY_LIST_FAILED"
    )
    assert client.get("/v1/own-key/models", headers={"Origin": SITE}).status_code == 400


def test_the_list_counts_as_a_request(proxy, monkeypatch):
    client, _sent, reply = proxy
    reply["json"] = {"data": []}
    monkeypatch.setattr(app, "CHAT_RATE_LIMIT_PER_HOUR", 1)
    codes = [
        client.get("/v1/own-key/models", headers=own()).status_code for _ in range(2)
    ]
    assert codes == [200, 429]


def test_a_browser_may_send_the_two_headers(proxy):
    client, _sent, _reply = proxy
    answer = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": SITE,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-model-provider, x-model-key",
        },
    )
    assert answer.status_code == 200


def test_readers_learn_who_can_be_used(proxy):
    client, _sent, _reply = proxy
    public = client.get("/health").json()["capabilities"]["own_key"]
    assert public["enabled"] is True
    assert public["providers"][0] == {
        "id": "anthropic",
        "name": "Anthropic (Claude)",
        "keys_url": "https://platform.claude.com/settings/keys",
        "answers": ["text"],
    }


def test_a_strange_model_name_goes_nowhere(proxy):
    client, sent, _reply = proxy
    for model in ("a b", "x\ny", "<script>", "../v1", "m" * 201):
        assert chat(client, own(), model).status_code == 400
    assert sent == []


def test_test_models_answer_here_also_with_a_key(proxy):
    client, sent, _reply = proxy
    assert chat(client, own(), "stub/echo").status_code == 200
    assert sent == []
