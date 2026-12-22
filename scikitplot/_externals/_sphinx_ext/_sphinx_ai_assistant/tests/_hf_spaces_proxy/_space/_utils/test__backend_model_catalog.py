"""The live Path-1 model list: URL derivation, parsing, refresh and failure rules."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from ....._hf_spaces_proxy._space._utils._backend_model_catalog import (
    MAX_RESPONSE_BYTES,
    BackendModelCatalog,
    models_url,
    parse_model_ids,
)

URL = "https://api.example.org/v1/models"


@pytest.mark.parametrize(
    ("chat", "expected"),
    [
        ("https://api.tokenfactory.nebius.com/v1/chat/completions", "https://api.tokenfactory.nebius.com/v1/models"),
        ("http://localhost:12434/engines/llama.cpp/v1/chat/completions", "http://localhost:12434/engines/llama.cpp/v1/models"),
        ("https://api.example.org/v1", None),
        ("https://api.example.org/v1/chat/completions?x=1", None),
        ("https://api.example.org/v1/chat/completions#f", None),
        ("ftp://api.example.org/v1/chat/completions", None),
        ("/chat/completions", None),
        ("", None),
    ],
)
def test_models_url_is_derived_only_from_the_chat_route(chat, expected):
    assert models_url(chat) == expected


def test_only_valid_unique_text_models_are_kept_in_order():
    payload = {
        "object": "list",
        "data": [
            {"id": "org/b-chat", "architecture": {"modality": "text->text"}},
            {"id": "org/a-vision", "architecture": {"modality": "text+image->text"}},
            {"id": "org/embed", "architecture": {"modality": "text->embedding"}},
            {"id": "org/flux", "architecture": {"modality": "text->image"}},
            {"id": "org/mixed", "architecture": {"modality": "text->text+image"}},
            {"id": "org/plain"},
            {"id": "org/b-chat"},
            {"id": "bad id"},
            {"id": 7},
            "not-an-object",
        ],
    }
    assert parse_model_ids(payload) == ("org/b-chat", "org/a-vision", "org/plain")


def test_the_list_is_capped():
    payload = {"data": [{"id": f"org/m{i}"} for i in range(10)]}
    assert parse_model_ids(payload, max_models=3) == ("org/m0", "org/m1", "org/m2")


@pytest.mark.parametrize("payload", [None, [], {"data": "x"}, {"models": []}])
def test_a_payload_without_a_data_list_is_refused(payload):
    with pytest.raises(TypeError, match="no data list"):
        parse_model_ids(payload)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def client_for(responses, seen):
    """An httpx client that answers each request with the next response."""
    replies = iter(responses)

    def handler(request):
        seen.append(request)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        content = body if isinstance(body, bytes) else json.dumps(body).encode()
        return httpx.Response(status, content=content)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def refresh(catalog, client):
    return asyncio.run(catalog.refresh(client))


def test_refresh_reads_with_the_server_token_and_verbose_flag():
    seen = []
    clock = Clock()
    catalog = BackendModelCatalog(url=URL, token="SECRET", ttl_s=600, clock=clock)
    assert catalog.state() == "pending" and catalog.models() == ()
    client = client_for([(200, {"data": [{"id": "org/a"}, {"id": "org/b"}]})], seen)
    assert refresh(catalog, client) is True
    assert catalog.models() == ("org/a", "org/b") and catalog.state() == "ready"
    (request,) = seen
    assert request.headers["Authorization"] == "Bearer SECRET"
    assert str(request.url) == URL + "?verbose=true"
    clock.now += 42
    status = catalog.public_status()
    assert status == {"source": "live", "state": "ready", "models": 2, "age_s": 42,
                      "ttl_s": 600, "restricted": False}
    assert "SECRET" not in json.dumps(status) and "example.org" not in json.dumps(status)


def test_a_keyless_backend_sends_no_authorization_header():
    seen = []
    catalog = BackendModelCatalog(url=URL, token="", ttl_s=600)
    refresh(catalog, client_for([(200, {"data": [{"id": "local/m"}]})], seen))
    assert "Authorization" not in seen[0].headers


def test_an_explicit_allowlist_narrows_the_live_list():
    catalog = BackendModelCatalog(url=URL, token="t", ttl_s=600, restrict=("org/b", "org/gone"))
    refresh(catalog, client_for([(200, {"data": [{"id": "org/a"}, {"id": "org/b"}]})], []))
    assert catalog.models() == ("org/b",)
    assert catalog.public_status()["restricted"] is True


@pytest.mark.parametrize(
    "failure",
    [
        (401, {"detail": "bad key"}),
        # Error statuses are refused even when the body looks like a list.
        (503, {"data": [{"id": "org/from-error-page"}]}),
        (203, {"data": [{"id": "org/from-a-transformed-reply"}]}),
        (200, b"not json"),
        (200, {"models": []}),
        # Valid JSON that is only too large: the ceiling alone refuses it.
        (200, b'{"data": [{"id": "org/big"}]}' + b" " * MAX_RESPONSE_BYTES),
        httpx.ConnectError("down"),
        httpx.ReadTimeout("slow"),
    ],
    ids=["401", "503-with-list", "203-with-list", "not-json", "wrong-shape", "too-large", "connect", "timeout"],
)
def test_a_failed_refresh_keeps_the_last_good_list(failure, caplog):
    clock = Clock()
    catalog = BackendModelCatalog(url=URL, token="SECRET", ttl_s=600, clock=clock)
    first = BackendModelCatalog(url=URL, token="SECRET", ttl_s=600, clock=clock)
    # Before any success: fail closed.
    assert refresh(first, client_for([failure], [])) is False
    assert first.models() == () and first.state() == "failed"
    # After a success: the last good list stays, marked stale.
    client = client_for([(200, {"data": [{"id": "org/a"}]}), failure], [])
    assert refresh(catalog, client) is True
    clock.now += 1
    assert refresh(catalog, client) is False
    assert catalog.models() == ("org/a",) and catalog.state() == "stale"
    assert "SECRET" not in caplog.text and "bad key" not in caplog.text


def test_a_retired_model_disappears_on_the_next_refresh():
    clock = Clock()
    catalog = BackendModelCatalog(url=URL, token="t", ttl_s=600, clock=clock)
    client = client_for(
        [(200, {"data": [{"id": "org/old"}, {"id": "org/new"}]}), (200, {"data": [{"id": "org/new"}]})],
        [],
    )
    refresh(catalog, client)
    clock.now += 600
    refresh(catalog, client)
    assert catalog.models() == ("org/new",) and catalog.state() == "ready"


def test_redirects_are_not_followed():
    seen = []
    catalog = BackendModelCatalog(url=URL, token="SECRET", ttl_s=600)
    client = client_for([(302, {})], seen)
    assert refresh(catalog, client) is False
    assert len(seen) == 1  # the token never travels to a redirect target


def test_run_refreshes_on_its_schedule_until_cancelled():
    calls = []

    class Counting(BackendModelCatalog):
        async def refresh(self, client):
            calls.append(client)
            return True

    async def scenario():
        catalog = Counting(url=URL, token="", ttl_s=0.01)
        task = asyncio.create_task(catalog.run("client"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert len(calls) >= 2


# ---------------------------------------------------------------------------
# The proxy follows the live list: chat allowlist, catalog rows, /health
# ---------------------------------------------------------------------------


def _live(monkeypatch, models):
    from ....._hf_spaces_proxy._space import _server as app

    catalog = BackendModelCatalog(url=URL, token="SECRET", ttl_s=600)
    catalog._models = tuple(models)
    catalog._fetched_at = catalog._clock()
    monkeypatch.setattr(app, "_BACKEND_MODELS", catalog)
    monkeypatch.setattr(app, "BACKEND_URL", "https://api.tokenfactory.nebius.com/v1/chat/completions")
    monkeypatch.setattr(app, "BACKEND_RESOURCE_ADAPTER", "nebius")
    monkeypatch.setattr(app, "STUB_ENABLED", False)
    return app


def _envelope(model):
    from ....._hf_spaces_proxy._space._utils import _chat_contract as chat

    return json.dumps(
        {
            "contract": chat.CHAT_CONTRACT,
            "model": model,
            "user_message": "What does this page cover?",
            "context": {"page_text": "Page.", "page_descriptor": "Docs"},
            "max_tokens": 100,
            "stream": False,
        }
    ).encode()


def test_chat_accepts_exactly_the_live_list(monkeypatch):
    from ....._hf_spaces_proxy._space._utils._chat_contract import ChatContractError

    app = _live(monkeypatch, ["org/current"])
    assert app.accepted_models(app._default_endpoints()) == ("org/current",)
    assert json.loads(app._server_owned_chat_body(_envelope("org/current"), app._default_endpoints()))["model"] == "org/current"
    with pytest.raises(ChatContractError) as caught:
        app._server_owned_chat_body(_envelope("org/retired"), app._default_endpoints())
    assert app._chat_contract_error_code(caught.value) == "PROXY_MODEL_NOT_ALLOWED"


def test_an_empty_live_list_fails_closed(monkeypatch):
    from ....._hf_spaces_proxy._space._utils._chat_contract import ChatContractError

    app = _live(monkeypatch, [])
    monkeypatch.setattr(app, "HF_SPACES_MODEL_NAMESPACES", ())
    model = "meta-llama/Llama-3.3-70B-Instruct"
    monkeypatch.setattr(app, "ALLOWED_MODELS", (model,))
    with pytest.raises(ChatContractError):
        app._server_owned_chat_body(_envelope(model), app._default_endpoints())
    assert app._resource_model_allowed(model, app._default_endpoints()) is False


def test_the_catalog_names_nebius_for_text_and_document(monkeypatch):
    app = _live(monkeypatch, ["org/a", "org/b"])
    rows = app._generation_text_backends(app._default_endpoints())
    assert [(r["id"], r["provider"]) for r in rows] == [("org/a", "nebius"), ("org/b", "nebius")]
    caps = app._public_capabilities(app._default_endpoints())
    assert caps["model_catalog"]["source"] == "live" and caps["model_catalog"]["models"] == 2
    modalities = {m["modality"]: m for m in caps["generation_catalog"]["modalities"]}
    assert {b["provider"] for b in modalities["text"]["backends"]} == {"nebius"}
    assert modalities["document"]["state"] == "live"
    assert "SECRET" not in json.dumps(caps)


def test_the_static_source_is_unchanged_without_a_live_catalog(monkeypatch):
    from ....._hf_spaces_proxy._space import _server as app

    monkeypatch.setattr(app, "_BACKEND_MODELS", None)
    # The same models; their order follows the endpoints (Hugging Face first).
    assert sorted(app.accepted_models(app._default_endpoints())) == sorted(app.ALLOWED_MODELS)
    assert app._public_capabilities(app._default_endpoints())["model_catalog"] == {
        "source": "static",
        "models": len(app.ALLOWED_MODELS),
    }


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"BACKEND_MODEL_CATALOG": "maybe"}, "must be 'static' or 'live'"),
        (
            {"BACKEND_MODEL_CATALOG": "live", "BACKEND_URL": "https://api.example.org/v1"},
            "needs BACKEND_URL ending in /chat/completions",
        ),
        ({"BACKEND_MODEL_CATALOG": "live"}, "needs BACKEND_URL ending in /chat/completions"),
    ],
    ids=["bad-value", "api-base", "no-backend"],
)
def test_the_proxy_refuses_an_unusable_live_catalog_at_startup(env, message):
    import os
    import subprocess
    import sys

    from ...._paths import RUNTIME_ROOT

    proxy = RUNTIME_ROOT / "_hf_spaces_proxy"
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("BACKEND_", "ALLOWED_"))}
    result = subprocess.run(
        [sys.executable, "-c", "import app"],
        cwd=proxy,
        env={**clean, "HF_TOKEN": "hf_test", **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    assert message in result.stderr
