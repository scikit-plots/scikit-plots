# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Model endpoints: which provider, and which key, answers which site."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils import _model_endpoints as me
from ....._hf_spaces_proxy._space._utils import _site_profiles as sp
from ....._hf_spaces_proxy._space._utils._availability import RefusalBoard
from ....._hf_spaces_proxy._space._utils._backend_model_catalog import (
    BackendModelCatalog,
)
from ....._hf_spaces_proxy._space._utils._paid_access import (
    PaidAccessGate,
    PaidAccessSettings,
)
from ...._paths import RUNTIME_ROOT
from .test__audio_generation import _request as audio_request
from .test__document_generation import _request as document_request

LEARN = "https://scikit-plots-learn.readthedocs.io"
TEMPLATE = "https://sphinx-ai-learn-template.readthedocs.io"
MAIN = "https://scikit-plots.github.io"
NEBIUS_HOST = "api.tokenfactory.nebius.com"
HF_HOST = "router.huggingface.co"
#: Served by both providers: only the site's order can decide.
SHARED = "openai/gpt-oss-20b"
NEBIUS_ONLY = "deepseek-ai/DeepSeek-V3"
HF_ONLY = "Qwen/Qwen2.5-Coder-7B-Instruct"
SPACE_MODEL = "scikit-plots/anything"


def spec(**changes):
    entry = {
        "id": "nebius",
        "provider": "nebius",
        "url": "https://api.tokenfactory.nebius.com/v1/chat/completions",
        "token_env": "AI_MODEL_TOKEN_NEBIUS",
        "catalog": "live",
    }
    entry.update(changes)
    return {key: value for key, value in entry.items() if value is not ...}


def registry(endpoints, *profiles):
    return sp.parse_site_profiles(
        {"contract": sp.CONTRACT, "endpoints": endpoints, "profiles": list(profiles)}
    )


def site(site_id="docs", **changes):
    return {
        "site_id": site_id,
        "origins": [f"https://{site_id}.example.org"],
        "features": ["assistant"],
        **changes,
    }


def endpoint(name, *models, **changes):
    return me.ModelEndpoint(
        id=name,
        provider="custom",
        url=f"https://{name}.example.org/v1/chat/completions",
        timeout_s=1.0,
        static_models=models,
        **changes,
    )


# --- The registry entry ----------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": "huggingface"}, "is built in"),
        ({"id": "backend"}, "is built in"),
        ({"id": "Not OK"}, "lower-case"),
        ({"provider": "../x"}, "not a provider name"),
        ({"token_env": "HF_TOKEN"}, "AI_MODEL_TOKEN_"),
        ({"token_env": "PROXY_ADMIN_TOKEN"}, "AI_MODEL_TOKEN_"),
        ({"token_env": "AI_MODEL_TOKEN_"}, "AI_MODEL_TOKEN_"),
        ({"token_env": ...}, "missing field"),
        ({"token": "abc"}, "unsupported field"),
        ({"catalog": "guess"}, "live or static"),
        ({"catalog": "static"}, "needs model ids"),
        ({"models": ["a b"]}, "model ids"),
        ({"models": ["a/b", "a/b"]}, "repeats"),
        ({"url": "http://api.example.org/v1/chat/completions"}, "use https"),
        ({"url": "https://api.example.org/v1"}, "chat route"),
        ({"url": "https://u:p@api.example.org/v1/chat/completions"}, "no user name"),
        ({"url": "https://api.example.org/v1/chat/completions?k=1"}, "query"),
        ({"url": "https:///v1/chat/completions"}, "malformed"),
        ({"url": "https://api.example.org:x/v1/chat/completions"}, "malformed"),
        ({"url": "https://api.example.org/v1 /chat/completions"}, "spaces"),
        ({"note": ""}, "printable"),
    ],
)
def test_an_unsafe_or_unclear_entry_is_refused(changes, message):
    with pytest.raises(sp.SiteProfileError, match=message):
        registry([spec(**changes)])


def test_a_local_model_server_needs_no_key_and_may_use_http():
    entry = spec(
        id="local", provider="self_hosted", token_env=None, catalog="static",
        url="http://127.0.0.1:11434/v1/chat/completions", models=["qwen3:8b"],
    )
    (parsed,) = registry([entry]).endpoints
    built = me.build_endpoint(parsed, {}, timeout_s=5, catalog_ttl_s=60)
    assert built.ready and built.accepts("qwen3:8b")
    assert "Authorization" not in built.headers()


def test_one_key_never_serves_two_hosts():
    other = spec(id="other", url="https://other.example.org/v1/chat/completions")
    with pytest.raises(sp.SiteProfileError, match="already used for another host"):
        registry([spec(), other])
    # Two routes of one provider may share it.
    registry([spec(), spec(id="fast", catalog="static", models=["a/b"])])


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        ([], "non-empty list"),
        ("nebius", "non-empty list"),
        (["nebius", "nebius"], "repeats"),
        (["nebius", "missing"], "unknown endpoint"),
        ([1], "lower-case"),
    ],
)
def test_a_profile_names_known_endpoints_once(ids, message):
    with pytest.raises(sp.SiteProfileError, match=message):
        registry([spec()], site(endpoints=ids))


def test_the_order_is_policy_and_changes_the_fingerprint():
    one = registry([spec()], site(endpoints=["nebius", "huggingface"]))
    two = registry([spec()], site(endpoints=["huggingface", "nebius"]))
    assert one.profiles[0].endpoints == ("nebius", "huggingface")
    assert one.fingerprint() != two.fingerprint()
    assert one.fingerprint() != registry(
        [spec(models=["a/b"])], site(endpoints=["nebius", "huggingface"])
    ).fingerprint()


def test_an_unknown_provider_stops_startup():
    with pytest.raises(sp.SiteProfileError, match="provider 'nebuis'"):
        sp.check_references(
            registry([spec(provider="nebuis")]),
            feedback_routes={}, publication_targets=(), model_providers=("nebius",),
        )


def test_the_shipped_registry_says_who_uses_what():
    shipped = {p.site_id: p.endpoints for p in app.SITE_REGISTRY.profiles}
    assert shipped == {
        "scikit-plots": ("huggingface", "nebius", "model-space"),
        "scikit-plots-learn": ("huggingface", "nebius", "model-space"),
        "sphinx-ai-learn-template": ("nebius", "huggingface"),
    }


# --- Selection -------------------------------------------------------------


def test_the_first_endpoint_that_serves_the_model_answers():
    first, second = endpoint("a", "m/x"), endpoint("b", "m/x", "m/y")
    assert me.select_endpoint((first, second), "m/x") is first
    assert me.select_endpoint((second, first), "m/x") is second
    assert me.select_endpoint((first, second), "m/y") is second
    assert me.select_endpoint((first, second), "m/z") is None
    assert me.accepted_models((first, second)) == ("m/x", "m/y")


def test_an_endpoint_without_its_key_yields_to_one_that_has_it():
    off, on = endpoint("a", "m/x", ready=False), endpoint("b", "m/x")
    assert me.select_endpoint((off, on), "m/x") is on
    assert me.select_endpoint((off,), "m/x") is off


def test_a_namespace_needs_an_owner_and_a_name():
    space = endpoint("space", namespaces=("scikit-plots",))
    assert space.accepts("scikit-plots/model")
    for model in ("scikit-plots", "scikit-plots/", "/model", "other/model", ""):
        assert not space.accepts(model)


@pytest.mark.parametrize("catalog", ["live", "static"])
def test_a_declared_endpoint_without_its_key_accepts_nothing(catalog):
    models = ["a/b"] if catalog == "static" else []
    (parsed,) = registry([spec(catalog=catalog, models=models)]).endpoints
    built = me.build_endpoint(parsed, {}, timeout_s=5, catalog_ttl_s=60)
    assert (built.ready, built.models(), built.catalog) == (False, (), None)


def test_a_key_is_never_shown_by_repr():
    (parsed,) = registry([spec(catalog="static", models=["a/b"])]).endpoints
    built = me.build_endpoint(
        parsed, {"AI_MODEL_TOKEN_NEBIUS": " sk-secret "}, timeout_s=5, catalog_ttl_s=60
    )
    assert built.headers()["Authorization"] == "Bearer sk-secret"
    assert "sk-secret" not in repr(built)


# --- Built-in endpoints ----------------------------------------------------


#: Three sites with three policies, whatever the shipped registry says.
SITES = registry(
    [spec()],
    site("template", origins=[TEMPLATE], endpoints=["nebius", "huggingface"]),
    site("learn", origins=[LEARN], endpoints=["huggingface", "model-space"]),
    site("main", origins=[MAIN], endpoints=["huggingface", "model-space"]),
)


@pytest.fixture
def configured(monkeypatch):
    """Every built-in key set to a different value."""
    monkeypatch.setattr(app, "SITE_REGISTRY", SITES)
    monkeypatch.setattr(app, "_REFUSALS", RefusalBoard())
    monkeypatch.setattr(app, "_HF_MODELS", None)
    monkeypatch.setattr(app, "HF_TOKEN", "hf-key")
    monkeypatch.setattr(app, "HF_SPACES_AUTH_TOKEN", "space-key")
    monkeypatch.setattr(app, "BACKEND_AUTH_TOKEN", "backend-key")
    monkeypatch.setattr(app, "BACKEND_URL", "")
    monkeypatch.setattr(app, "_BACKEND_MODELS", None)


def test_each_built_in_endpoint_carries_only_its_own_key(configured, monkeypatch):
    monkeypatch.setattr(app, "BACKEND_URL", "https://backend.example/v1/chat/completions")
    builtin = app._builtin_endpoints()
    assert set(builtin) == set(sp.BUILTIN_ENDPOINT_IDS)
    sent = {name: e.headers()["Authorization"] for name, e in builtin.items()}
    assert sent == {
        "backend": "Bearer backend-key",
        "huggingface": "Bearer hf-key",
        "model-space": "Bearer space-key",
    }
    assert builtin["huggingface"].url == f"https://{HF_HOST}/v1/chat/completions"


def test_no_key_sends_no_authorization_header(configured, monkeypatch):
    monkeypatch.setattr(app, "HF_TOKEN", "")
    assert "Authorization" not in app._builtin_endpoints()["huggingface"].headers()


def test_an_unconfigured_backend_accepts_nothing(configured):
    backend = app._builtin_endpoints()["backend"]
    assert not backend.ready
    assert not backend.accepts(app.ALLOWED_MODELS[0])
    assert not backend.accepts(SPACE_MODEL)


def test_the_hugging_face_executor_never_acts_for_another_address(configured, monkeypatch):
    """The executor holds HF_TOKEN and its own address."""
    monkeypatch.setattr(app, "BACKEND_URL", "https://backend.example/v1/chat/completions")
    monkeypatch.setattr(app, "BACKEND_RESOURCE_ADAPTER", "huggingface")
    monkeypatch.setattr(
        app._RESOURCE_EXECUTOR_REGISTRY, "execution_state", lambda _name: "enabled"
    )
    assert app._executor_state(app._builtin_endpoints()["backend"]) == "plan-only"
    assert app._executor_state(app._builtin_endpoints()["huggingface"]) == "enabled"
    (parsed,) = registry([spec(provider="huggingface")]).endpoints
    declared = me.build_endpoint(parsed, {}, timeout_s=5, catalog_ttl_s=60)
    assert app._executor_state(declared) == "plan-only"


def test_backend_url_no_longer_changes_the_sites_that_name_hugging_face(configured, monkeypatch):
    """The reported conflict: a backend for one site took over all of them."""
    monkeypatch.setattr(app, "BACKEND_URL", "https://backend.example/v1/chat/completions")
    chosen = app._endpoint_for_model(SHARED, app._site_endpoints({"origin": LEARN}))
    assert chosen.id == "huggingface"
    default = app._site_endpoints({"origin": "https://unlisted.example.org"})
    assert [e.id for e in default] == ["backend"]


# --- Through the running proxy ---------------------------------------------


#: What a provider answers instead of a completion: host to (status, body).
REFUSE: dict[str, tuple[int, dict]] = {}

#: The last body a provider received.
LAST: dict[str, dict] = {}

NOT_SERVED = {"error": {"message": "not supported", "code": "model_not_supported"}}


@pytest.fixture
def proxy(configured, monkeypatch):
    """The proxy with both providers on and every upstream call recorded."""
    sent: list[tuple[str, str, str]] = []

    def answer(request):
        sent.append(
            (request.url.host, request.headers.get("authorization", ""),
             json.loads(request.content).get("model", ""))
        )
        LAST["body"] = json.loads(request.content)
        refused = REFUSE.get(request.url.host)
        if refused is not None:
            return httpx.Response(refused[0], json=refused[1])
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "# ok"}}]}
        )

    REFUSE.clear()

    catalog = BackendModelCatalog(
        url=f"https://{NEBIUS_HOST}/v1/models", token="nebius-key", ttl_s=600
    )
    catalog._models, catalog._fetched_at = (NEBIUS_ONLY, SHARED), catalog._clock()
    nebius = replace(
        app.DECLARED_ENDPOINTS["nebius"], token="nebius-key", catalog=catalog, ready=True
    )
    monkeypatch.setitem(app.DECLARED_ENDPOINTS, "nebius", nebius)
    monkeypatch.setattr(app, "ALLOWED_MODELS", (SHARED, HF_ONLY))
    monkeypatch.setattr(app, "STUB_ENABLED", True)
    monkeypatch.setattr(app, "_SHARED_RATE_LIMITER", None)
    monkeypatch.setattr(app, "RATE_LIMIT_BACKEND", "local")
    monkeypatch.setattr(
        app, "_PAID_ACCESS", PaidAccessGate(PaidAccessSettings("open", b"", 240, 0))
    )
    for table in (app._audio_generation_rl, app._chat_rl, app._paid_rl, app._document_generation_rl):
        table.clear()
    # The live list is recorded above; startup must not read the network.
    monkeypatch.setattr(app, "_live_catalogs", dict)
    monkeypatch.setattr(app, "_configure_resource_executors", lambda _client: None)
    with TestClient(app.app) as client:
        monkeypatch.setattr(
            app, "_http_client", httpx.AsyncClient(transport=httpx.MockTransport(answer))
        )
        yield client, sent


def chat(client, origin, model):
    return client.post(
        "/v1/chat/completions",
        headers={"Origin": origin},
        json={
            "contract": "scikitplot-chat-v1", "model": model, "user_message": "hi",
            "context": {"page_text": "", "page_descriptor": "Docs"},
            "max_tokens": 64, "stream": False,
        },
    )


@pytest.mark.parametrize(
    ("origin", "model", "host", "key"),
    [
        (TEMPLATE, NEBIUS_ONLY, NEBIUS_HOST, "nebius-key"),
        (TEMPLATE, SHARED, NEBIUS_HOST, "nebius-key"),
        (TEMPLATE, HF_ONLY, HF_HOST, "hf-key"),
        (LEARN, SHARED, HF_HOST, "hf-key"),
        (LEARN, HF_ONLY, HF_HOST, "hf-key"),
        (MAIN, SHARED, HF_HOST, "hf-key"),
    ],
)
def test_each_site_reaches_its_own_provider_with_that_providers_key(
    proxy, origin, model, host, key
):
    client, sent = proxy
    assert chat(client, origin, model).status_code == 200
    assert sent == [(host, f"Bearer {key}", model)]


@pytest.mark.parametrize(
    ("origin", "model"), [(LEARN, NEBIUS_ONLY), (MAIN, NEBIUS_ONLY), (TEMPLATE, SPACE_MODEL)]
)
def test_a_provider_the_site_does_not_name_is_refused_before_any_call(proxy, origin, model):
    client, sent = proxy
    reply = chat(client, origin, model)
    assert reply.status_code == 400
    assert reply.json()["code"] == "PROXY_MODEL_NOT_ALLOWED"
    assert sent == []


def text_rows(client, origin):
    caps = client.get("/health", headers={"Origin": origin}).json()["capabilities"]
    modalities = {m["modality"]: m for m in caps["generation_catalog"]["modalities"]}
    return caps, modalities["text"]


def test_each_site_sees_the_models_it_can_use_with_their_provider(proxy):
    client, _sent = proxy
    caps, text = text_rows(client, TEMPLATE)
    live = [(b["id"], b["provider"]) for b in text["backends"] if b["execution"] == "live"]
    # Nebius first, then what only Hugging Face adds; the shared id once.
    assert live == [
        (NEBIUS_ONLY, "nebius"), (SHARED, "nebius"), (HF_ONLY, "huggingface"),
    ]
    assert text["preferred"] == NEBIUS_ONLY
    assert caps["model_catalog"]["source"] == "live"
    caps, text = text_rows(client, LEARN)
    assert {b["provider"] for b in text["backends"] if b["execution"] == "live"} == {
        "huggingface", "self_hosted",
    }
    assert text["preferred"] in (SHARED, HF_ONLY)
    assert "nebius" not in json.dumps(caps["generation_catalog"])
    assert client.get("/", headers={"Origin": LEARN}).json()["capabilities"] == caps


def test_a_narration_names_a_model_the_site_can_use(proxy):
    client, _sent = proxy
    body = audio_request(model=NEBIUS_ONLY)

    def ask(origin, key):
        return client.post(
            "/v1/audio", json=body, headers={"Origin": origin, "Idempotency-Key": key}
        )

    assert ask(LEARN, "endpoint-test-learn-1").json()["error"]["code"] == "MODEL_UNKNOWN"
    assert ask(TEMPLATE, "endpoint-test-template-1").status_code in {200, 202}


def test_the_list_names_the_provider_that_would_answer():
    # The first endpoint owns every "org/..." model, so the second one's
    # "org/x" would never be asked for it.
    space = endpoint("space", namespaces=("org",), relays_contract=True)
    rows = app._generation_text_backends((space, endpoint("b", "org/x", "m/y")))
    listed = [(r["id"], r["rank"]) for r in rows if not r["test"]]
    assert listed == [("org/*", 0), ("m/y", 1)]


def test_the_public_documents_never_hold_an_address_or_a_key(proxy):
    client, _sent = proxy
    for path in ("/", "/health"):
        text = client.get(path, headers={"Origin": TEMPLATE}).text
        for private in ("nebius-key", "hf-key", NEBIUS_HOST, HF_HOST, "AI_MODEL_TOKEN"):
            assert private not in text


def test_model_capabilities_answer_for_the_calling_site(proxy):
    client, _sent = proxy
    def ask(origin):
        return client.get(
            "/v1/resource-capabilities", params={"model": SHARED}, headers={"Origin": origin}
        ).json()["capability"]["adapter"]

    assert (ask(TEMPLATE), ask(LEARN)) == ("nebius", "huggingface")
    refused = client.get(
        "/v1/resource-capabilities", params={"model": NEBIUS_ONLY}, headers={"Origin": LEARN}
    )
    assert refused.status_code == 404


def test_a_document_uses_the_sites_provider_and_default_model(proxy, monkeypatch):
    client, sent = proxy
    # The template does not use the model Space, so the deployment's default
    # model is not its own; learn's request keeps it.
    monkeypatch.setattr(app, "DEFAULT_MODEL", HF_ONLY)
    monkeypatch.setattr(app, "ALLOWED_MODELS", (SHARED,))
    request = {**document_request(), "selected_model": ""}
    reply = client.post("/v1/document", json=request, headers={"Origin": TEMPLATE})
    assert reply.status_code == 200, reply.text
    assert reply.json()["selected_model"] == NEBIUS_ONLY
    refused = client.post(
        "/v1/document",
        json={**request, "selected_model": NEBIUS_ONLY},
        headers={"Origin": LEARN},
    )
    assert refused.json()["error"]["code"] == "MODEL_UNKNOWN"
    assert sent == [(NEBIUS_HOST, "Bearer nebius-key", NEBIUS_ONLY)]


def test_the_template_falls_back_to_hugging_face_until_the_nebius_key_exists(proxy, monkeypatch):
    client, sent = proxy
    off = replace(app.DECLARED_ENDPOINTS["nebius"], token="", catalog=None, ready=False)
    monkeypatch.setitem(app.DECLARED_ENDPOINTS, "nebius", off)
    assert chat(client, TEMPLATE, SHARED).status_code == 200
    assert sent == [(HF_HOST, "Bearer hf-key", SHARED)]
    _caps, text = text_rows(client, TEMPLATE)
    assert {b["provider"] for b in text["backends"] if b["execution"] == "live"} == {
        "huggingface"
    }


def test_a_site_with_no_usable_provider_says_so(proxy, monkeypatch):
    client, _sent = proxy
    off = replace(app.DECLARED_ENDPOINTS["nebius"], token="", catalog=None, ready=False)
    monkeypatch.setattr(app, "STUB_ENABLED", False)
    caps = app._public_capabilities((off,))
    text = caps["generation_catalog"]["modalities"][0]
    assert (text["state"], text["reason"]) == ("unavailable", "provider-key-missing")


# --- Test models ------------------------------------------------------------


def test_every_test_model_of_the_panel_is_answered_here(proxy, monkeypatch):
    """The panel offers "slow 1.5 s" and "error 503"; both were refused with 400."""
    client, sent = proxy
    offered = re.findall(r"model: '(stub/[^']+)'", (RUNTIME_ROOT / "_static" / "ai-assistant.js").read_text("utf-8"))
    assert {"stub/slow:1500", "stub/error:503"} <= set(offered)
    waited = []

    async def sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr(app.asyncio, "sleep", sleep)
    for model in dict.fromkeys(offered):
        reply = chat(client, LEARN, model)
        assert reply.status_code == (503 if model == "stub/error:503" else 200), (model, reply.text)
        assert reply.headers["x-stub-model"] == "true"
    assert 1.5 in waited
    assert sent == []  # no provider heard of it


def test_test_models_stay_closed_when_they_are_off(proxy, monkeypatch):
    client, sent = proxy
    monkeypatch.setattr(app, "STUB_ENABLED", False)
    for model in ("stub/echo", "stub/slow:1500", "stub/anything"):
        reply = chat(client, LEARN, model)
        assert (reply.status_code, reply.json()["error"]["code"]) == (503, "stub_disabled")
    assert sent == []


def test_only_the_reserved_name_is_a_test_model(proxy):
    client, sent = proxy
    for model in ("stubborn/model", "x/stub/echo", "stub", "STUB/echo"):
        assert chat(client, LEARN, model).status_code == 400, model
    assert sent == []


# --- The reader chooses the provider ----------------------------------------

DEPLOYED = ("https://both.example.org", "https://order.example.org", "https://own.example.org")


@pytest.fixture
def sites(proxy, monkeypatch):
    """Two providers on every site: the usual policy, the site's order only, and an own default."""
    client, sent = proxy
    both = ["huggingface", "nebius"]
    listed = registry(
        [spec()],
        site("both", endpoints=both),
        site("order", endpoints=both, models={"reader_chooses_provider": False, "fallback": False}),
        site("own", endpoints=both, models={"default": f"{NEBIUS_ONLY}@nebius"}),
    )
    monkeypatch.setattr(app, "SITE_REGISTRY", listed)
    monkeypatch.setattr(app, "_origin_allowed", lambda _request: True)
    return client, sent


def choice(client, origin):
    caps = client.get("/health", headers={"Origin": origin}).json()["capabilities"]
    found = caps["generation_catalog"]["text_choice"]
    return found, {p["id"]: p for p in found["providers"]}


def test_both_providers_are_offered_and_either_can_be_named(sites):
    client, sent = sites
    _found, providers = choice(client, DEPLOYED[0])
    assert [(p["name"], p["state"]) for p in providers.values()] == [
        ("Hugging Face", "ready"), ("Nebius", "ready")]
    assert SHARED in {m["id"] for m in providers["huggingface"]["models"]}
    assert SHARED in {m["id"] for m in providers["nebius"]["models"]}
    for name, host in (("nebius", NEBIUS_HOST), ("huggingface", HF_HOST)):
        reply = chat(client, DEPLOYED[0], f"{SHARED}@{name}")
        assert (reply.status_code, reply.headers["x-ai-answered-by"]) == (200, name)
        assert (sent[-1][0], sent[-1][2]) == (host, SHARED)  # the provider sees its own id


def test_the_same_model_is_asked_at_the_next_provider_when_one_refuses_for_free(sites):
    client, sent = sites
    for status in (401, 402, 404):
        app._REFUSALS.forget(("endpoint", "huggingface"), ("model", "huggingface", SHARED))
        REFUSE[HF_HOST] = (status, {})
        sent.clear()
        reply = chat(client, DEPLOYED[0], SHARED)
        assert (reply.status_code, reply.headers["x-ai-answered-by"]) == (200, "nebius")
        assert [host for host, _key, _model in sent] == [HF_HOST, NEBIUS_HOST]


def test_a_failure_that_may_have_been_charged_is_not_sent_twice(sites):
    client, sent = sites
    for status in (429, 500, 503):
        REFUSE[HF_HOST] = (status, {})
        sent.clear()
        assert chat(client, DEPLOYED[0], SHARED).status_code == status
        assert [host for host, _key, _model in sent] == [HF_HOST]


def test_when_everybody_refuses_the_preferred_provider_is_named(sites):
    client, sent = sites
    REFUSE[HF_HOST], REFUSE[NEBIUS_HOST] = (402, {}), (401, {})
    reply = chat(client, DEPLOYED[0], SHARED)
    assert (reply.status_code, reply.json()["code"]) == (402, "UPSTREAM_OUT_OF_CREDIT")
    assert "x-ai-answered-by" not in reply.headers
    assert [host for host, _key, _model in sent] == [HF_HOST, NEBIUS_HOST]


def test_our_own_model_service_gets_the_contract_and_a_provider_gets_messages(proxy):
    client, _sent = proxy
    for model in (SPACE_MODEL, f"{SPACE_MODEL}@model-space"):
        assert chat(client, LEARN, model).status_code == 200
        body = LAST["body"]
        assert (body["contract"], body["model"], body["user_message"]) == (
            "scikitplot-chat-v1", SPACE_MODEL, "hi")
        assert "messages" not in body
    assert chat(client, LEARN, SHARED).status_code == 200
    assert "contract" not in LAST["body"] and LAST["body"]["messages"]


def test_another_model_never_answers_unnoticed(sites):
    client, sent = sites
    REFUSE[HF_HOST] = (402, {})
    reply = chat(client, DEPLOYED[0], HF_ONLY)
    assert (reply.status_code, reply.json()["code"]) == (402, "UPSTREAM_OUT_OF_CREDIT")
    assert {model for _host, _key, model in sent} == {HF_ONLY}


def test_a_named_provider_answers_itself_or_nobody_does(sites):
    client, sent = sites
    REFUSE[HF_HOST] = (402, {})
    for _ in range(2):  # also after it is known to be empty: the reader asked for it
        reply = chat(client, DEPLOYED[0], f"{SHARED}@huggingface")
        assert reply.json()["code"] == "UPSTREAM_OUT_OF_CREDIT"
    assert {host for host, _key, _model in sent} == {HF_HOST}


def test_a_provider_without_credit_stays_in_the_list_with_its_reason(sites):
    """The report: with Nebius on, the Hugging Face models seemed to be gone."""
    client, _sent = sites
    REFUSE[HF_HOST] = (402, {})
    chat(client, DEPLOYED[0], HF_ONLY)
    found, providers = choice(client, DEPLOYED[0])
    empty = providers["huggingface"]
    assert (empty["state"], empty["reason"]) == ("refused", "provider-out-of-credit")
    assert {m["id"] for m in empty["models"]} == {SHARED, HF_ONLY}
    assert providers["nebius"]["state"] == "ready"
    assert found["default"] in {m["id"] for m in providers["nebius"]["models"]}
    REFUSE.clear()
    chat(client, DEPLOYED[0], f"{HF_ONLY}@huggingface")
    assert choice(client, DEPLOYED[0])[1]["huggingface"]["state"] == "ready"


def test_a_provider_without_a_key_says_so_and_offers_nothing(sites, monkeypatch):
    client, _sent = sites
    off = replace(app.DECLARED_ENDPOINTS["nebius"], token="", catalog=None, ready=False)
    monkeypatch.setitem(app.DECLARED_ENDPOINTS, "nebius", off)
    row = choice(client, DEPLOYED[0])[1]["nebius"]
    assert (row["state"], row["reason"], row["models"]) == ("not-configured", "provider-key-missing", [])


def test_a_site_can_keep_the_choice_to_itself(sites):
    client, sent = sites
    found, providers = choice(client, DEPLOYED[1])
    assert (found["fallback"], providers) == (False, {})
    assert not any("@" in name for name in app._allowed_requests({"origin": DEPLOYED[1]}))
    assert chat(client, DEPLOYED[1], f"{SHARED}@nebius").status_code == 400
    REFUSE[HF_HOST] = (402, {})
    assert chat(client, DEPLOYED[1], SHARED).status_code == 402
    assert [host for host, _key, _model in sent] == [HF_HOST]


def test_a_site_names_its_default_and_gets_another_when_that_cannot_answer(sites):
    client, _sent = sites
    assert choice(client, DEPLOYED[2])[0]["default"] == f"{NEBIUS_ONLY}@nebius"
    REFUSE[NEBIUS_HOST] = (402, {})
    chat(client, DEPLOYED[2], f"{NEBIUS_ONLY}@nebius")
    assert choice(client, DEPLOYED[2])[0]["default"] in {SHARED, HF_ONLY}


def test_documents_use_the_same_choice(sites):
    client, sent = sites
    ask = lambda model: client.post(  # noqa: E731
        "/v1/document", json={**document_request(), "selected_model": model}, headers={"Origin": DEPLOYED[0]})
    reply = ask(f"{SHARED}@nebius")
    assert (reply.status_code, reply.json()["selected_model"]) == (200, f"{SHARED}@nebius")
    REFUSE[HF_HOST] = (402, {})
    assert ask(SHARED).status_code == 200
    assert [host for host, _key, _model in sent] == [NEBIUS_HOST, HF_HOST, NEBIUS_HOST]
    reply = client.get("/v1/resource-capabilities", params={"model": f"{SHARED}@nebius"},
                       headers={"Origin": DEPLOYED[0]})
    assert (reply.status_code, reply.json()["model"]) == (200, f"{SHARED}@nebius")


@pytest.mark.parametrize("name", ["@nebius", f"{SHARED}@", f"{SHARED}@elsewhere", f"{SHARED}@nebius@nebius",
                                  f"{SHARED}@backend", "nobody/knows@nebius"])
def test_a_made_up_route_is_refused_before_any_call(sites, name):
    client, sent = sites
    assert chat(client, DEPLOYED[0], name).status_code == 400
    assert sent == []


def test_a_model_id_may_hold_the_character_itself():
    owner = endpoint("a", "@cf/meta/llama", "x/y@z")
    assert me.narrow((owner,), "@cf/meta/llama") == ((owner,), "@cf/meta/llama")
    assert me.narrow((owner,), "x/y@z") == ((owner,), "x/y@z")
    assert me.narrow((owner,), "x/y@z@a") == ((owner,), "x/y@z")


@pytest.mark.parametrize(("change", "words"), [
    ({"default": "x/y@nebius"}, "'nebius' is not an endpoint of this site"),
    ({"default": 5}, "not a model id"), ({"fallback": "yes"}, "must be true or false"),
    ({"order": []}, "order"), ([], "models"),
])
def test_a_wrong_policy_stops_the_start(change, words):
    with pytest.raises(sp.SiteProfileError, match=re.escape(words)):
        registry([spec()], site(endpoints=["huggingface"], models=change))


def test_a_registry_without_a_policy_keeps_its_fingerprint():
    plain = registry([spec()], site(endpoints=["nebius"]))
    same = registry([spec()], site(endpoints=["nebius"], models={}))
    other = registry([spec()], site(endpoints=["nebius"], models={"fallback": False}))
    assert plain.fingerprint() == same.fingerprint() != other.fingerprint()
    assert "models" not in plain.profiles[0].as_dict()


@pytest.mark.parametrize("label", ["", " x", "x" * 41, "a\nb", 5])
def test_a_provider_name_is_short_and_plain(label):
    with pytest.raises(sp.SiteProfileError, match="label"):
        registry([spec(label=label)])


# --- A provider that just refused -------------------------------------------


def live_rows(client, origin):
    _caps, text = text_rows(client, origin)
    return text, [(b["id"], b["provider"]) for b in text["backends"] if b["execution"] == "live"]


def test_an_account_without_credit_is_named_and_the_next_provider_answers(proxy):
    """The reported case: every Hugging Face model answered 402."""
    client, sent = proxy
    REFUSE[NEBIUS_HOST] = (402, {"error": "pay"})
    # The refusal cost nothing, so the same question goes to the other provider.
    assert chat(client, TEMPLATE, SHARED).status_code == 200
    assert [host for host, _key, _model in sent] == [NEBIUS_HOST, HF_HOST]
    # The next reader does not wait for the empty one again.
    assert chat(client, TEMPLATE, SHARED).status_code == 200
    assert sent[2:] == [(HF_HOST, "Bearer hf-key", SHARED)]
    _text, live = live_rows(client, TEMPLATE)
    assert live == [(SHARED, "huggingface"), (HF_ONLY, "huggingface")]


def test_with_no_other_provider_the_reason_is_published_and_a_top_up_works_at_once(proxy):
    client, _sent = proxy
    REFUSE[HF_HOST] = (402, {})
    assert chat(client, LEARN, SHARED).status_code == 402
    caps = app._public_capabilities((app._builtin_endpoints()["huggingface"],))
    text = caps["generation_catalog"]["modalities"][0]
    assert text["reason"] == "provider-out-of-credit"
    assert all(b["execution"] == "test" for b in text["backends"])
    del REFUSE[HF_HOST]
    # The only provider is still asked, so a paid bill needs no waiting.
    assert chat(client, LEARN, SHARED).status_code == 200
    text, live = live_rows(client, LEARN)
    assert (SHARED, "huggingface") in live


def test_a_retired_model_is_dropped_alone(proxy):
    client, _sent = proxy
    REFUSE[HF_HOST] = (400, NOT_SERVED)
    reply = chat(client, LEARN, HF_ONLY)
    assert (reply.status_code, reply.json()["code"]) == (400, "UPSTREAM_MODEL_NOT_AVAILABLE")
    assert "not supported" not in reply.text  # the provider's text is not passed on
    _text, live = live_rows(client, LEARN)
    assert (HF_ONLY, "huggingface") not in live and (SHARED, "huggingface") in live


@pytest.mark.parametrize("status", [400, 403, 429, 500])
def test_a_refusal_that_may_be_about_one_request_changes_nothing(proxy, status):
    client, _sent = proxy
    before = live_rows(client, LEARN)[1]
    REFUSE[HF_HOST] = (status, {"error": {"message": "x"}})
    assert chat(client, LEARN, SHARED).status_code == status
    assert live_rows(client, LEARN)[1] == before


def test_the_default_model_is_one_that_can_answer(proxy, monkeypatch):
    monkeypatch.setattr(app, "DEFAULT_MODEL", "gone/model")
    sites = app._site_endpoints({"origin": TEMPLATE})
    assert app._default_model(sites) == NEBIUS_ONLY
    app._REFUSALS.note(("endpoint", "nebius"), "provider-out-of-credit")
    # The shared id is still answered, by the site's other provider.
    assert app._default_model(sites) == SHARED


def test_the_site_s_order_beats_the_default_of_the_whole_space(proxy, monkeypatch):
    """On learn, readers started with the slow server although Nebius came first (2026-12-22)."""
    client, _sent = proxy
    listed = registry([spec()], site("live", endpoints=["huggingface", "nebius", "model-space"]))
    monkeypatch.setattr(app, "SITE_REGISTRY", listed)
    monkeypatch.setattr(app, "_origin_allowed", lambda _request: True)
    default = lambda origin: choice(client, origin)[0]["default"]  # noqa: E731
    monkeypatch.setattr(app, "DEFAULT_MODEL", SPACE_MODEL)
    monkeypatch.setattr(app, "ALLOWED_MODELS", (SPACE_MODEL, SHARED, HF_ONLY))
    assert default("https://live.example.org") == SHARED
    assert default("") == SPACE_MODEL  # without a site of its own, the Space's default
    app._REFUSALS.note(("endpoint", "huggingface"), "provider-out-of-credit")
    assert default("https://live.example.org") in (NEBIUS_ONLY, SHARED)
    app._REFUSALS.note(("endpoint", "nebius"), "provider-out-of-credit")
    assert default("https://live.example.org") == SPACE_MODEL  # the last one, when it is the only one left


def test_hugging_face_offers_only_what_it_serves_now(configured, monkeypatch):
    catalog = BackendModelCatalog(url=f"https://{HF_HOST}/v1/models", token="k", ttl_s=600)
    monkeypatch.setattr(app, "_HF_MODELS", catalog)
    monkeypatch.setattr(app, "ALLOWED_MODELS", ("a/kept", "b/retired", "c/pinned:groq"))
    models = lambda: app._builtin_endpoints()["huggingface"].models()  # noqa: E731
    assert models() == ("a/kept", "b/retired", "c/pinned:groq")  # not read yet
    catalog._models, catalog._fetched_at = ("c/pinned", "z/other", "a/kept"), catalog._clock()
    assert models() == ("a/kept", "c/pinned:groq")  # the allowed ones, in the site's order
    catalog._models = ()
    assert len(models()) == 3  # an empty answer is not believed


# --- Startup ---------------------------------------------------------------


def test_startup_names_the_missing_secret_of_a_used_endpoint(monkeypatch):
    monkeypatch.delenv("AI_MODEL_TOKEN_NEBIUS", raising=False)
    warned: list[str] = []
    monkeypatch.setattr(app.logger, "warning", lambda text, *args: warned.append(text % args))
    built = app._build_declared_endpoints(
        registry([spec()], site(endpoints=["nebius", "huggingface"]))
    )
    assert not built["nebius"].ready
    assert len(warned) == 1 and "AI_MODEL_TOKEN_NEBIUS" in warned[0]
    app._build_declared_endpoints(registry([spec()], site()))
    assert len(warned) == 1


def test_every_live_list_is_read_at_startup(monkeypatch):
    monkeypatch.setenv("AI_MODEL_TOKEN_NEBIUS", "nebius-key")
    built = app._build_declared_endpoints(registry([spec()]))
    monkeypatch.setattr(app, "DECLARED_ENDPOINTS", built)
    monkeypatch.setattr(app, "_BACKEND_MODELS", None)
    assert list(app._live_catalogs()) == ["nebius"]


@pytest.mark.parametrize("status", [401, 402, 404, 429, 503])
def test_the_reason_reaches_every_route_in_words(proxy, status, monkeypatch):
    """AI Learn shows this text; it said "rejected the resource request" (#1287)."""
    client, _sent = proxy
    REFUSE[NEBIUS_HOST] = (status, {"error": {"message": "internal provider detail"}})
    expected = app.classify_refusal(status)
    model = NEBIUS_ONLY
    replies = {"chat": chat(client, TEMPLATE, model)}
    monkeypatch.setattr(app, "_REFUSALS", app.RefusalBoard())
    replies["stream"] = client.post(
        "/v1/chat/completions", headers={"Origin": TEMPLATE},
        json={"contract": "scikitplot-chat-v1", "model": model, "user_message": "hi",
              "context": {"page_text": "", "page_descriptor": "Docs"}, "max_tokens": 64, "stream": True},
    )
    monkeypatch.setattr(app, "_REFUSALS", app.RefusalBoard())
    replies["document"] = client.post(
        "/v1/document", headers={"Origin": TEMPLATE}, json={**document_request(), "selected_model": model}
    )
    for route, reply in replies.items():
        error = reply.json()["error"]
        assert (reply.status_code, error["code"], error["message"]) == (
            status, expected.code, expected.message
        ), route
        assert "internal provider detail" not in reply.text


def test_a_model_that_is_not_offered_is_explained(proxy):
    client, _sent = proxy
    message = chat(client, LEARN, NEBIUS_ONLY).json()["error"]["message"]
    assert message == "This model is not available on this site. Choose another model."
