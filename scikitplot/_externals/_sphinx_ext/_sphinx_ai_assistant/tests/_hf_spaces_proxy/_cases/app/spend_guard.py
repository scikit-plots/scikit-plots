"""
The spend guard bounds what a deployment pays, whoever calls it.

Per-IP limits do not bound a bill: callers rotate addresses and the source is
public. ``PAID_REQUESTS_PER_DAY`` is one deployment-wide counter for requests
that reach a real backend; ``PAID_REQUESTS_REQUIRE_ORIGIN`` refuses billed
requests that carry no browser ``Origin``. Stub models are never counted.
"""

from __future__ import annotations

import json

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from ....._hf_spaces_proxy import app

ORIGIN = "https://scikit-plots.github.io"


def _chat(model: str) -> dict:
    return {
        "contract": "scikitplot-chat-v1",
        "model": model,
        "user_message": "hello",
        "context": {"page_text": "", "page_descriptor": "Spend guard"},
        "max_tokens": 64,
        "stream": False,
    }


@pytest.fixture
def billed(monkeypatch):
    """A fake real backend: every call that reaches it is recorded."""
    calls: list[str] = []

    async def fake_forward(upstream_body, *, structured_body=None, **_kwargs):
        calls.append("forward")
        return JSONResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(app, "_forward", fake_forward)
    monkeypatch.setattr(app, "_SHARED_RATE_LIMITER", None)
    monkeypatch.setattr(app, "RATE_LIMIT_BACKEND", "local")
    monkeypatch.setattr(app, "CHAT_RATE_LIMIT_PER_HOUR", 10_000)
    monkeypatch.setattr(app._RESOURCE_EXECUTOR_REGISTRY, "execution_state", lambda _name: "disabled")
    monkeypatch.setattr(app, "_resource_adapter_name_for_model", lambda model: "")
    app._paid_rl.clear()
    app._chat_rl.clear()
    yield calls
    app._paid_rl.clear()


def _post(client, model, *, origin=ORIGIN, path="/v1/chat/completions"):
    headers = {"Origin": origin} if origin else {}
    return client.post(path, json=_chat(model), headers=headers)


def test_defaults_change_nothing(billed, monkeypatch):
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 0)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", False)
    with TestClient(app.app) as client:
        for _ in range(5):
            assert _post(client, app.DEFAULT_MODEL, origin="").status_code == 200
        health = client.get("/health").json()["capabilities"]["spend_guard"]
    assert len(billed) == 5
    assert health == {
        "daily_cap": None,
        "require_origin": False,
        "window_seconds": 86_400,
        "scope": "deployment",
    }


def test_the_daily_cap_is_shared_by_every_caller(billed, monkeypatch):
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 2)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", False)
    addresses = iter(["198.51.100.1", "198.51.100.2", "198.51.100.3", "198.51.100.4"])
    monkeypatch.setattr(app, "_client_ip", lambda _request: next(addresses))
    with TestClient(app.app) as client:
        first = _post(client, app.DEFAULT_MODEL)
        second = _post(client, app.DEFAULT_MODEL, path="/")
        third = _post(client, app.DEFAULT_MODEL)
        health = client.get("/health").json()["capabilities"]["spend_guard"]
    assert [first.status_code, second.status_code, third.status_code] == [200, 200, 429]
    assert "stub/" in third.json()["detail"]
    assert third.headers["retry-after"] == "3600"
    assert len(billed) == 2  # the refused call never reached the backend
    assert health["daily_cap"] == 2


def test_stub_models_never_count_and_still_work_after_the_cap(billed, monkeypatch):
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 1)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", True)
    with TestClient(app.app) as client:
        for _ in range(3):
            assert _post(client, "stub/echo", origin="").status_code == 200
        assert _post(client, app.DEFAULT_MODEL).status_code == 200
        assert _post(client, app.DEFAULT_MODEL).status_code == 429
        assert _post(client, "stub/echo").status_code == 200
    assert len(billed) == 1


def test_require_origin_refuses_scripted_billed_calls(billed, monkeypatch):
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 0)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", True)
    with TestClient(app.app) as client:
        scripted = _post(client, app.DEFAULT_MODEL, origin="")
        foreign = _post(client, app.DEFAULT_MODEL, origin="https://my-fork.readthedocs.io")
        own = _post(client, app.DEFAULT_MODEL)
        health = client.get("/health")
    assert scripted.status_code == 403
    assert "own proxy" in scripted.json()["detail"]
    assert foreign.status_code == 403  # the CORS guard, before any work
    assert own.status_code == 200
    assert health.status_code == 200  # discovery stays open
    assert len(billed) == 1


def test_document_generation_counts_against_the_same_cap(billed, monkeypatch):
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 1)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", False)
    monkeypatch.setattr(app, "_document_generation_rl", {})
    with TestClient(app.app) as client:
        assert _post(client, app.DEFAULT_MODEL).status_code == 200
        doc = client.post(
            "/v1/document",
            headers={"Origin": ORIGIN},
            content=json.dumps(
                {
                    "contract": "assistant.document-generation-request.v1",
                    "format": "markdown",
                    "title": "T",
                    "prompt": "Write one line.",
                    "selected_model": app.DEFAULT_MODEL,
                }
            ),
        )
    assert doc.status_code == 429, doc.text
    assert len(billed) == 1


def test_a_diagnostic_image_generator_is_not_billed(billed, monkeypatch):
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 1)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", True)
    monkeypatch.setattr(app, "_paid_rl", {app._PAID_IDENTITY: (1, 10**12)})
    monkeypatch.setattr(app, "_provider_artifact_rl", {})
    body = {
        "contract": "scikitplot-provider-artifact-output-v1",
        "generator_id": "stub/generated-png",
        "kind": "image",
        "prompt": "a square",
        "mime_type": "image/png",
        "options": {},
    }
    with TestClient(app.app) as client:
        if not any(s.id == "stub/generated-png" for s in app._PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs()):
            pytest.skip("this deployment registers no stub image generator")
        response = client.post("/v1/image", json=body)  # no Origin, cap used up
    assert response.status_code == 200, response.text[:200]


@pytest.mark.parametrize(
    ("env", "cap", "origin"),
    [
        ({}, 0, False),
        ({"PAID_REQUESTS_PER_DAY": "500", "PAID_REQUESTS_REQUIRE_ORIGIN": "true"}, 500, True),
        ({"PAID_REQUESTS_PER_DAY": "-3", "PAID_REQUESTS_REQUIRE_ORIGIN": "no"}, 0, False),
        ({"PAID_REQUESTS_PER_DAY": "not-a-number"}, 0, False),
        ({"PAID_REQUESTS_PER_DAY": "99999999999"}, 10_000_000, False),
    ],
    ids=["unset", "set", "negative", "garbage", "clamped"],
)
def test_settings_are_parsed_and_bounded(env, cap, origin):
    import os
    import subprocess
    import sys

    from ...._paths import RUNTIME_ROOT

    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PAID_REQUESTS_", "BACKEND_", "ALLOWED_", "PROVIDER_ARTIFACT_"))
    }
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app; print(app.PAID_REQUESTS_PER_DAY, app.PAID_REQUESTS_REQUIRE_ORIGIN)",
        ],
        cwd=RUNTIME_ROOT / "_hf_spaces_proxy",
        env={**clean, "HF_TOKEN": "hf_test", **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == f"{cap} {origin}"
