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

from ......_hf_spaces_proxy._space import _server as app
from ......_hf_spaces_proxy._space._utils._paid_access import (
    PaidAccessGate,
    PaidAccessSettings,
    token_digest,
)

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
    monkeypatch.setattr(
        app._RESOURCE_EXECUTOR_REGISTRY, "execution_state", lambda _name: "disabled"
    )
    monkeypatch.setattr(app, "_resource_adapter_name_for_model", lambda model: "")
    # These cases are about the cap and the Origin rule: billed access is open.
    monkeypatch.setattr(
        app, "_PAID_ACCESS", PaidAccessGate(PaidAccessSettings("open", b"", 240, 0))
    )
    app._paid_rl.clear()
    app._chat_rl.clear()
    yield calls
    app._paid_rl.clear()


def _post(client, model, *, origin=ORIGIN, path="/v1/chat/completions"):
    headers = {"Origin": origin} if origin else {}
    return client.post(path, json=_chat(model), headers=headers)


def test_defaults_refuse_scripts_and_pause_real_models(billed, monkeypatch):
    """Defaults: no daily cap, Origin required, and standby until the owner opens a window."""
    settings, problems = PaidAccessSettings.from_environ({})
    assert (settings.mode, settings.token_digest) == ("window", b"")
    assert problems == ["PAID_ACCESS_NO_OWNER_TOKEN"]
    monkeypatch.setattr(app, "_PAID_ACCESS", PaidAccessGate(settings))
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 0)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", True)
    with TestClient(app.app) as client:
        scripted = _post(client, app.DEFAULT_MODEL, origin="")
        paused = _post(client, app.DEFAULT_MODEL)
        stub = _post(client, "stub/echo")
        health = client.get("/health").json()["capabilities"]["spend_guard"]
    assert scripted.status_code == 403
    assert paused.status_code == 503 and "standby" in paused.json()["detail"]
    assert stub.status_code == 200
    assert billed == []  # nothing reached the backend
    assert health == {
        "daily_cap": None,
        "require_origin": True,
        "window_seconds": 86_400,
        "scope": "deployment",
        "access": {"mode": "window", "state": "standby"},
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
        foreign = _post(
            client, app.DEFAULT_MODEL, origin="https://my-fork.readthedocs.io"
        )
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
        if not any(
            s.id == "stub/generated-png"
            for s in app._PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs()
        ):
            pytest.skip("this deployment registers no stub image generator")
        response = client.post("/v1/image", json=body)  # no Origin, cap used up
    assert response.status_code == 200, response.text[:200]


@pytest.mark.parametrize(
    ("env", "cap", "origin"),
    [
        ({}, 0, True),
        (
            {"PAID_REQUESTS_PER_DAY": "500", "PAID_REQUESTS_REQUIRE_ORIGIN": "true"},
            500,
            True,
        ),
        (
            {"PAID_REQUESTS_PER_DAY": "-3", "PAID_REQUESTS_REQUIRE_ORIGIN": "no"},
            0,
            False,
        ),
        ({"PAID_REQUESTS_PER_DAY": "not-a-number"}, 0, True),
        (
            {
                "PAID_REQUESTS_PER_DAY": "99999999999",
                "PAID_REQUESTS_REQUIRE_ORIGIN": "false",
            },
            10_000_000,
            False,
        ),
    ],
    ids=["unset", "set", "negative", "garbage", "clamped"],
)
def test_settings_are_parsed_and_bounded(env, cap, origin):
    import os
    import subprocess
    import sys

    from ....._paths import RUNTIME_ROOT

    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("PAID_REQUESTS_", "BACKEND_", "ALLOWED_", "PROVIDER_ARTIFACT_")
        )
    }
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from _space import _server as app; print(app.PAID_REQUESTS_PER_DAY, app.PAID_REQUESTS_REQUIRE_ORIGIN)",
        ],
        cwd=RUNTIME_ROOT / "_hf_spaces_proxy",
        env={**clean, "HF_TOKEN": "hf_test", **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == f"{cap} {origin}"


OWNER_TOKEN = "o" * 40


@pytest.fixture
def owned(billed, monkeypatch):
    """A window-mode deployment with an owner token, cap off, Origin required."""
    monkeypatch.setattr(
        app,
        "_PAID_ACCESS",
        PaidAccessGate(PaidAccessSettings("window", token_digest(OWNER_TOKEN), 60, 0)),
    )
    monkeypatch.setattr(app, "PAID_REQUESTS_PER_DAY", 0)
    monkeypatch.setattr(app, "PAID_REQUESTS_REQUIRE_ORIGIN", True)
    monkeypatch.setattr(app, "_owner_rl", {})
    return billed


def _owner(client, method="get", token=OWNER_TOKEN, json_body=None, origin=None):
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    if origin:
        headers["Origin"] = origin
    if method == "get":
        return client.get("/admin/paid-access", headers=headers)
    return client.post("/admin/paid-access", headers=headers, json=json_body)


def test_the_owner_opens_and_closes_billed_access(owned, caplog):
    with TestClient(app.app) as client:
        assert _post(client, app.DEFAULT_MODEL).status_code == 503
        opened = _owner(client, "post", json_body={"minutes": 15})
        during = _post(client, app.DEFAULT_MODEL)
        status = _owner(client)
        closed = _owner(client, "post", json_body={"minutes": 0})
        after = _post(client, app.DEFAULT_MODEL)
    assert opened.status_code == 200 and opened.json()["state"] == "active"
    assert 0 < opened.json()["remaining_seconds"] <= 15 * 60
    assert during.status_code == 200
    assert status.json()["counts"] == {"chat.admitted": 1, "chat.refused": 1}
    assert closed.json()["state"] == "standby"
    assert after.status_code == 503
    assert len(owned) == 1
    text = caplog.text + opened.text + status.text + closed.text
    assert OWNER_TOKEN not in text


@pytest.mark.parametrize("token", [None, "", "wrong" * 10, "o" * 39])
def test_owner_routes_refuse_a_missing_or_wrong_token(owned, token):
    with TestClient(app.app) as client:
        response = _owner(client, "post", token=token, json_body={"minutes": 60})
        assert _post(client, app.DEFAULT_MODEL).status_code == 503  # still standby
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("scheme", ["Basic", "Token", "bearer-ish"])
def test_only_the_bearer_scheme_carries_the_token(owned, scheme):
    with TestClient(app.app) as client:
        response = client.post(
            "/admin/paid-access",
            headers={"Authorization": f"{scheme} {OWNER_TOKEN}"},
            json={"minutes": 5},
        )
    assert response.status_code == 401


@pytest.mark.parametrize(
    "body", [{"minutes": -1}, {"minutes": "15"}, {"minutes": True}, {"minute": 5}, [15]]
)
def test_owner_body_is_validated(owned, body):
    with TestClient(app.app) as client:
        assert _owner(client, "post", json_body=body).status_code == 422


def test_owner_control_absent_without_a_token(billed, monkeypatch):
    monkeypatch.setattr(
        app, "_PAID_ACCESS", PaidAccessGate(PaidAccessSettings("window", b"", 60, 0))
    )
    monkeypatch.setattr(app, "_owner_rl", {})
    with TestClient(app.app) as client:
        assert _owner(client).status_code == 404


def test_owner_attempts_are_rate_limited_per_address(owned, monkeypatch):
    monkeypatch.setattr(
        app, "PROXY_ADMIN_RATE_LIMIT_PER_HOUR", 20
    )  # below the failure lock
    with TestClient(app.app) as client:
        codes = [
            _owner(client, token="bad" * 20).status_code
            for _ in range(app.PROXY_ADMIN_RATE_LIMIT_PER_HOUR)
        ]
        blocked = _owner(client)  # even the right token, once the address is over
    assert set(codes) == {401}
    assert blocked.status_code == 429


def test_failures_from_many_addresses_lock_owner_control(owned, monkeypatch):
    from ......_hf_spaces_proxy._space._utils._paid_access import LOCKOUT_FAILURES

    addresses = iter(f"203.0.113.{i}" for i in range(1, 250))
    monkeypatch.setattr(app, "_client_ip", lambda _request: next(addresses))
    with TestClient(app.app) as client:
        for _ in range(LOCKOUT_FAILURES):
            assert _owner(client, token="bad" * 20).status_code == 401
        locked = _owner(client)
    assert locked.status_code == 429 and "locked" in locked.json()["detail"]


def test_the_space_page_may_call_owner_routes_but_other_sites_may_not(owned):
    with TestClient(app.app) as client:
        same = _owner(
            client, "post", json_body={"minutes": 5}, origin="http://testserver"
        )
        foreign = _owner(
            client, "post", json_body={"minutes": 5}, origin="https://evil.example"
        )
    assert same.status_code == 200
    assert foreign.status_code == 403


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 120), ("30", 30), ("1", 10), ("999999", 3600), ("x", 120)],
)
def test_owner_rate_limit_is_configurable_and_bounded(raw, expected):
    import os
    import subprocess
    import sys

    from ....._paths import RUNTIME_ROOT

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PROXY_ADMIN_", "BACKEND_", "ALLOWED_"))
    }
    if raw is not None:
        env["PROXY_ADMIN_RATE_LIMIT_PER_HOUR"] = raw
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from _space import _server as app; print(app.PROXY_ADMIN_RATE_LIMIT_PER_HOUR)",
        ],
        cwd=RUNTIME_ROOT / "_hf_spaces_proxy",
        env={**env, "HF_TOKEN": "hf_test"},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == str(expected)


def test_root_answers_programs_with_json_and_browsers_with_the_page(owned):
    with TestClient(app.app) as client:
        as_json = client.get("/", headers={"Accept": "application/json"})
        any_type = client.get("/", headers={"Accept": "*/*"})
        page = client.get("/", headers={"Accept": "text/html,*/*;q=0.8"})
        forced = client.get("/?format=json", headers={"Accept": "text/html"})
    assert as_json.headers["content-type"].startswith("application/json")
    assert any_type.json()["capabilities"]["generation_catalog"]
    assert forced.headers["content-type"].startswith("application/json")
    assert page.status_code == 200 and page.headers["content-type"].startswith(
        "text/html"
    )
    csp = page.headers["content-security-policy"]
    nonce = csp.split("'nonce-", 1)[1].split("'", 1)[0]
    assert f'<script nonce="{nonce}">' in page.text
    assert "accept" in page.headers["vary"].lower()
    assert "accept" in as_json.headers["vary"].lower()  # caches keep the two apart
    assert page.headers["cache-control"] == "no-store"
    assert "Real models are paused" in page.text
    assert OWNER_TOKEN not in page.text


def test_two_pages_never_share_a_nonce(owned):
    with TestClient(app.app) as client:
        a = client.get("/", headers={"Accept": "text/html"}).headers[
            "content-security-policy"
        ]
        b = client.get("/", headers={"Accept": "text/html"}).headers[
            "content-security-policy"
        ]
    assert a != b


def test_the_settings_report_is_for_the_owner_only(owned, monkeypatch):
    monkeypatch.setattr(app, "_local_dev_origins", ["http://127.0.0.1:8000"])
    with TestClient(app.app) as client:
        anonymous = client.get("/admin/settings-report")
        report = client.get(
            "/admin/settings-report", headers={"Authorization": f"Bearer {OWNER_TOKEN}"}
        )
    assert anonymous.status_code == 401
    rows = report.json()["settings"]
    assert rows[0] == {
        "name": "LOCAL_DEV_ORIGINS",
        "value": "1",
        "level": "critical",
        "note": "loopback sites may use this deployment: remove on production",
    }
    assert "127.0.0.1" not in report.text and OWNER_TOKEN not in report.text


def _big_chat(model: str, size: int) -> dict:
    body = _chat(model)
    body["context"]["page_text"] = "x" * size
    return body


def test_standby_reads_no_large_chat_body(owned, monkeypatch):
    monkeypatch.setattr(app, "STANDBY_MAX_REQUEST_BYTES", 64 * 1024)
    with TestClient(app.app) as client:
        small_stub = client.post(
            "/v1/chat/completions", json=_chat("stub/echo"), headers={"Origin": ORIGIN}
        )
        big = client.post(
            "/v1/chat/completions",
            json=_big_chat("stub/echo", 200 * 1024),
            headers={"Origin": ORIGIN},
        )
    assert small_stub.status_code == 200
    assert big.status_code == 413 and "paused" in big.json()["detail"]
    assert owned == []


def test_an_open_window_restores_the_normal_body_limit(owned, monkeypatch):
    monkeypatch.setattr(app, "STANDBY_MAX_REQUEST_BYTES", 64 * 1024)
    with TestClient(app.app) as client:
        _owner(client, "post", json_body={"minutes": 5})
        big = client.post(
            "/v1/chat/completions",
            json=_big_chat(app.DEFAULT_MODEL, 200 * 1024),
            headers={"Origin": ORIGIN},
        )
    assert big.status_code != 413
    assert len(owned) <= 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 1024 * 1024), ("1", 64 * 1024), ("2000000", 2_000_000), ("x", 1024 * 1024)],
)
def test_standby_body_cap_is_configurable_and_bounded(raw, expected):
    import os
    import subprocess
    import sys

    from ....._paths import RUNTIME_ROOT

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("STANDBY_", "BACKEND_", "ALLOWED_"))
    }
    if raw is not None:
        env["STANDBY_MAX_REQUEST_BYTES"] = raw
    out = subprocess.run(
        [sys.executable, "-c", "from _space import _server as app; print(app.STANDBY_MAX_REQUEST_BYTES)"],
        cwd=RUNTIME_ROOT / "_hf_spaces_proxy",
        env={**env, "HF_TOKEN": "hf_test"},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert out.stdout.strip().splitlines()[-1] == str(expected)


def test_standby_caps_every_multipart_limit(owned, monkeypatch):
    """Uploads are bounded in standby too, before a byte of a file is kept."""
    seen: list[dict] = []

    async def fake_parse(request, **limits):
        seen.append(limits)
        raise app.ResourceTransportError("stop here")

    monkeypatch.setattr(app, "parse_resource_chat_request", fake_parse)
    monkeypatch.setattr(app, "STANDBY_MAX_REQUEST_BYTES", 64 * 1024)
    with TestClient(app.app) as client:
        client.post(
            "/v1/chat/completions",
            headers={"Origin": ORIGIN},
            files={"file": ("a.txt", b"y", "text/plain")},
        )
        _owner(client, "post", json_body={"minutes": 5})
        client.post(
            "/v1/chat/completions",
            headers={"Origin": ORIGIN},
            files={"file": ("a.txt", b"y", "text/plain")},
        )
    standby, active = seen
    for key in ("max_request_bytes", "max_file_bytes", "max_resource_bytes"):
        assert standby[key] == 64 * 1024
    assert active["max_request_bytes"] == app.RESOURCE_MAX_REQUEST_BYTES
    assert active["max_file_bytes"] == app.RESOURCE_MAX_FILE_BYTES
