# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Tests of ``space_owner.py``: making an owner token and checking a Space.

Notes
-----
**Developer.** The script is loaded from its file under a private name. Its
network function is replaced by recorded answers, so no test reaches a Space;
the token rule it applies is the runtime's own ``_paid_access`` module.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from ._paths import MAINTENANCE_ROOT

#: Located through the tests' path authority, never by counting parents.
SOURCE = MAINTENANCE_ROOT / "_maintenance" / "tools" / "space_owner.py"
BASE = "https://scikit-plots-ai.hf.space"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("_test_space_owner", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)
    sys.modules.pop("_space_owner_paid_access", None)


@pytest.fixture(scope="module")
def good(tool):
    return tool.new_token()


def space(health=200, anonymous=401, owner=200, body=None, accepts=None):
    """Recorded Space: answers per route; ``accepts`` is the token it holds."""
    calls = []

    def request(method, url, headers):
        calls.append((method, url, dict(headers)))
        if url.endswith("/health"):
            return health, {"ok": True} if health == 200 else None
        auth = headers.get("Authorization")
        if auth is None:
            return anonymous, None
        if accepts is not None and auth != f"Bearer {accepts}":
            return 401, None
        return owner, body if body is not None else {"mode": "window", "state": "standby"}

    request.calls = calls
    return request


def steps_of(tool, request, token):
    return tool.check(BASE, token, request, "https://huggingface.co/spaces/x/y/settings")


def test_new_token_meets_the_server_rule(tool):
    token = tool.new_token()
    assert len(token) >= 32
    assert len(set(token)) >= 12
    assert tool.token_problems(token) == []
    assert tool.new_token() != token


@pytest.mark.parametrize(
    ("token", "code"),
    [
        ("short", "PROXY_ADMIN_TOKEN_TOO_SHORT"),
        ("ab" * 20, "PROXY_ADMIN_TOKEN_TOO_SIMPLE"),
        ("", "PAID_ACCESS_NO_OWNER_TOKEN"),
    ],
)
def test_token_rule_is_the_servers(tool, token, code):
    assert code in tool.token_problems(token)


def test_all_good(tool, good):
    request = space(accepts=good, body={"mode": "window", "state": "open", "remaining_seconds": 900})
    steps = steps_of(tool, request, good)
    assert [s["ok"] for s in steps] == [True, True, True, True]
    assert steps[-1]["said"] == "mode window, state open, 15 min left"


@pytest.mark.parametrize(
    ("answers", "failed_step", "hint"),
    [
        ({"health": 0}, "Space answers /health", "asleep"),
        ({"health": 503}, "Space answers /health", "asleep"),
        ({"anonymous": 404}, "Owner control is configured", "PROXY_ADMIN_TOKEN"),
        ({"anonymous": 429}, "Owner control is configured", "Restart"),
        ({"anonymous": 200}, "Owner control is configured", "not be an AI proxy"),
        ({"owner": 429}, "The Space accepts your token", "locked"),
        ({"owner": 500}, "The Space accepts your token", "logs"),
    ],
)
def test_each_stop_says_what_to_do(tool, good, answers, failed_step, hint):
    steps = steps_of(tool, space(**answers), good)
    assert steps[-1]["step"] == failed_step
    assert steps[-1]["ok"] is False
    assert hint in steps[-1]["fix"]


def test_a_different_token_is_named_as_such(tool, good):
    steps = steps_of(tool, space(accepts=tool.new_token()), good)
    assert steps[-1]["said"] == "HTTP 401"
    assert "different token" in steps[-1]["fix"]


def test_no_local_token_stops_before_sending_anything_with_auth(tool):
    request = space()
    steps = steps_of(tool, request, None)
    assert steps[-1]["step"] == "Your token is set locally"
    assert all("Authorization" not in h for _m, _u, h in request.calls)


def test_a_malformed_local_token_is_never_sent(tool):
    request = space()
    steps = steps_of(tool, request, "short")
    assert "PROXY_ADMIN_TOKEN_TOO_SHORT" in steps[-1]["said"]
    assert all("Authorization" not in h for _m, _u, h in request.calls)


def test_the_token_goes_only_to_the_owner_route(tool, good):
    request = space(accepts=good)
    steps_of(tool, request, good)
    with_auth = [u for _m, u, h in request.calls if "Authorization" in h]
    assert with_auth == [f"{BASE}/admin/paid-access"]


@pytest.mark.parametrize(
    ("space_id", "url"),
    [
        ("scikit-plots/ai", "https://scikit-plots-ai.hf.space"),
        ("Me/My_Space", "https://me-my-space.hf.space"),
        ("org/name.v2", "https://org-name-v2.hf.space"),
    ],
)
def test_space_url(tool, space_id, url):
    assert tool.space_url(space_id) == url


@pytest.mark.parametrize("bad", ["ai", "a/b/c", "../x", "a/", "/b", "a b/c"])
def test_bad_space_names(tool, bad):
    with pytest.raises(tool.OwnerError):
        tool.space_url(bad)


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://scikit-plots-ai.hf.space", True),
        ("https://scikit-plots-ai.hf.space/", True),
        ("http://127.0.0.1:7860", True),
        ("http://localhost:8787", True),
        ("http://[::1]:7860", True),
        ("http://scikit-plots-ai.hf.space", False),
        ("https://scikit-plots-ai.hf.space/admin", False),
        ("https://user:pw@scikit-plots-ai.hf.space", False),
        ("ftp://scikit-plots-ai.hf.space", False),
        ("https://x.hf.space?a=1", False),
    ],
)
def test_where_the_token_may_go(tool, url, ok):
    if ok:
        assert tool.check_base_url(url) == url.rstrip("/")
    else:
        with pytest.raises(tool.OwnerError):
            tool.check_base_url(url)


def test_cli_check_reads_the_token_from_the_environment_only(tool, good, capsys):
    request = space(accepts=good)
    assert tool.main(["check"], request=request, environ={"PROXY_ADMIN_TOKEN": f" {good}\n"}) == 0
    out = capsys.readouterr().out
    assert "[ok]  The Space accepts your token" in out
    assert good not in out
    with pytest.raises(SystemExit):
        tool.main(["check", "--token", good], request=request, environ={})


def test_cli_json_and_exit_codes(tool, good, capsys):
    assert tool.main(["check", "--json"], request=space(anonymous=404), environ={}) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["space"] == BASE
    assert data["steps"][-1]["ok"] is False
    assert tool.main(["check", "--url", "http://example.org"], request=space(), environ={}) == 2


def test_cli_new_prints_the_token_alone_on_stdout(tool, capsys):
    assert tool.main(["new", "--space", "me/space"]) == 0
    captured = capsys.readouterr()
    token = captured.out.strip()
    assert tool.token_problems(token) == []
    assert "https://huggingface.co/spaces/me/space/settings" in captured.err
    assert "secret" in captured.err
    assert token not in captured.err
