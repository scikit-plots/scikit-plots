"""AI Learn publication goes to the calling site's own target, or nowhere."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from ....._paths import RUNTIME_ROOT

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"

from ......_hf_spaces_proxy._space import _server as proxy
from ......_hf_spaces_proxy._space._utils import _site_profiles as sp
from ......_hf_spaces_proxy._space._utils._availability import RefusalBoard
from ......_hf_spaces_proxy._space._utils._learn_publication import policy_for_target
from ......_hf_spaces_proxy._space._utils._shared_logic import (
    DEFAULT_AI_LEARN_PUBLICATION_TARGETS as TARGETS,
)

MAIN = "https://scikit-plots.github.io"
LEARN = "https://scikit-plots-learn.readthedocs.io"
TEMPLATE = "https://sphinx-ai-learn-template.readthedocs.io"


def overview_request():
    return {
        "contract": "learn.publication-request.v1",
        "action": "publish",
        "draft": {
            "contract": "learn.page-overview-draft.v1",
            "body": "Reviewed overview.",
            "model": "stub/test",
            "generated_at": "2026-12-21T00:00:00.000Z",
            "base_revision": "tree-0123456789abcdef",
            "profile": {},
            "contexts": [],
            "source_ids": [],
            "guidance": "",
        },
        "base_revision": "tree-0123456789abcdef",
        "subject_id": "topic-example",
    }


class FakeGitHub:
    """Record workflow dispatches instead of sending them."""

    def __init__(self):
        self.calls = []
        self.status = 204

    async def post(self, url, *, headers, content, timeout):
        self.calls.append((url, json.loads(content)))
        return httpx.Response(self.status, request=httpx.Request("POST", url))


def _policy(target, site_id, mode="github", **override):
    return policy_for_target(TARGETS[target], site_id=site_id, mode=mode, **override)


@pytest.fixture
def github(monkeypatch):
    """Publication in github mode for every shipped site, plus the template."""
    fake = FakeGitHub()
    policies = {
        "scikit-plots-learn": _policy("github-learn-ai", "scikit-plots-learn"),
        "sphinx-ai-learn-template": _policy(
            "github-template-ai", "sphinx-ai-learn-template"
        ),
    }
    monkeypatch.setattr(proxy, "AI_LEARN_SITE_POLICIES", policies)
    monkeypatch.setattr(proxy, "AI_LEARN_GITHUB_TOKEN", "test-token")
    monkeypatch.setattr(proxy, "_http_client", fake)
    proxy._learn_publication_rl.clear()
    yield fake
    proxy._learn_publication_rl.clear()


def _post(origin, body=None):
    headers = {"Content-Type": "application/json"}
    if origin is not None:
        headers["Origin"] = origin
    return TestClient(proxy.app).post(
        "/v1/learn",
        content=json.dumps(body or overview_request()),
        headers=headers,
    )


def _get(origin):
    headers = {} if origin is None else {"Origin": origin}
    return TestClient(proxy.app).get("/v1/learn", headers=headers)


# --- the shipped configuration ---------------------------------------------------


def test_each_shipped_site_publishes_to_its_own_repository():
    destinations = {
        site: (p.repository, p.draft_pull_requests)
        for site, p in proxy.AI_LEARN_SITE_POLICIES.items()
    }
    # The API documentation (scikit-plots) has no AI Learn, so it never publishes.
    assert destinations == {
        "scikit-plots-learn": ("scikit-plots/learn", False),
        "sphinx-ai-learn-template": ("scikit-plots/sphinx-ai-learn-template", True),
    }


def test_every_publication_target_is_a_valid_policy():
    for target_id in TARGETS:
        assert _policy(target_id, "probe").target_id == target_id


# --- GET answers for the calling site -------------------------------------------


def test_capability_names_the_calling_sites_destination(github):
    learn, template = _get(LEARN), _get(TEMPLATE)
    assert learn.status_code == template.status_code == 200
    # Each site gets its own answer, so no cache may reuse one.
    assert learn.headers["cache-control"] == template.headers["cache-control"] == "no-store"
    assert (learn.json()["repository"], learn.json()["draft_pull_requests"]) == (
        "scikit-plots/learn",
        False,
    )
    assert (template.json()["repository"], template.json()["draft_pull_requests"]) == (
        "scikit-plots/sphinx-ai-learn-template",
        True,
    )


def test_capability_of_a_site_that_does_not_publish_names_no_destination(monkeypatch):
    policies = dict(proxy.AI_LEARN_SITE_POLICIES)
    del policies["sphinx-ai-learn-template"]
    monkeypatch.setattr(proxy, "AI_LEARN_SITE_POLICIES", policies)
    doc = _get(TEMPLATE).json()
    assert (doc["site_id"], doc["enabled"], doc["reason"]) == (
        "sphinx-ai-learn-template",
        False,
        "site-publication-off",
    )
    assert "repository" not in doc


def test_an_origin_outside_the_allow_list_is_refused_before_publication():
    assert _get("https://unknown.example.test").status_code == 403
    assert _post("https://unknown.example.test").status_code == 403


@pytest.mark.parametrize(
    "origin",
    [None, "https://allowed-without-profile.example.test"],
    ids=["no-origin", "allowed-origin-without-profile"],
)
def test_capability_without_a_site_profile(origin, monkeypatch, github):
    # An operator may allow an origin (ALLOWED_ORIGINS) without giving it a
    # site profile; it can read the capability but never publish.
    monkeypatch.setattr(proxy, "_allowed_origins", [*proxy._allowed_origins, origin])
    doc = _get(origin).json()
    assert (doc["site_id"], doc["enabled"], doc["reason"]) == (
        None,
        False,
        "site-not-configured",
    )
    assert _post(origin).status_code == 403
    assert github.calls == []


def test_the_api_documentation_site_cannot_publish(monkeypatch):
    # Shipped policies, not the fixture: scikit-plots.github.io has no AI Learn.
    fake = FakeGitHub()
    monkeypatch.setattr(proxy, "_http_client", fake)
    monkeypatch.setattr(proxy, "AI_LEARN_GITHUB_TOKEN", "test-token")
    doc = _get(MAIN).json()
    assert (doc["site_id"], doc["enabled"], doc["reason"]) == (
        "scikit-plots",
        False,
        "site-publication-off",
    )
    assert _post(MAIN).status_code == 403
    assert fake.calls == []


# --- POST dispatches only to the calling site's target ---------------------------


def test_each_site_dispatches_to_its_own_repository(github):
    template, learn = _post(TEMPLATE), _post(LEARN)
    assert template.status_code == learn.status_code == 200, template.text
    (template_url, template_body), (learn_url, learn_body) = github.calls
    assert template_url == (
        "https://api.github.com/repos/scikit-plots/sphinx-ai-learn-template"
        "/actions/workflows/ai-learn-publish.yml/dispatches"
    )
    assert learn_url == (
        "https://api.github.com/repos/scikit-plots/learn"
        "/actions/workflows/ai-learn-publish.yml/dispatches"
    )
    # The same reviewed request is the same request everywhere.
    assert template_body["inputs"] == learn_body["inputs"]
    receipt = template.json()
    assert receipt["contract"] == "learn.publication-receipt.v1"
    assert (receipt["site_id"], receipt["target"], receipt["draft_pull_requests"]) == (
        "sphinx-ai-learn-template",
        "github-template-ai",
        True,
    )
    assert receipt["repository"] == "scikit-plots/sphinx-ai-learn-template"


def test_a_site_whose_publication_is_off_dispatches_nothing(github, monkeypatch):
    policies = dict(proxy.AI_LEARN_SITE_POLICIES)
    del policies["sphinx-ai-learn-template"]
    monkeypatch.setattr(proxy, "AI_LEARN_SITE_POLICIES", policies)
    response = _post(TEMPLATE)
    assert response.status_code == 403
    assert "not enabled for this site" in response.json()["detail"]
    assert github.calls == []


def test_a_request_from_no_known_site_dispatches_nothing(github):
    response = _post(None)
    assert response.status_code == 403
    assert "configured site" in response.json()["detail"]
    assert github.calls == []


def test_a_profile_override_redirects_only_that_site(github, monkeypatch):
    policies = dict(proxy.AI_LEARN_SITE_POLICIES)
    policies["sphinx-ai-learn-template"] = _policy(
        "github-template-ai",
        "sphinx-ai-learn-template",
        repository="someone/my-learn-site",
        branch="publish",
    )
    monkeypatch.setattr(proxy, "AI_LEARN_SITE_POLICIES", policies)
    assert _post(TEMPLATE).status_code == _post(LEARN).status_code == 200
    (clone_url, clone_body), (learn_url, learn_body) = github.calls
    assert "/repos/someone/my-learn-site/" in clone_url
    assert clone_body["ref"] == "publish"
    assert "/repos/scikit-plots/learn/" in learn_url
    assert learn_body["ref"] == "main"


def test_test_action_probes_the_calling_sites_workflow(github):
    response = _post(TEMPLATE, {"contract": "learn.publication-request.v1", "action": "test"})
    assert response.status_code == 200, response.text
    ((url, body),) = github.calls
    assert "/repos/scikit-plots/sphinx-ai-learn-template/" in url
    assert body == {"ref": "main", "inputs": {"operation": "test"}}


@pytest.fixture
def board(monkeypatch):
    refusals = RefusalBoard()
    monkeypatch.setattr(proxy, "_REFUSALS", refusals)
    return refusals


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refused_destination_is_explained_and_published_for_that_site_only(github, board, status):
    """The reported case: 403 on the template repository."""
    github.status = status
    reply = _post(TEMPLATE)
    assert reply.status_code == 502
    detail = reply.json()["detail"]
    assert "scikit-plots/sphinx-ai-learn-template" in detail and str(status) in detail
    assert "your draft is unchanged" in detail
    capability = _get(TEMPLATE).json()
    assert (capability["enabled"], capability["ready"]) == (True, False)
    assert capability["reason"] == "destination-refused"
    # Another site's repository is another permission.
    assert _get(LEARN).json()["ready"] is True
    # A fixed token works at once.
    github.status = 204
    assert _post(TEMPLATE).status_code == 200
    assert "reason" not in _get(TEMPLATE).json()


@pytest.mark.parametrize("status", [422, 429, 500])
def test_another_github_failure_is_not_held_against_the_destination(github, board, status):
    github.status = status
    assert str(status) in _post(TEMPLATE).json()["detail"]
    assert _get(TEMPLATE).json()["ready"] is True


KEYS = ("AI_LEARN_GITHUB_TOKEN", "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR")


@pytest.mark.parametrize("used", KEYS)
@pytest.mark.parametrize("action", ["publish", "test"])
def test_a_refusal_names_the_key_in_use_to_the_owner_only(
    github, board, monkeypatch, caplog, used, action
):
    """One key may serve every repository; the log must not name the other one."""
    (other,) = set(KEYS) - {used}
    monkeypatch.setattr(proxy, "AI_LEARN_GITHUB_TOKEN_ENV", used)
    github.status = 403
    test_body = {"contract": "learn.publication-request.v1", "action": "test"}
    with caplog.at_level("ERROR"):
        reply = _post(TEMPLATE, test_body if action == "test" else None)
    (line,) = [m for m in caplog.messages if "[LEARN_DISPATCH_REFUSED]" in m]
    assert used in line and other not in line
    assert "scikit-plots/sphinx-ai-learn-template" in line
    assert "Actions: read and write" in line
    assert "test-token" not in caplog.text
    # A reader sees neither the name of a secret nor its value.
    assert not any(word in reply.text for word in (*KEYS, "test-token"))


def test_an_expired_key_is_not_called_a_missing_permission(github, board, monkeypatch, caplog):
    """GitHub answers 401 to a key it does not know: no permission can fix that."""
    monkeypatch.setattr(proxy, "AI_LEARN_GITHUB_TOKEN_ENV", KEYS[1])
    github.status = 401
    with caplog.at_level("ERROR"):
        detail = _post(TEMPLATE).json()["detail"]
    (line,) = [m for m in caplog.messages if "[LEARN_DISPATCH_REFUSED]" in m]
    assert KEYS[1] in line and "expired" in line
    assert "Actions: read and write" not in line
    assert "does not accept" in detail and "not allowed" not in detail


def test_stub_mode_receipt_names_the_sites_destination(monkeypatch):
    monkeypatch.setattr(
        proxy,
        "AI_LEARN_SITE_POLICIES",
        {"sphinx-ai-learn-template": _policy(
            "github-template-ai", "sphinx-ai-learn-template", mode="stub"
        )},
    )
    proxy._learn_publication_rl.clear()
    receipt = _post(TEMPLATE).json()
    assert (receipt["mode"], receipt["state"], receipt["repository"]) == (
        "stub",
        "simulated",
        "scikit-plots/sphinx-ai-learn-template",
    )


# --- startup ------------------------------------------------------------------------


def test_profiles_build_one_policy_per_publishing_site():
    registry = sp.parse_site_profiles({
        "contract": "proxy.site-profiles.v1",
        "profiles": [
            {
                "site_id": "a",
                "origins": ["https://a.example.test"],
                "features": ["learn"],
                "capabilities": {"learn_publication": {
                    "target": "github-template-ai",
                    "repository": "someone/a-site",
                    "branch": "publish",
                }},
            },
            {
                "site_id": "b",
                "origins": ["https://b.example.test"],
                "features": ["learn"],
                "capabilities": {"learn_publication": False},
            },
        ],
    })
    policies = proxy._build_site_policies(registry)
    assert list(policies) == ["a"]
    assert (policies["a"].repository, policies["a"].default_branch) == (
        "someone/a-site",
        "publish",
    )


@pytest.mark.parametrize("used", KEYS)
def test_startup_says_what_the_key_in_use_must_reach(used):
    """Two sites that share a repository need it once; a site in stub mode needs none."""
    policies = {
        "learn": _policy("github-learn-ai", "learn"),
        "clone": _policy("github-template-ai", "clone", repository="someone/my-site"),
        "again": _policy("github-learn-ai", "again"),
        "stub": _policy("github-template-ai", "stub", mode="stub"),
    }
    notice = proxy._publication_key_notice(policies, used)
    assert notice.startswith(used)
    assert notice.endswith("on: scikit-plots/learn, someone/my-site")
    assert proxy._publication_key_notice({"stub": policies["stub"]}, used) == ""
    assert proxy._publication_key_notice(policies, "") == ""


def test_a_started_proxy_logs_what_its_shared_key_must_reach():
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env.pop("AI_LEARN_PUBLICATION_MODE", None)
    env[KEYS[1]] = "shared-test-token"
    proc = subprocess.run(
        [sys.executable, "-c", "from _space import _server"],
        cwd=PROXY, env=env, check=True, capture_output=True, text=True,
    )
    log = proc.stdout + proc.stderr
    (line,) = [x for x in log.splitlines() if "[LEARN_PUBLICATION_KEY]" in x]
    assert KEYS[1] in line and KEYS[0] not in line
    assert "scikit-plots/learn, scikit-plots/sphinx-ai-learn-template" in line
    assert "shared-test-token" not in log


@pytest.mark.parametrize("name", proxy.REMOVED_AI_LEARN_DESTINATION_ENVS)
def test_a_removed_destination_variable_stops_startup(name):
    with pytest.raises(RuntimeError, match=r"\[AI_LEARN_DESTINATION_ENV_REMOVED\]"):
        proxy._check_removed_destination_envs({name: "scikit-plots/learn"})
    proxy._check_removed_destination_envs({name: ""})  # empty means unset


def test_the_proxy_refuses_to_start_with_a_removed_variable():
    env = {**os.environ, "AI_LEARN_GITHUB_REPOSITORY": "scikit-plots/learn"}
    proc = subprocess.run(
        [sys.executable, "-c", "from _space import _server"],
        cwd=PROXY,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "AI_LEARN_DESTINATION_ENV_REMOVED" in proc.stderr
