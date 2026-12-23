from __future__ import annotations

from ....._paths import RUNTIME_ROOT

import json
import os
import subprocess
import sys

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"


def _probe(env_updates: dict[str, str | None]) -> dict[str, object]:
    env = os.environ.copy()
    for name in (
        "AI_LEARN_PUBLICATION_MODE",
        "AI_LEARN_GITHUB_TOKEN",
        "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR",
        "CONTRIBUTION_REVIEW_MODE",
        "RECORD_STORAGE",
        "RECORD_SITE",
    ):
        env.pop(name, None)
    for name, value in env_updates.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    code = (
        "import json; from _space import _server as app; "
        "print(json.dumps({"
        "'publication_mode': app.AI_LEARN_PUBLICATION_MODE,"
        "'publication_policy_modes': sorted({p.mode for p in app.AI_LEARN_SITE_POLICIES.values()}),"
        "'publication_ready': app._learn_publication_capability('scikit-plots-learn', app.AI_LEARN_SITE_POLICIES['scikit-plots-learn'])['ready'],"
        "'token_env': app.AI_LEARN_GITHUB_TOKEN_ENV,"
        "'contribution_review_mode': app.CONTRIBUTION_REVIEW_MODE,"
        "'records': {site: [store.target.id, *(copy.repository for copy in store.copies)]"
        " for site, store in app._RECORD_STORES._of_site.items()}"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROXY,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip())


def test_publication_and_contribution_review_defaults_are_current_policy():
    out = _probe({})
    assert out == {
        "publication_mode": "github",
        "publication_policy_modes": ["github"],
        "publication_ready": False,
        "token_env": "",
        "contribution_review_mode": "provider-pr",
        "records": {
            site: [
                "huggingface:scikit-plots/ai-assistant-contributions@main",
                "scikit-plots/ai-assistant-records",
            ]
            for site in ("scikit-plots", "scikit-plots-learn")
        },
    }


def test_publication_uses_mirror_token_only_as_ordered_fallback():
    out = _probe({"AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR": "mirror-test-token"})
    assert out["publication_ready"] is True
    assert out["token_env"] == "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR"


def test_dedicated_publication_token_has_precedence_over_fallback():
    out = _probe({
        "AI_LEARN_GITHUB_TOKEN": "dedicated-test-token",
        "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR": "mirror-test-token",
    })
    assert out["publication_ready"] is True
    assert out["token_env"] == "AI_LEARN_GITHUB_TOKEN"


def test_explicit_modes_override_defaults_and_invalid_review_mode_fails_closed():
    disabled = _probe({
        "AI_LEARN_PUBLICATION_MODE": "disabled",
        "CONTRIBUTION_REVIEW_MODE": "ledger",
    })
    assert disabled["publication_policy_modes"] == ["disabled"]
    assert disabled["contribution_review_mode"] == "ledger"

    invalid = _probe({"CONTRIBUTION_REVIEW_MODE": "typo"})
    assert invalid["contribution_review_mode"] == "ledger"


def test_the_registry_names_where_ai_learn_publishes_and_nothing_else():
    code = (
        "import json; from _space._utils import _shared_logic as s; "
        "registry=json.loads(s.DEFAULT_TARGET_REGISTRY); "
        "print(json.dumps({"
        "'all_ids':[t['id'] for t in registry],"
        "'publication':s.DEFAULT_AI_LEARN_PUBLICATION_TARGETS,"
        "'token_envs':list(s.DEFAULT_AI_LEARN_GITHUB_TOKEN_ENVS)"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROXY,
        env=os.environ.copy(),
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["all_ids"] == ["github-learn-ai", "github-template-ai"]
    learn = out["publication"]["github-learn-ai"]
    template = out["publication"]["github-template-ai"]
    assert (learn["repo"], learn["paths"]) == (
        "scikit-plots/learn",
        {"root": "docs/source", "prefix": "docs/source/learn-ai"},
    )
    assert (template["repo"], template["paths"]) == (
        "scikit-plots/sphinx-ai-learn-template",
        {"root": "docs", "prefix": "docs/learn-ai"},
    )
    # learn merges reviewed pull requests; the template keeps them as drafts.
    assert (learn["draft_pull_requests"], template["draft_pull_requests"]) == (
        False,
        True,
    )
    assert learn["max_body_bytes"] == template["max_body_bytes"] == 49152
    assert out["token_envs"] == [
        "AI_LEARN_GITHUB_TOKEN",
        "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR",
    ]


def test_sites_without_a_place_use_the_one_of_the_proxy():
    out = _probe({"RECORD_STORAGE": "huggingface, github", "RECORD_SITE": "https://github.com/lab/course"})
    assert out["records"][""] == ["huggingface:lab/course-records@main", "lab/course-records-backup"]
    assert len(out["records"]) == 3
    assert _probe({"RECORD_SITE": "https://github.com/lab/course"})["records"][""] == ["github:lab/course-records@main"]


def test_a_place_that_cannot_work_stops_the_start_with_what_to_write():
    code, env = "from _space import _server", {**os.environ, "RECORD_STORAGE": "codeberg:lab/answers"}
    failed = subprocess.run([sys.executable, "-c", code], cwd=PROXY, env=env, capture_output=True, text=True)
    assert failed.returncode
    assert "[RECORD_STORAGE_INVALID]: records: nothing can be proposed on Codeberg" in failed.stderr


def test_a_setting_that_is_not_read_any_more_is_named():
    code = "from _space import _server"
    env = {**os.environ, "RECORD_STORAGE_TARGETS": "[]", "HF_DATASET_TOKEN": "hf_never-shown"}
    started = subprocess.run([sys.executable, "-c", code], cwd=PROXY, env=env, capture_output=True, text=True, check=True)
    said = [line for line in (started.stdout + started.stderr).splitlines() if "RECORD_SETTINGS_REMOVED" in line]
    assert len(said) == 1
    assert "RECORD_STORAGE_TARGETS, HF_DATASET_TOKEN is not read" in said[0] and "RECORD_HF_TOKEN" in said[0]
    assert "never-shown" not in started.stdout + started.stderr


def _publication_rate_identity_probe(backend: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "RATE_LIMIT_BACKEND": backend,
        "RATE_LIMIT_IDENTITY_SECRET": "v71-publication-rate-secret-0123456789abcdef",
        "RATE_LIMIT_REDIS_URL": "rediss://localhost:6380/0",
    })
    code = r'''
import json
from _space import _server as app
class Client:
    host = "203.0.113.42"
class Request:
    client = Client()
    headers = {}
r = Request()
print(json.dumps({
  "publish": app._learn_publication_rate_identity(r, scope="learn-publication"),
  "test": app._learn_publication_rate_identity(r, scope="learn-publication-test"),
}))
'''
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROXY,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return json.loads(proc.stdout.strip())


def test_publication_rate_identity_is_opaque_and_scope_separated_in_local_and_shared_modes():
    for backend in ("local", "redis"):
        out = _publication_rate_identity_probe(backend)
        assert out["publish"] != out["test"]
        assert len(out["publish"]) == len(out["test"]) == 64
        assert "203.0.113.42" not in out["publish"]
        assert "203.0.113.42" not in out["test"]
