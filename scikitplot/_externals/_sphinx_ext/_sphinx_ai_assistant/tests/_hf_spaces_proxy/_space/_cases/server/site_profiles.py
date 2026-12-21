"""Site profiles at startup: the shipped registry, the route classes, refusals."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from ....._paths import RUNTIME_ROOT

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"

from ......_hf_spaces_proxy._space import _server as proxy
from ......_hf_spaces_proxy._space._utils import _site_profiles as sp


def _write(tmp_path, doc):
    path = tmp_path / "site_profiles.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_shipped_registry_is_loaded_at_startup():
    assert proxy.SITE_PROFILES_FILE == proxy.SITE_PROFILES_DEFAULT_FILE
    shipped = sp.load_site_profiles(proxy.SITE_PROFILES_DEFAULT_FILE)
    assert shipped == proxy.SITE_REGISTRY


def test_route_classes_cover_exactly_the_served_routes():
    served = proxy._served_routes(proxy.app.routes)
    assert served == set(proxy.ROUTE_CAPABILITY_CLASSES)
    assert set(proxy.ROUTE_CAPABILITY_CLASSES.values()) <= set(sp.ROUTE_CLASSES)


def test_every_capability_owns_at_least_one_route():
    # A capability with no route could be granted but never gated.
    used = set(proxy.ROUTE_CAPABILITY_CLASSES.values())
    assert set(sp.ROUTE_CLASSES) <= used


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        (("POST", "/v1/chat/completions"), "chat"),
        (("POST", "/v1/feedback"), "feedback"),
        (("POST", "/v1/feedback/review"), "contribute"),
        (("GET", "/v1/generated-artifacts/{artifact_id}"), "learn_generation"),
        (("GET", "/v1/learn"), "learn_publication"),
        (("GET", "/admin/settings-report"), "owner"),
        (("GET", "/v1/resource-capabilities"), "discovery"),
        (("HEAD", "/v1/share/{share_id}"), "share"),
    ],
)
def test_routes_that_are_easy_to_misfile(route, expected):
    assert proxy.ROUTE_CAPABILITY_CLASSES[route] == expected


def test_unclassified_route_stops_startup():
    served = proxy._served_routes(proxy.app.routes) | {("POST", "/v1/new-feature")}
    with pytest.raises(sp.SiteProfileError, match="POST /v1/new-feature"):
        sp.check_route_classes(served, proxy.ROUTE_CAPABILITY_CLASSES)


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ({"contract": "x", "profiles": []}, "registry.contract"),
        (
            {"contract": sp.CONTRACT, "profiles": [{
                "site_id": "docs", "origins": ["https://d.example"],
                "capabilities": {"feedback": {"routes": ["no-such-route"]}}}]},
            "route 'no-such-route' does not exist",
        ),
        (
            {"contract": sp.CONTRACT, "profiles": [{
                "site_id": "docs", "origins": ["https://d.example"],
                "capabilities": {"feedback": {"routes": ["scikit-plots-docs"]}}}]},
            "serves site 'scikit-plots'",
        ),
        (
            {"contract": sp.CONTRACT, "profiles": [{
                "site_id": "docs", "origins": ["https://d.example"],
                "capabilities": {"learn_publication": {"target": "hf-primary"}}}]},
            "not a learn-ai-publication target",
        ),
    ],
)
def test_invalid_registry_stops_startup_with_a_code(tmp_path, doc, message):
    path = _write(tmp_path, doc)
    with pytest.raises(RuntimeError, match=r"\[SITE_PROFILES_INVALID\]") as info:
        proxy._load_site_registry(path)
    assert message in str(info.value)


def test_disabled_feedback_still_checks_references(tmp_path, monkeypatch):
    # With review disabled the service has no route table; references are then
    # checked against the shipped one instead of being skipped.
    monkeypatch.setattr(
        proxy,
        "PAGE_FEEDBACK_SERVICE_CONFIG",
        dataclasses.replace(proxy.PAGE_FEEDBACK_SERVICE_CONFIG, routes=None),
    )
    assert proxy._load_site_registry(proxy.SITE_PROFILES_DEFAULT_FILE).profiles
    bad = _write(tmp_path, {"contract": sp.CONTRACT, "profiles": [{
        "site_id": "docs", "origins": ["https://d.example"],
        "capabilities": {"feedback": {"routes": ["no-such-route"]}}}]})
    with pytest.raises(RuntimeError, match="no-such-route"):
        proxy._load_site_registry(bad)


def test_site_profiles_file_replaces_the_registry_and_bad_files_stop_the_proxy(tmp_path):
    good = _write(tmp_path, {"contract": sp.CONTRACT, "profiles": [{
        "site_id": "only-learn", "origins": ["https://learn.example.org"],
        "features": ["learn"], "capabilities": {"learn_publication": False}}]})
    bad = tmp_path / "bad.json"
    bad.write_text('{"contract": "proxy.site-profiles.v1", "profiles": [{"site_id": "self"}]}',
                   encoding="utf-8")
    script = (
        "import json\n"
        "from _space import _server as s\n"
        "print(json.dumps([p.site_id for p in s.SITE_REGISTRY.profiles]))\n"
    )
    env = os.environ.copy()
    env["SITE_PROFILES_FILE"] = str(good)
    ok = subprocess.run(
        [sys.executable, "-c", script], cwd=PROXY, env=env, text=True,
        capture_output=True, check=True,
    )
    assert json.loads(ok.stdout.strip().splitlines()[-1]) == ["only-learn"]

    env["SITE_PROFILES_FILE"] = str(bad)
    failed = subprocess.run(
        [sys.executable, "-c", script], cwd=PROXY, env=env, text=True,
        capture_output=True, check=False,
    )
    assert failed.returncode != 0
    assert "[SITE_PROFILES_INVALID]" in failed.stderr


def test_startup_logs_counts_and_fingerprint_and_warns_on_local_dev(tmp_path):
    doc = {"contract": sp.CONTRACT, "profiles": [
        {"site_id": "secret-site-name", "origins": ["https://hidden.example.org"],
         "features": ["assistant"]},
        {"site_id": "dev-docs", "origins": ["http://127.0.0.1:8000"],
         "local_dev": True, "features": ["assistant"]},
    ]}
    path = _write(tmp_path, doc)
    env = os.environ.copy()
    env["SITE_PROFILES_FILE"] = str(path)
    done = subprocess.run(
        [sys.executable, "-c", "from _space import _server"], cwd=PROXY, env=env,
        text=True, capture_output=True, check=True,
    )
    out = done.stdout + done.stderr
    (loaded,) = [line for line in out.splitlines() if "[SITE_PROFILES_LOADED]" in line]
    assert sp.load_site_profiles(path).fingerprint() in loaded
    for secret in ("secret-site-name", "hidden.example.org", "dev-docs", "127.0.0.1"):
        assert secret not in loaded
    assert "[SITE_PROFILES_LOCAL_DEV]" in out


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("POST", "/", 405),  # GET / is the status document
        ("GET", "/openapi.json", 404),
        ("POST", "/v1/image-generations", 404),
        ("POST", "/v1/audio-generations", 404),
        ("GET", "/v1/audio-generations/job-1", 404),
        ("POST", "/v1/document-generations", 404),
        ("GET", "/v1/video-generations", 404),
        ("POST", "/v1/video-generations/job-1/cancel", 404),
        ("GET", "/v1/learn-publication", 404),
        ("POST", "/v1/learn-publication", 404),
    ],
)
def test_removed_routes_are_closed(method, path, status):
    # One address per operation: every route has one entry to gate and limit.
    client = TestClient(proxy.app)
    response = client.request(
        method, path, headers={"Origin": "https://scikit-plots.github.io"}, json={} if method == "POST" else None
    )
    assert response.status_code == status


def test_each_operation_has_one_address():
    # Two paths for one handler would let one of them miss a policy.
    seen = {}
    for route in proxy.app.routes:
        for method in getattr(route, "methods", None) or ():
            if method != "HEAD":
                seen.setdefault((method, route.endpoint), []).append(route.path)
    # The image artifact plane keeps two names: its cancel route hangs off the
    # second one. No other pair may appear.
    assert {k[1].__name__: v for k, v in seen.items() if len(v) > 1} == {
        "provider_artifact_output": ["/v1/artifacts/provider-output", "/v1/image"]
    }
