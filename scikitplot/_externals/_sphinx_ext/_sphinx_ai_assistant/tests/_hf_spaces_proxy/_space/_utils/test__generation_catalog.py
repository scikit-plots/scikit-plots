# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""The generation catalog: one answer per modality, derived from the capability document."""

from __future__ import annotations

import json
import random

import pytest
from fastapi.testclient import TestClient

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils._generation_catalog import (
    GENERATION_CATALOG_CONTRACT,
    MAX_BACKENDS,
    MODALITIES,
    build_generation_catalog,
)

_ROW_KEYS = {"modality", "state", "preferred", "backends", "depends_on", "endpoint", "reason"}
_BACKEND_KEYS = {"id", "provider", "model", "execution"}


def _caps(**overrides):
    caps = {
        "provider_artifact_output": {
            "endpoint": "/v1/image",
            "generators": [
                {"id": "stub-image", "provider": "stub", "model": "stub-png", "kind": "image", "diagnostic": True},
                {"id": "openai-image", "provider": "openai", "model": "gpt-image-2.6-flare", "kind": "image", "diagnostic": False},
                {"id": "stub-audio", "provider": "stub", "model": "stub-wav", "kind": "audio", "diagnostic": True},
            ],
        },
        "audio_generation": {"enabled": True, "endpoint": "/v1/audio", "reason": "renderer-configured"},
        "video_generation": {"enabled": True, "mode": "upstream", "endpoint": "/v1/video", "reason": "upstream-configured"},
        "document_generation": {"enabled": True, "endpoint": "/v1/document"},
    }
    caps.update(overrides)
    return caps


_TEXT = [
    {"id": "org/model-b", "provider": "huggingface", "test": False, "ready": True},
    {"id": "stub/mirror", "provider": "stub", "test": True, "ready": True},
    {"id": "org/model-a", "provider": "custom", "test": False},
]


def _by_modality(catalog):
    return {row["modality"]: row for row in catalog["modalities"]}


def test_each_modality_is_answered_once_in_a_fixed_order():
    catalog = build_generation_catalog(_caps(), _TEXT)
    assert catalog["contract"] == GENERATION_CATALOG_CONTRACT
    assert [row["modality"] for row in catalog["modalities"]] == list(MODALITIES)
    for row in catalog["modalities"]:
        assert set(row) == _ROW_KEYS
        assert all(set(b) == _BACKEND_KEYS for b in row["backends"])


def test_states_preferences_and_dependencies_follow_the_capability_document():
    rows = _by_modality(build_generation_catalog(_caps(), _TEXT))
    assert rows["text"]["state"] == "live"
    assert [b["id"] for b in rows["text"]["backends"]] == [r["id"] for r in _TEXT if not r["test"]] + ["stub/mirror"]
    assert rows["text"]["backends"][-1]["execution"] == "test"
    # A live renderer is preferred over a test one, as the whiteboard studio does.
    assert rows["image"]["state"] == "live"
    assert rows["image"]["preferred"] == "openai-image"
    assert [b["execution"] for b in rows["image"]["backends"]] == ["live", "test"]
    # Only a diagnostic renderer: the modality runs, but only as a test.
    assert rows["audio"]["state"] == "test"
    assert rows["audio"]["preferred"] == "stub-audio"
    assert rows["video"] == {
        "modality": "video", "state": "live", "preferred": "video/upstream",
        "backends": [{"id": "video/upstream", "provider": "upstream", "model": None, "execution": "live"}],
        "depends_on": None, "endpoint": "/v1/video", "reason": "upstream-configured",
    }
    assert rows["document"]["depends_on"] == "text"
    assert rows["document"]["backends"] == rows["text"]["backends"]
    assert rows["document"]["endpoint"] == "/v1/document"
    assert rows["whiteboard"]["depends_on"] == "image"
    assert rows["whiteboard"]["preferred"] == "openai-image"
    assert rows["whiteboard"]["reason"] == "rendered-by-image-backend"


def test_a_stub_video_backend_is_a_test_backend():
    rows = _by_modality(build_generation_catalog(
        _caps(video_generation={"enabled": True, "mode": "stub", "endpoint": "/v1/video", "reason": "test-backend-enabled"}), []))
    assert rows["video"]["state"] == "test"
    assert rows["video"]["backends"][0]["provider"] == "stub"


def test_dependent_modalities_say_why_they_are_unavailable():
    no_image = _caps(provider_artifact_output={"endpoint": "/v1/image", "generators": []})
    rows = _by_modality(build_generation_catalog(no_image, _TEXT))
    assert (rows["image"]["state"], rows["image"]["reason"]) == ("unavailable", "no-image-renderer")
    assert (rows["whiteboard"]["state"], rows["whiteboard"]["reason"]) == ("unavailable", "image-unavailable")
    assert rows["whiteboard"]["preferred"] is None and rows["whiteboard"]["backends"] == []
    rows = _by_modality(build_generation_catalog(_caps(document_generation={"enabled": False, "endpoint": "/v1/document"}), _TEXT))
    assert (rows["document"]["state"], rows["document"]["reason"]) == ("unavailable", "disabled-by-operator")
    rows = _by_modality(build_generation_catalog(_caps(), []))
    assert (rows["text"]["reason"], rows["document"]["reason"]) == ("no-routed-models", "text-unavailable")


def test_a_text_backend_whose_path_is_not_ready_is_left_out():
    rows = _by_modality(build_generation_catalog(_caps(), [
        {"id": "org/model", "provider": "huggingface", "test": False, "ready": False}]))
    assert (rows["text"]["state"], rows["text"]["reason"]) == ("unavailable", "routes-not-ready")
    rows = _by_modality(build_generation_catalog(_caps(), [
        {"id": "org/model", "provider": "huggingface", "ready": False},
        {"id": "stub/mirror", "provider": "stub", "test": True}]))
    assert (rows["text"]["state"], rows["text"]["preferred"]) == ("test", "stub/mirror")


@pytest.mark.parametrize("caps", [None, {}, {"provider_artifact_output": "x", "audio_generation": [],
                                             "video_generation": {"enabled": "yes", "mode": "upstream"},
                                             "document_generation": {"enabled": 1}},
                                  {"provider_artifact_output": {"generators": [None, 3, {"kind": "image"}, {"id": " ", "kind": "image"}]}}])
def test_malformed_sections_count_as_unavailable_and_never_raise(caps):
    rows = _by_modality(build_generation_catalog(caps, [None, "x", {"id": None}, {"id": ""}]))
    assert all(row["state"] == "unavailable" for row in rows.values())
    assert rows["text"]["reason"] == "no-routed-models"


def test_backends_are_deduplicated_bounded_and_keep_the_sites_order():
    text = [{"id": f"org/m{i:03d}", "provider": "custom"} for i in range(MAX_BACKENDS + 20)]
    text.append({"id": "org/m000", "provider": "duplicate"})  # a repeated id: the first row wins
    rows = _by_modality(build_generation_catalog(_caps(), text))["text"]["backends"]
    assert len(rows) == MAX_BACKENDS
    assert rows[0] == {"id": "org/m000", "provider": "custom", "model": "org/m000", "execution": "live"}
    unique = [{"id": f"org/u{i}", "provider": "custom"} for i in range(9)]
    shuffled = list(unique)
    random.Random(7).shuffle(shuffled)
    # Text rows arrive in the site's order of preference: it is kept.
    text = _by_modality(build_generation_catalog(_caps(), shuffled))["text"]["backends"]
    assert [b["id"] for b in text if b["execution"] == "live"] == [b["id"] for b in shuffled]


def test_only_route_paths_and_bounded_strings_leave_the_server():
    caps = _caps(provider_artifact_output={
        "endpoint": "https://provider.example/v1/images?key=secret",
        "generators": [{"id": "x" * 500, "provider": "p" * 500, "model": "m" * 500, "kind": "image"}]})
    catalog = build_generation_catalog(caps, [])
    image = _by_modality(catalog)["image"]
    assert image["endpoint"] is None
    backend = image["backends"][0]
    assert (len(backend["id"]), len(backend["provider"]), len(backend["model"])) == (200, 64, 200)
    assert "secret" not in json.dumps(catalog)


def _without_catalog(caps):
    return {key: value for key, value in caps.items() if key != "generation_catalog"}


def test_health_and_root_publish_the_catalog_of_their_own_capabilities(monkeypatch):
    monkeypatch.setattr(app, "STUB_ENABLED", True)
    with TestClient(app.app) as client:
        health = client.get("/health").json()["capabilities"]
        root = client.get("/").json()["capabilities"]
    assert health["generation_catalog"] == root["generation_catalog"]
    expected = build_generation_catalog(_without_catalog(health), app._generation_text_backends(app._default_endpoints()))
    chosen = health["generation_catalog"].pop("text_choice")
    assert chosen == app._text_choice(app._default_endpoints(), app.ModelPolicy())
    assert health["generation_catalog"] == expected
    text = _by_modality(health["generation_catalog"])["text"]
    stub_ids = {b["id"] for b in text["backends"] if b["execution"] == "test"}
    assert stub_ids == {f"stub/{mode}" for mode in app.stub_modes()}


def test_text_backends_follow_the_router_not_the_model_name(monkeypatch):
    monkeypatch.setattr(app, "STUB_ENABLED", False)
    monkeypatch.setattr(app, "ALLOWED_MODELS", ("openai/gpt-oss-20b",))
    monkeypatch.setattr(app, "BACKEND_URL", "")
    monkeypatch.setattr(app, "HF_TOKEN", "")
    rows = {row["id"]: row for row in app._generation_text_backends(app._default_endpoints())}
    assert rows["openai/gpt-oss-20b"] == {
        "id": "openai/gpt-oss-20b", "provider": "huggingface", "test": False, "ready": False, "why": "provider-key-missing", "rank": 0,
    }
    monkeypatch.setattr(app, "HF_TOKEN", "hf_test")
    assert {row["id"]: row for row in app._generation_text_backends(app._default_endpoints())}["openai/gpt-oss-20b"]["ready"] is True
    # A custom backend (Path 1) serves every model, whatever its namespace.
    monkeypatch.setattr(app, "BACKEND_URL", "https://backend.example/v1/chat/completions")
    monkeypatch.setattr(app, "BACKEND_RESOURCE_ADAPTER", "custom")
    rows = app._generation_text_backends(app._default_endpoints())
    assert {row["provider"] for row in rows} == {"custom"}
    assert all(row["ready"] for row in rows)
    assert not any(row["id"].endswith("/*") for row in rows)


def test_a_long_provider_list_never_hides_the_next_provider():
    rows = [
        {"id": f"a/{n:03d}", "provider": "one", "test": False, "ready": True, "rank": 0}
        for n in range(200)
    ] + [
        {"id": f"b/{n}", "provider": "two", "test": False, "ready": True, "rank": 1}
        for n in range(3)
    ] + [{"id": "stub/echo", "provider": "stub", "test": True, "ready": True, "rank": 2}]
    text = _by_modality(build_generation_catalog({}, rows))["text"]
    ids = [b["id"] for b in text["backends"]]
    assert len(ids) == 64
    assert ids[0] == "a/000" == text["preferred"]
    assert ids[-4:] == ["b/0", "b/1", "b/2", "stub/echo"]
    assert ids[:60] == [f"a/{n:03d}" for n in range(60)]


def test_the_providers_order_beats_the_alphabet():
    rows = [
        {"id": "z/first", "provider": "one", "test": False, "ready": True, "rank": 0},
        {"id": "a/second", "provider": "two", "test": False, "ready": True, "rank": 1},
    ]
    text = _by_modality(build_generation_catalog({}, rows))["text"]
    assert [b["id"] for b in text["backends"]] == ["z/first", "a/second"]
