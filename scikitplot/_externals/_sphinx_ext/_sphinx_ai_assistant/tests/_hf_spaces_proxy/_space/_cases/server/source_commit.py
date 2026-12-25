"""
``/health`` says which commit the service runs.

The deploy writes it into a file that it uploads with the code. Without that
file nobody could tell whether a repair is live, or an old copy still answers.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ......_hf_spaces_proxy._space import _server as proxy

COMMIT = "08b477b03b7debcc3f1f4f0c7cbdab468ad3220a"


def test_a_service_that_was_started_by_hand_has_no_commit():
    # The file is made by the deploy. In the repository it would name an old commit.
    assert not Path(proxy.__file__).with_name("source_commit").exists()
    with TestClient(proxy.app) as client:
        body = client.get("/health").json()
    assert "source_commit" in body and body["source_commit"] is None


def test_health_shows_the_commit_of_the_deploy(tmp_path, monkeypatch):
    (tmp_path / "source_commit").write_text(COMMIT + "\n", encoding="ascii")
    monkeypatch.setattr(proxy, "SOURCE_COMMIT", proxy._read_source_commit(tmp_path / "source_commit"))
    with TestClient(proxy.app) as client:
        assert client.get("/health").json()["source_commit"] == COMMIT


@pytest.mark.parametrize("content", [
    pytest.param(b"", id="empty"),
    pytest.param(COMMIT[:12].encode(), id="a short one"),
    pytest.param(COMMIT.upper().encode(), id="upper case"),
    pytest.param((COMMIT + "0").encode(), id="too long"),
    pytest.param((COMMIT + " and more").encode(), id="more text"),
    pytest.param((COMMIT + "\n").encode() * 2, id="two lines"),
    pytest.param(b"\xff\xfe" * 20, id="no text"),
])
def test_nothing_but_a_commit_becomes_public(tmp_path, content):
    path = tmp_path / "source_commit"
    path.write_bytes(content)
    assert proxy._read_source_commit(path) is None


def test_a_folder_in_its_place_does_not_stop_the_service(tmp_path):
    assert proxy._read_source_commit(tmp_path) is None
