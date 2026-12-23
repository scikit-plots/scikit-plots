# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Video with a reader's own key: a job that is started, asked for and removed."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils import _own_key_video as okv
from ....._hf_spaces_proxy._space._utils._own_key import PROVIDERS
from .test__own_key import KEY, own, proxy  # noqa: F401

MP4 = b"\x00\x00\x00\x20ftypisom moving pictures"
WEBM = b"\x1a\x45\xdf\xa3 moving pictures"
PNG = b"\x89PNG\r\n\x1a\npixels"
ROUTE = "/v1/own-key/video"
STORAGE = "https://files.example.com/v.mp4?sig=1"


@pytest.fixture
def provider(proxy, monkeypatch):  # noqa: F811
    """The proxy, with a provider whose answers are given one after another."""
    client, _sent, _reply = proxy
    sent, replies = [], []

    def answer(request):
        sent.append(request)
        status, body, *headers = replies.pop(0)
        content = body if isinstance(body, bytes) else json.dumps(body).encode()
        return httpx.Response(status, content=content, headers=dict(*headers))

    monkeypatch.setattr(
        app, "_http_client", httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )
    app._own_key_job_rl.clear()
    yield client, sent, replies
    app._own_key_job_rl.clear()


def google(data, status="completed"):
    part = {"type": "video", "data": base64.b64encode(data).decode()}
    steps = [{"type": "model_output", "content": [part]}] if data else []
    return {"id": "v1_abc", "status": status, "steps": steps}


def start(client, name="gemini", **body):
    body = {"model": "some-video", "prompt": "A red fox runs", **body}
    return client.post(ROUTE, headers=own(name), json=body)


def test_every_video_provider_is_one_that_takes_a_key():
    # OpenAI ended its video interface on 2026-09-24.
    assert set(okv.VIDEOS.providers) == {"gemini", "openrouter"}
    for name, interface in okv.VIDEOS.providers.items():
        host = PROVIDERS[name].url.split("/")[2]
        for url in filter(None, (interface.url, interface.models_url)):
            assert url.split("/")[:3] == ["https:", "", host]


def test_a_video_is_started_and_not_waited_for(provider):
    client, sent, replies = provider
    replies += [
        (200, {"id": "v1_abc", "status": "in_progress"}),
        (202, {"id": "job-1", "status": "pending", "polling_url": "https://evil.example"}),
    ]
    got = start(client)
    assert (got.status_code, got.json()) == (202, {"job": "v1_abc"})
    assert start(client, "openrouter").json() == {"job": "job-1"}
    bodies = [json.loads(request.content) for request in sent]
    assert bodies[0] == {
        "model": "some-video",
        "input": "A red fox runs",
        "response_format": {"type": "video"},
        # Google refuses a job that it may not store.
        "store": True,
        "background": True,
    }
    assert bodies[1] == {"model": "some-video", "prompt": "A red fox runs"}


def test_a_video_can_begin_with_an_image(provider):
    client, sent, replies = provider
    replies += [(200, {"id": "a"}), (202, {"id": "b"})]
    image = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
    start(client, image=image)
    start(client, "openrouter", image=image)
    first, second = (json.loads(request.content) for request in sent)
    assert first["input"][1]["type"] == "image"
    assert second["frame_images"] == [
        {
            "type": "image_url",
            "frame_type": "first_frame",
            "image_url": {"url": image},
        }
    ]


@pytest.mark.parametrize("answer", [{}, {"id": 7}, {"id": "../x"}, {"id": ".."}, []])
def test_a_job_without_a_usable_name_is_said(provider, answer):
    client, _sent, replies = provider
    replies.append((200, answer))
    got = start(client)
    assert (got.status_code, got.json()["code"]) == (502, "OWN_KEY_MEDIA_UNREADABLE")
    assert "billed" in got.json()["message"]


@pytest.mark.parametrize("data", [MP4, WEBM])
def test_a_video_comes_when_it_is_done(provider, data):
    client, sent, replies = provider
    replies += [(200, google(b"", "in_progress")), (200, google(data))]
    waiting = client.get(f"{ROUTE}/v1_abc", headers=own("gemini"))
    assert (waiting.status_code, waiting.json()) == (202, {"state": "running"})
    got = client.get(f"{ROUTE}/v1_abc", headers=own("gemini"))
    assert (got.status_code, got.content) == (200, data)
    assert got.headers["content-type"] == okv.video_type(data)
    assert got.headers["x-content-type-options"] == "nosniff"
    assert sent[0].headers["x-goog-api-key"] == KEY
    assert str(sent[0].url).endswith("/v1beta/interactions/v1_abc")


def test_the_storage_of_a_provider_never_gets_the_key(provider):
    client, sent, replies = provider
    replies += [(200, {"status": "completed"}), (302, b"", {"location": STORAGE}), (200, MP4)]
    got = client.get(f"{ROUTE}/job-1", headers=own("openrouter"))
    assert (got.status_code, got.content) == (200, MP4)
    assert [str(request.url) for request in sent] == [
        "https://openrouter.ai/api/v1/videos/job-1",
        "https://openrouter.ai/api/v1/videos/job-1/content",
        STORAGE,
    ]
    assert KEY in sent[1].headers["authorization"]
    # Printed headers hide a key; their values do not.
    assert KEY not in " ".join(sent[2].headers.values())


@pytest.mark.parametrize(
    "target",
    [
        "http://files.example.com/v",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/",
        "https://localhost/",
        "https://db.internal/",
        "https://2852039166/",
        "https://0x7f.0.0.1/",
        "https://user@files.example.com/",
        "https://files.example.com:8443/",
        "https://files.example.com:x/",
        "/v",
        "",
    ],
)
def test_no_redirect_leads_inside(provider, target):
    client, sent, replies = provider
    replies += [(200, {"status": "completed"}), (302, b"", {"location": target})]
    got = client.get(f"{ROUTE}/job-1", headers=own("openrouter"))
    assert got.status_code == 502
    assert len(sent) == 2


def test_only_one_redirect_is_followed(provider):
    client, sent, replies = provider
    replies += [(200, {"status": "completed"})]
    replies += [(302, b"", {"location": STORAGE})] * 2
    got = client.get(f"{ROUTE}/job-1", headers=own("openrouter"))
    assert (got.status_code, len(sent)) == (502, 3)


@pytest.mark.parametrize(
    ("reply", "status", "code"),
    [
        ((200, {"status": "failed"}), 422, "OWN_KEY_NO_MEDIA"),
        ((200, {"status": "expired"}), 422, "OWN_KEY_NO_MEDIA"),
        ((200, google(b"")), 422, "OWN_KEY_NO_MEDIA"),
        ((200, google(b"<html>")), 502, "OWN_KEY_MEDIA_UNREADABLE"),
        ((200, b"not json"), 502, "OWN_KEY_MEDIA_UNREADABLE"),
        ((200, {"steps": []}), 502, "OWN_KEY_MEDIA_UNREADABLE"),
        ((404, {}), 410, "OWN_KEY_JOB_GONE"),
        ((401, {}), 502, "OWN_KEY_REJECTED"),
        ((429, {}), 502, "UPSTREAM_RATE_LIMITED"),
        ((503, {}), 502, "UPSTREAM_SERVICE_ERROR"),
    ],
)
def test_what_else_a_job_can_answer(provider, reply, status, code):
    client, _sent, replies = provider
    replies.append(reply)
    got = client.get(f"{ROUTE}/v1_abc", headers=own("gemini"))
    assert (got.status_code, got.json()["code"]) == (status, code)


@pytest.mark.parametrize("job", ["%2e%2e", "a%2Fb", "a%3Fb", "a b", "x" * 513])
def test_a_strange_name_reaches_nobody(provider, job):
    client, sent, _replies = provider
    assert client.get(f"{ROUTE}/{job}", headers=own("gemini")).status_code == 404
    assert client.delete(f"{ROUTE}/{job}", headers=own("gemini")).status_code == 404
    assert sent == []


def test_google_stops_and_deletes_a_job(provider):
    client, sent, replies = provider
    replies += [(400, {}), (200, b"")]  # it is done: too late to stop it
    got = client.delete(f"{ROUTE}/v1_abc", headers=own("gemini"))
    assert got.json() == {"removed": True}
    assert [(r.method, r.url.path.split("/v1beta")[1]) for r in sent] == [
        ("POST", "/interactions/v1_abc/cancel"),
        ("DELETE", "/interactions/v1_abc"),
    ]
    replies += [(200, {}), (500, {})]
    got = client.delete(f"{ROUTE}/v1_abc", headers=own("gemini"))
    assert got.json() == {"removed": False}


def test_openrouter_cannot_stop_a_job_and_that_is_said(provider):
    client, sent, _replies = provider
    got = client.delete(f"{ROUTE}/job-1", headers=own("openrouter"))
    assert (got.json(), sent) == ({"removed": False}, [])


def test_waiting_does_not_use_up_the_questions(provider, monkeypatch):
    client, _sent, replies = provider
    monkeypatch.setattr(app, "CHAT_RATE_LIMIT_PER_HOUR", 2)
    replies += [(200, {"id": "v1_abc"})] + [(200, google(b"", "in_progress"))] * 5
    assert start(client).status_code == 202
    checks = [client.get(f"{ROUTE}/v1_abc", headers=own("gemini")) for _ in range(5)]
    assert {check.status_code for check in checks} == {202}
    replies.append((200, {"id": "v1_def"}))
    assert start(client).status_code == 202
    assert start(client).status_code == 429
    monkeypatch.setattr(app, "OWN_KEY_JOB_CHECKS_PER_HOUR", 5)
    assert client.get(f"{ROUTE}/v1_abc", headers=own("gemini")).status_code == 429


def test_the_rules_of_an_own_key_hold(provider, monkeypatch, caplog):
    client, sent, replies = provider
    for method in ("GET", "DELETE"):
        url = f"{ROUTE}/v1_abc"
        assert client.request(method, url, headers=own(origin="")).status_code == 403
        assert client.request(method, url, headers=own("anthropic")).status_code == 404
        assert client.request(method, url).status_code in {400, 403}
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", False)
    assert client.get(f"{ROUTE}/v1_abc", headers=own("gemini")).status_code == 403
    monkeypatch.setattr(app, "OWN_KEY_ENABLED", True)
    assert sent == []
    replies.append((401, {"error": f"wrong key {KEY}"}))
    assert KEY not in client.get(f"{ROUTE}/v1_abc", headers=own("gemini")).text
    assert KEY not in caplog.text


def test_the_list_of_video_models(provider):
    client, sent, replies = provider
    replies += [(200, {"data": [{"id": "models/gemini-x"}, {"id": "models/gemini-omni-1"}]})] * 2
    url = "/v1/own-key/models?answers=video"
    got = client.get(url, headers=own("gemini")).json()
    assert got["models"] == ["gemini-omni-1", "gemini-x"]
    client.get(url, headers=own("openrouter"))
    assert str(sent[-1].url) == "https://openrouter.ai/api/v1/videos/models"
