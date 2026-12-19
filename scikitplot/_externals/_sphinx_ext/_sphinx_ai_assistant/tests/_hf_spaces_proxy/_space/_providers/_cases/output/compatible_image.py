# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Image output from an operator-configured OpenAI-images-compatible endpoint.

Before this change ``PROVIDER_ARTIFACT_OUTPUT_ADAPTERS`` accepted only
``openai`` and the image executor posted to one hard-coded URL, so a
deployment with any other images-generation service (or a model it hosts
itself) had no image studio. These tests pin the ``compatible`` adapter: URL
policy, request shape, reply checks, the route and the generation catalog.
"""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from ......._hf_spaces_proxy._space import _server as app
from ......._hf_spaces_proxy._space._providers.artifact_output import (
    CompatibleImageArtifactOutputExecutor,
    ProviderArtifactOutputRegistry,
    compatible_images_url,
)
from ......._hf_spaces_proxy._space._utils._paid_access import (
    PaidAccessGate,
    PaidAccessSettings,
)
from ......._hf_spaces_proxy._space._utils._provider_artifact import (
    PROVIDER_ARTIFACT_CONTRACT,
    ProviderArtifactError,
    parse_provider_artifact_request,
)

URL = "https://images.example.org/v1/images/generations"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x01" * 48 + b"\x00\x00\x00\x00IEND\xaeB`\x82"
JPEG = b"\xff\xd8\xff\xe0" + b"\x01" * 48 + b"\xff\xd9"


def _body(**overrides) -> bytes:
    raw = {
        "contract": PROVIDER_ARTIFACT_CONTRACT,
        "generator_id": "custom/flux-dev",
        "kind": "image",
        "prompt": "A compact blue chart icon",
        "mime_type": "image/png",
        "options": {},
    }
    raw.update(overrides)
    return json.dumps(raw).encode()


def _reply(binary: bytes = PNG) -> dict:
    return {"data": [{"b64_json": base64.b64encode(binary).decode()}]}


def _run(handler, *, body: bytes | None = None, **kwargs):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            options = {
                "url": URL,
                "model": "flux-dev",
                "provider": "custom",
                "api_key": "server-token",
                "sizes": ("1024x1024", "1536x1024"),
                "client": client,
                "timeout_seconds": 30,
            }
            options.update(kwargs)
            registry = ProviderArtifactOutputRegistry()
            registry.register(CompatibleImageArtifactOutputExecutor(**options))
            artifact = await registry.generate(
                parse_provider_artifact_request(body or _body())
            )
            try:
                artifact.file.seek(0)
                return artifact.file.read(), artifact.receipt
            finally:
                artifact.close()

    return asyncio.run(go())


def _code(handler, **kwargs) -> str:
    with pytest.raises(ProviderArtifactError) as info:
        _run(handler, **kwargs)
    return info.value.code


# --------------------------------------------------------------------------
# URL policy
# --------------------------------------------------------------------------


def test_url_accepts_a_public_https_images_route() -> None:
    assert compatible_images_url(URL) == URL
    assert compatible_images_url("https://h.example.org:8443/api/v1/images/generations")


@pytest.mark.parametrize(
    "value",
    [
        "",
        "http://images.example.org/v1/images/generations",
        "https://user:pw@images.example.org/v1/images/generations",
        "https://images.example.org/v1/images/generations?key=1",
        "https://images.example.org/v1/images/generations#x",
        "https://images.example.org/v1/chat/completions",
        "https://localhost/v1/images/generations",
        "https://127.0.0.1/v1/images/generations",
        "https://10.0.0.5/v1/images/generations",
        "https://169.254.169.254/v1/images/generations",
        "https://[::1]/v1/images/generations",
        "https://images.example.org:99999/v1/images/generations",
    ],
)
def test_url_refuses_everything_else_without_echoing_it(value: str) -> None:
    with pytest.raises(ValueError) as info:
        compatible_images_url(value)
    if value:
        assert value not in str(info.value)


@pytest.mark.parametrize(
    ("value", "needs_opt_in"),
    [
        ("http://localhost:8000/v1/images/generations", True),
        ("https://127.0.0.1:7861/v1/images/generations", True),
        ("http://10.0.0.5/v1/images/generations", True),
        ("http://192.168.1.20:8080/v1/images/generations", True),
        ("http://[::1]:8000/v1/images/generations", True),
        ("http://imagegen:8000/v1/images/generations", True),
        # A dotted name over https is not classified (no DNS lookup): allowed either way.
        ("https://imagegen.corp.example/v1/images/generations", False),
    ],
)
def test_local_and_intranet_urls_need_the_explicit_opt_in(
    value: str, needs_opt_in: bool
) -> None:
    assert compatible_images_url(value, allow_private=True) == value
    if needs_opt_in:
        with pytest.raises(ValueError):
            compatible_images_url(value)
    else:
        assert compatible_images_url(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "https://169.254.169.254/v1/images/generations",
        "http://169.254.169.254/v1/images/generations",
        "https://0.0.0.0/v1/images/generations",
        "https://224.0.0.1/v1/images/generations",
        "http://images.example.org/v1/images/generations",
        "ftp://localhost/v1/images/generations",
        "http://localhost/v1/chat/completions",
    ],
)
def test_the_opt_in_never_admits_metadata_multicast_or_public_http(value: str) -> None:
    with pytest.raises(ValueError):
        compatible_images_url(value, allow_private=True)


def test_an_intranet_endpoint_renders_without_a_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_reply())

    url = "http://imagegen:8000/v1/images/generations"
    payload, _ = _run(handler, url=url, api_key="", allow_private=True)
    assert payload == PNG
    assert str(seen[0].url) == url
    assert "authorization" not in seen[0].headers


@pytest.mark.parametrize(
    "field, value",
    [
        ("model", ""),
        ("model", "bad model"),
        ("provider", "Bad/Name"),
        ("sizes", ()),
        ("sizes", ("big",)),
        ("sizes", ("512x512",)),
    ],
)
def test_constructor_refuses_bad_settings(field: str, value) -> None:
    with pytest.raises(ValueError):
        _run(lambda r: httpx.Response(200, json=_reply()), **{field: value})


# --------------------------------------------------------------------------
# Request and reply
# --------------------------------------------------------------------------


def test_request_shape_token_and_receipt() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_reply())

    payload, receipt = _run(handler, body=_body(options={"size": "1536x1024"}))
    assert payload == PNG
    assert receipt.provider == "custom"
    assert receipt.model == "flux-dev"
    assert len(seen) == 1
    request = seen[0]
    assert str(request.url) == URL
    assert request.method == "POST"
    assert request.headers["authorization"] == "Bearer server-token"
    doc = json.loads(request.content)
    assert doc == {
        "model": "flux-dev",
        "prompt": "A compact blue chart icon",
        "size": "1536x1024",
        "n": 1,
        "response_format": "b64_json",
    }


def test_default_size_is_the_first_configured_one() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_reply())

    _run(handler)
    assert seen[0]["size"] == "1024x1024"


def test_no_token_means_no_authorization_header() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_reply())

    _run(handler, api_key="")
    assert "authorization" not in seen[0].headers


def test_jpeg_is_accepted_when_requested() -> None:
    payload, _ = _run(
        lambda r: httpx.Response(200, json=_reply(JPEG)),
        body=_body(mime_type="image/jpeg"),
    )
    assert payload == JPEG


def test_bytes_must_be_the_requested_image_type() -> None:
    # The registry's signature check covers this executor too.
    for wrong in (JPEG, b"<svg/>", PNG[:-4]):
        code = _code(lambda r, w=wrong: httpx.Response(200, json=_reply(w)))
        assert code in {
            "PROVIDER_ARTIFACT_OUTPUT_INVALID",
            "PROVIDER_ARTIFACT_OUTPUT_TYPE_MISMATCH",
        }


def test_url_only_reply_is_refused_and_never_fetched() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(
            200, json={"data": [{"url": "https://cdn.example.org/x.png"}]}
        )

    assert _code(handler) == "PROVIDER_ARTIFACT_OUTPUT_INVALID"
    assert calls == [URL]


@pytest.mark.parametrize("status", [201, 302, 400, 503])
def test_non_200_is_rejected_even_with_an_image(status: int) -> None:
    headers = {"location": "https://elsewhere.example.org/"} if status == 302 else {}
    code = _code(lambda r: httpx.Response(status, json=_reply(), headers=headers))
    assert code == "PROVIDER_ARTIFACT_UPSTREAM_REJECTED"


def test_transport_failure_is_upstream_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("cold start", request=request)

    assert _code(handler) == "PROVIDER_ARTIFACT_UPSTREAM_UNAVAILABLE"


def test_unknown_size_and_kind_are_capability_mismatches() -> None:
    ok = lambda r: httpx.Response(200, json=_reply())  # noqa: E731
    assert _code(ok, body=_body(options={"size": "3840x2160"})) == (
        "PROVIDER_ARTIFACT_CAPABILITY_MISMATCH"
    )
    assert _code(ok, body=_body(generator_id="custom/other")) in {
        "PROVIDER_ARTIFACT_CAPABILITY_MISMATCH",
        "PROVIDER_ARTIFACT_GENERATOR_UNAVAILABLE",
    }


def test_oversized_base64_is_refused_before_decoding() -> None:
    huge = "A" * (24 * 1024 * 1024 - 64)
    code = _code(lambda r: httpx.Response(200, json={"data": [{"b64_json": huge}]}))
    assert code in {
        "PROVIDER_ARTIFACT_OUTPUT_TOO_LARGE",
        "PROVIDER_ARTIFACT_OUTPUT_INVALID",
    }


def test_malformed_json_and_base64_are_invalid() -> None:
    assert _code(lambda r: httpx.Response(200, content=b"not json")) == (
        "PROVIDER_ARTIFACT_OUTPUT_INVALID"
    )
    assert _code(
        lambda r: httpx.Response(200, json={"data": [{"b64_json": "@@@"}]})
    ) == ("PROVIDER_ARTIFACT_OUTPUT_INVALID")


# --------------------------------------------------------------------------
# Deployment wiring: route and generation catalog
# --------------------------------------------------------------------------


def _settings(monkeypatch) -> None:
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_OUTPUT_ADAPTERS", ("compatible",))
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_URL", URL)
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_MODEL", "flux-dev")
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_PROVIDER", "custom")
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_TOKEN", "server-token")
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_SIZES", ("1024x1024",))


def test_registered_backend_renders_through_the_image_route(monkeypatch) -> None:
    app._provider_artifact_rl.clear()
    monkeypatch.setattr(app, "_SHARED_RATE_LIMITER", None)
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=_reply()))
    _settings(monkeypatch)
    original = app._configure_provider_artifact_outputs
    # The lifespan registers executors with the shared client; hand it a
    # mocked transport instead so no network is touched.
    monkeypatch.setattr(
        app,
        "_configure_provider_artifact_outputs",
        lambda client: original(httpx.AsyncClient(transport=transport)),
    )
    # Billed access open, as the owner would have it while using the site.
    monkeypatch.setattr(
        app, "_PAID_ACCESS", PaidAccessGate(PaidAccessSettings("open", b"", 240, 0))
    )
    with TestClient(app.app) as client:
        response = client.post(
            "/v1/image",
            content=_body(),
            headers={
                "content-type": "application/json",
                "Origin": "https://scikit-plots.github.io",
            },
        )
        caps = client.get("/health").json()
    assert response.status_code == 200, response.text
    assert response.content == PNG
    ids = [
        g["id"] for g in caps["capabilities"]["provider_artifact_output"]["generators"]
    ]
    assert "custom/flux-dev" in ids
    image = next(
        m
        for m in caps["capabilities"]["generation_catalog"]["modalities"]
        if m["modality"] == "image"
    )
    assert image["state"] == "live"
    assert image["preferred"] == "custom/flux-dev"
    text = json.dumps(caps)
    assert URL not in text
    assert "server-token" not in text


def test_without_the_adapter_nothing_is_registered(monkeypatch) -> None:
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_OUTPUT_ADAPTERS", ())
    monkeypatch.setattr(app, "STUB_ENABLED", False)
    app._configure_provider_artifact_outputs(httpx.AsyncClient())
    assert app._PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs() == ()


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({}, "PROVIDER_ARTIFACT_IMAGE_URL: image URL must be an https:// URL"),
        (
            {"PROVIDER_ARTIFACT_IMAGE_URL": "https://10.1.2.3/v1/images/generations"},
            "must not name a private or local address",
        ),
        (
            {"PROVIDER_ARTIFACT_IMAGE_URL": URL},
            "PROVIDER_ARTIFACT_IMAGE_MODEL is required",
        ),
        (
            {
                "PROVIDER_ARTIFACT_IMAGE_URL": (
                    "http://localhost:8000/v1/images/generations"
                ),
                "PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE": "true",
            },
            "PROVIDER_ARTIFACT_IMAGE_MODEL is required",
        ),
    ],
    ids=["no-url", "private-url", "no-model", "local-url-opted-in"],
)
def test_the_proxy_refuses_an_unusable_compatible_adapter_at_startup(env, message):
    import os
    import subprocess
    import sys

    from ......_paths import RUNTIME_ROOT

    proxy = RUNTIME_ROOT / "_hf_spaces_proxy"
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BACKEND_", "ALLOWED_", "PROVIDER_ARTIFACT_"))
    }
    result = subprocess.run(
        [sys.executable, "-c", "import app"],
        cwd=proxy,
        env={
            **clean,
            "HF_TOKEN": "hf_test",
            "PROVIDER_ARTIFACT_OUTPUT_ADAPTERS": "compatible",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    assert message in result.stderr


def test_the_deployment_registers_an_opted_in_local_endpoint(monkeypatch) -> None:
    _settings(monkeypatch)
    monkeypatch.setattr(
        app,
        "PROVIDER_ARTIFACT_IMAGE_URL",
        "http://localhost:8000/v1/images/generations",
    )
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE", True)
    app._configure_provider_artifact_outputs(httpx.AsyncClient())
    ids = [s.id for s in app._PROVIDER_ARTIFACT_OUTPUT_REGISTRY.public_specs()]
    assert "custom/flux-dev" in ids
    monkeypatch.setattr(app, "PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE", False)
    with pytest.raises(ValueError):
        app._configure_provider_artifact_outputs(httpx.AsyncClient())
