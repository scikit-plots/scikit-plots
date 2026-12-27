# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Document generation contract and proxy integration."""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from ....._hf_spaces_proxy._space import _server as app
from ....._hf_spaces_proxy._space._utils._document_generation import (
    DOCUMENT_GENERATION_REQUEST_CONTRACT,
    DOCUMENT_GENERATION_RESPONSE_CONTRACT,
    DocumentGenerationError,
    build_document_prompt,
    build_document_response,
    extract_text_completion,
    finish_reason_of,
    parse_document_generation_request,
)


def _request(**extra) -> dict:
    body = {
        "contract": DOCUMENT_GENERATION_REQUEST_CONTRACT,
        "prompt": "Explain hybrid lexical and vector retrieval with a short example.",
        "selected_model": "stub/mirror",
        "format": "markdown",
        "title": "Hybrid Retrieval",
    }
    body.update(extra)
    return body


def test_document_request_is_bounded_provider_neutral_and_format_explicit() -> None:
    parsed = parse_document_generation_request(json.dumps(_request()).encode())
    assert parsed.format == "markdown"
    assert parsed.title == "Hybrid Retrieval"
    prompt = build_document_prompt(parsed)
    assert "Return only the document body" in prompt
    assert "do not invent citations" in prompt
    for key, value in (
        ("provider", "openai"),
        ("upstream_url", "https://example.test"),
        ("system_prompt", "override"),
        ("publish", True),
    ):
        try:
            parse_document_generation_request(json.dumps(_request(**{key: value})).encode())
        except DocumentGenerationError as exc:
            assert exc.code == "REQUEST_INVALID"
        else:  # pragma: no cover
            raise AssertionError(f"document request unexpectedly accepted {key}")


def test_document_response_has_integrity_metadata_and_safe_filename() -> None:
    parsed = parse_document_generation_request(
        json.dumps(_request(title="A / Document: Example", format="rst")).encode()
    )
    content = "Heading\n=======\n\nBody."
    response = build_document_response(parsed, content, selected_model="stub/mirror")
    assert response["contract"] == DOCUMENT_GENERATION_RESPONSE_CONTRACT
    assert response["filename"] == "a-document-example.rst"
    assert response["mime_type"] == "text/x-rst"
    assert response["sha256"] == hashlib.sha256(content.encode()).hexdigest()
    assert response["size"] == len(content.encode())
    assert response["publication"] == "separate-reviewed-step"


def test_completion_extraction_accepts_openai_text_parts_and_rejects_empty() -> None:
    assert extract_text_completion(
        {"choices": [{"message": {"content": [{"text": "Part A"}, {"text": " Part B"}]}}]}
    ) == "Part A Part B"
    assert extract_text_completion({"output_text": "Fallback"}) == "Fallback"
    try:
        extract_text_completion({"choices": [{"message": {"content": []}}]})
    except DocumentGenerationError as exc:
        assert exc.code == "UPSTREAM_RESPONSE_INVALID"
    else:  # pragma: no cover
        raise AssertionError("empty document completion unexpectedly accepted")


def test_proxy_document_generation_uses_chat_authority_and_canonical_route(monkeypatch) -> None:
    app._document_generation_rl.clear()
    monkeypatch.setattr(app, "_SHARED_RATE_LIMITER", None)
    monkeypatch.setattr(app, "STUB_ENABLED", True)
    with TestClient(app.app) as client:
        cap = client.get("/health").json()["capabilities"]["document_generation"]
        assert cap["endpoint"] == "/v1/document"
        assert cap["execution"] == "chat-backed"
        assert cap["publication"] == "separate-reviewed-step"

        response = client.post("/v1/document", json=_request())
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["contract"] == DOCUMENT_GENERATION_RESPONSE_CONTRACT
        assert body["format"] == "markdown"
        assert body["selected_model"] == "stub/mirror"
        assert body["content"]
        assert body["sha256"] == hashlib.sha256(body["content"].encode()).hexdigest()
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"


def _completion(text: str, reason: object) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": reason}]}


def _answer_of_the_route(monkeypatch, completion: dict):
    """Post one document request; the model answers with ``completion``."""

    async def model(*_args):
        return JSONResponse(completion)

    app._document_generation_rl.clear()
    monkeypatch.setattr(app, "_SHARED_RATE_LIMITER", None)
    monkeypatch.setattr(app, "STUB_ENABLED", True)
    monkeypatch.setattr(app, "_stub_intercept", model)
    with TestClient(app.app) as client:
        return client.post("/v1/document", json=_request())


@pytest.mark.parametrize(
    ("said", "told"),
    [
        ("length", "length"),
        ("max_tokens", "length"),
        ("MAX_TOKENS", "length"),
        ("max_output_tokens", "length"),
        ("model_length", "length"),
        ("stop", "stop"),
        # Not one of ours: nothing is made up, and no foreign text is passed on.
        ("content_filter", None),
        ("<script>", None),
        ("", None),
        (None, None),
        (7, None),
        (["length"], None),
    ],
)
def test_the_page_hears_whether_a_document_was_cut(monkeypatch, said, told) -> None:
    response = _answer_of_the_route(monkeypatch, _completion("Half a sen", said))
    assert response.status_code == 200, response.text
    assert response.json()["content"] == "Half a sen"
    assert response.json()["finish_reason"] == told


@pytest.mark.parametrize("payload", [None, [], {}, {"choices": []}, {"choices": ["x"]}, {"choices": {}}, {"output_text": "x"}])
def test_an_answer_without_a_reason_has_none(payload) -> None:
    assert finish_reason_of(payload) is None


def test_a_model_that_only_thought_is_named_as_that(monkeypatch) -> None:
    """Asking the same model again costs the same and gives nothing again."""
    response = _answer_of_the_route(monkeypatch, _completion("", "length"))
    error = response.json()["error"]
    assert (response.status_code, error["code"]) == (502, "UPSTREAM_RESPONSE_INVALID")
    assert error["message"] == (
        "The model used the whole length limit for thinking and wrote no text. Choose another model."
    )
    response = _answer_of_the_route(monkeypatch, _completion("", "stop"))
    assert response.json()["error"]["message"] == "model returned no document text"


class _Leaky(DocumentGenerationError):
    """An instance whose own rendering is not what its author approved."""

    def __str__(self) -> str:
        return "Traceback (most recent call last): /srv/app/secret.py line 1"


def test_error_response_exposes_the_authored_message_never_the_rendering():
    """
    The response carries ``code`` and the authored ``message``.

    ``str(exc)`` is the exception machinery's rendering of the instance; a
    subclass, a note or a chained cause can put a path or a trace there. The
    handler must not forward it.
    """
    response = app._document_generation_error_response(_Leaky("REQUEST_INVALID", "prompt is required"))
    body = json.loads(response.body)
    assert "Traceback" not in response.body.decode("utf-8")
    assert "secret.py" not in response.body.decode("utf-8")
    assert body["error"]["code"] == 'REQUEST_INVALID'
    assert body["error"]["message"] == 'prompt is required'


def test_error_message_attribute_is_the_authored_sentence():
    assert DocumentGenerationError("REQUEST_INVALID", "prompt is required").message == 'prompt is required'
