# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Classifying and remembering upstream refusals."""

from __future__ import annotations

import json

import pytest

from ....._hf_spaces_proxy._space._utils._availability import (
    RefusalBoard,
    classify_refusal,
    refusal_in,
)


def body(code):
    return json.dumps({"error": {"message": "secret detail", "code": code}}).encode()


@pytest.mark.parametrize(
    ("status", "raw", "code", "scope"),
    [
        (401, b"", "UPSTREAM_AUTH_OR_ACCESS_REJECTED", "endpoint"),
        (402, b"", "UPSTREAM_OUT_OF_CREDIT", "endpoint"),
        (404, b"", "UPSTREAM_MODEL_NOT_AVAILABLE", "model"),
        (400, body("model_not_supported"), "UPSTREAM_MODEL_NOT_AVAILABLE", "model"),
        (422, body("model_not_found"), "UPSTREAM_MODEL_NOT_AVAILABLE", "model"),
        (400, body("context_length_exceeded"), "UPSTREAM_REQUEST_REJECTED", None),
        (400, b"\xff not json", "UPSTREAM_REQUEST_REJECTED", None),
        (400, b"[]", "UPSTREAM_REQUEST_REJECTED", None),
        (400, b'{"error": "text"}', "UPSTREAM_REQUEST_REJECTED", None),
        (403, body("model_not_supported"), "UPSTREAM_AUTH_OR_ACCESS_REJECTED", None),
        (429, b"", "UPSTREAM_RATE_LIMITED", None),
        (503, b"", "UPSTREAM_SERVICE_ERROR", None),
        (418, b"", "UPSTREAM_REQUEST_REJECTED", None),
    ],
)
def test_a_refusal_says_what_it_is_about(status, raw, code, scope):
    refusal = classify_refusal(status, raw)
    assert (refusal.code, refusal.scope) == (code, scope)
    assert (refusal.reason is None) == (scope is None)
    assert "secret" not in repr(refusal)


def test_a_refusal_expires_and_a_success_clears_it():
    now = [0.0]
    board = RefusalBoard(ttl_s=10, clock=lambda: now[0])
    board.note("a", "why")
    now[0] = 9.9
    assert board.reason("a") == "why"
    now[0] = 10.0
    assert board.reason("a") is None
    board.note("a", "why")
    board.forget("a", "never-noted")
    assert board.reason("a") is None


def test_the_board_is_bounded_and_keeps_the_newest():
    board = RefusalBoard(limit=2)
    for key in ("a", "b", "a", "c"):
        board.note(key, key)
    assert [board.reason(k) for k in "abc"] == ["a", None, "c"]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 429, 500, 503])
def test_every_refusal_tells_the_reader_what_to_do(status):
    message = classify_refusal(status, body("x")).message
    assert "choose another model" in message.lower()
    assert "secret detail" not in message


def test_a_refusal_is_read_back_from_this_proxys_own_answer():
    found = refusal_in(b'{"code": "UPSTREAM_OUT_OF_CREDIT", "error": {"message": "<b>x</b>"}}')
    assert found.code == "UPSTREAM_OUT_OF_CREDIT"
    assert "no credit left" in found.message
    for other in (None, "text", b"", b"[]", b"\xff", b'{"code": 5}', b'{"code": ["a"]}', b'{"code": "X"}'):
        assert refusal_in(other) is None
