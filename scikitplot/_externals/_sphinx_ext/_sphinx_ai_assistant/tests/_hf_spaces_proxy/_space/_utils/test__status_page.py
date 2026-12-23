# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""The proxy's status page and the owner's risk-coloured settings report."""

from __future__ import annotations

import re

import pytest

from ....._hf_spaces_proxy._space._utils._status_page import (
    LEVELS,
    content_security_policy,
    render_status_page,
    settings_report,
    wants_html,
)

SAFE = {
    "paid_access_mode": "window",
    "owner_token_set": True,
    "paid_requests_per_day": 300,
    "require_origin": True,
    "local_dev_origin_count": 0,
    "allowed_origins_mode": "additive",
    "allowed_origin_count": 3,
    "allowed_models_count": 2,
    "backend_model_catalog": "live",
    "billed_backend": True,
    "trust_x_forwarded_for": False,
    "share_opaque_write": False,
    "stub_enabled": True,
    "rate_limit_backend": "local",
    "image_allow_private": False,
    "record_places": [("verified", True)],
}


def _levels(cfg):
    return {row["name"]: row["level"] for row in settings_report(cfg)}


@pytest.mark.parametrize(
    ("accept", "fmt", "html"),
    [
        ("text/html,application/xhtml+xml,*/*;q=0.8", "", True),
        ("application/json", "", False),
        ("*/*", "", False),
        ("", "", False),
        ("text/html", "json", False),
        ("text/html", "JSON", False),
    ],
)
def test_only_an_explicit_html_request_gets_the_page(accept, fmt, html):
    assert wants_html(accept, fmt) is html


def test_a_hardened_deployment_has_nothing_red_or_orange():
    levels = _levels(SAFE)
    assert not {"critical", "warning"} & set(levels.values())
    assert levels["PAID_ACCESS_MODE"] == "safe"


@pytest.mark.parametrize(
    ("change", "name", "level"),
    [
        ({"local_dev_origin_count": 2}, "LOCAL_DEV_ORIGINS", "critical"),
        (
            {"paid_access_mode": "open", "paid_requests_per_day": 0},
            "PAID_ACCESS_MODE",
            "critical",
        ),
        ({"paid_access_mode": "open"}, "PAID_ACCESS_MODE", "warning"),
        (
            {"paid_access_mode": "open", "billed_backend": False},
            "PAID_ACCESS_MODE",
            "info",
        ),
        ({"owner_token_set": False}, "PROXY_ADMIN_TOKEN", "warning"),
        ({"paid_requests_per_day": 0}, "PAID_REQUESTS_PER_DAY", "warning"),
        (
            {"paid_requests_per_day": 0, "billed_backend": False},
            "PAID_REQUESTS_PER_DAY",
            "info",
        ),
        ({"require_origin": False}, "PAID_REQUESTS_REQUIRE_ORIGIN", "warning"),
        ({"allowed_models_count": 0}, "ALLOWED_MODELS", "notice"),
        ({"trust_x_forwarded_for": True}, "TRUST_X_FORWARDED_FOR", "warning"),
        ({"share_opaque_write": True}, "SHARE_ALLOW_OPAQUE_ORIGIN_WRITE", "critical"),
        (
            {"image_allow_private": True},
            "PROVIDER_ARTIFACT_IMAGE_ALLOW_PRIVATE",
            "notice",
        ),
        ({"record_places": []}, "RECORD_STORAGE", "info"),
        ({"record_places": [("verified", True), ("denied", False)]}, "RECORD_STORAGE", "warning"),
    ],
)
def test_each_risky_setting_gets_its_colour(change, name, level):
    assert _levels({**SAFE, **change})[name] == level


def test_rows_are_sorted_most_severe_first_and_hold_no_secrets():
    rows = settings_report(
        {**SAFE, "local_dev_origin_count": 1, "require_origin": False}
    )
    order = list(LEVELS)
    assert [order.index(r["level"]) for r in rows] == sorted(
        order.index(r["level"]) for r in rows
    )
    assert rows[0]["name"] == "LOCAL_DEV_ORIGINS"
    for row in rows:
        assert set(row) == {"name", "value", "level", "note"}
        assert "http" not in row["value"]  # counts and modes, never addresses


def test_the_owner_reads_why_a_place_takes_no_records():
    def row(*places):
        rows = settings_report({**SAFE, "record_places": places})
        return next((r["value"], r["note"]) for r in rows if r["name"] == "RECORD_STORAGE")

    assert row() == ("none", "nothing that readers give is kept")
    assert row(("verified", True), ("missing-token", False), ("denied", False)) == (
        "1 of 3",
        "a place takes nothing: denied, missing-token",
    )


DOC = {
    "status": "ok",
    "service": "sphinx-ai-assistant proxy",
    "version": "7.9.1<script>alert(1)</script>",
    "capabilities": {
        "spend_guard": {"access": {"mode": "window", "state": "standby"}},
        "generation_catalog": {
            "modalities": [
                {
                    "modality": "text",
                    "state": "live",
                    "preferred": "org/<b>x</b>",
                    "backends": [{}, {}],
                },
                {
                    "modality": "video",
                    "state": "unavailable",
                    "preferred": None,
                    "backends": [],
                },
            ]
        },
    },
}


def test_the_page_escapes_everything_and_uses_only_the_nonce():
    page = render_status_page(DOC, nonce="N0nce")
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page and "org/&lt;b&gt;x&lt;/b&gt;" in page
    assert page.count("<script") == 1 and '<script nonce="N0nce">' in page
    assert page.count("<style") == 1 and '<style nonce="N0nce">' in page
    assert not re.search(
        r"\sstyle=", page
    )  # inline style attributes would break the CSP
    assert not re.search(
        r"(src|href)=[\"']https?://", page
    )  # nothing loaded from elsewhere
    assert "Real models are paused" in page
    assert "lv-info" in page and "lv-notice" in page  # standby / unavailable colours


def test_the_page_never_stores_the_token():
    page = render_status_page(DOC, nonce="n")
    assert (
        "localStorage" not in page
        and "sessionStorage" not in page
        and "document.cookie" not in page
    )
    assert 'type="password"' in page and 'autocomplete="off"' in page


def test_csp_allows_nothing_external():
    csp = content_security_policy("abc")
    assert "default-src 'none'" in csp
    assert "script-src 'nonce-abc'" in csp and "style-src 'nonce-abc'" in csp
    assert "connect-src 'self'" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert "frame-ancestors 'self' https://huggingface.co" in csp
