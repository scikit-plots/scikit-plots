# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""The owner-controlled access window: standby by default, owner opens, it closes itself."""

from __future__ import annotations

import pytest

from ...._hf_spaces_proxy._utils._paid_access import (
    LOCKOUT_FAILURES,
    MIN_TOKEN_CHARS,
    PaidAccessGate,
    PaidAccessSettings,
    token_digest,
)

TOKEN = "t" * MIN_TOKEN_CHARS


def gate(mode="window", *, token=TOKEN, max_minutes=240, idle=0):
    return PaidAccessGate(
        PaidAccessSettings(
            mode, token_digest(token) if token else b"", max_minutes, idle
        )
    )


@pytest.mark.parametrize(
    ("environ", "mode", "has_token", "problems"),
    [
        ({}, "window", False, ["PAID_ACCESS_NO_OWNER_TOKEN"]),
        ({"PROXY_ADMIN_TOKEN": TOKEN}, "window", True, []),
        (
            {"PROXY_ADMIN_TOKEN": "short"},
            "window",
            False,
            ["PROXY_ADMIN_TOKEN_TOO_SHORT", "PAID_ACCESS_NO_OWNER_TOKEN"],
        ),
        ({"PAID_ACCESS_MODE": "OPEN"}, "open", False, []),
        (
            {"PAID_ACCESS_MODE": "sometimes"},
            "window",
            False,
            ["PAID_ACCESS_MODE_INVALID", "PAID_ACCESS_NO_OWNER_TOKEN"],
        ),
    ],
    ids=["unset", "token", "short-token", "open", "bad-mode"],
)
def test_settings_fail_closed(environ, mode, has_token, problems):
    settings, found = PaidAccessSettings.from_environ(environ)
    assert (settings.mode, bool(settings.token_digest), found) == (
        mode,
        has_token,
        problems,
    )
    assert TOKEN not in repr(settings)  # only the digest is kept


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 240), ("30", 30), ("0", 1), ("99999", 1440), ("x", 240)],
)
def test_max_minutes_is_bounded(raw, expected):
    environ = {} if raw is None else {"PAID_ACCESS_MAX_MINUTES": raw}
    assert PaidAccessSettings.from_environ(environ)[0].max_minutes == expected


def test_standby_until_opened_then_closes_when_the_window_ends():
    g = gate()
    assert g.state(now=0.0) == "standby"
    assert g.admit("chat", now=1.0) is False
    status = g.open(15, now=10.0)
    assert (status["state"], status["remaining_seconds"]) == ("active", 900)
    assert g.admit("chat", now=909.0) is True
    assert g.admit("chat", now=910.0) is False  # exactly at the end: closed
    counts = g.owner_status(now=911.0)["counts"]
    assert counts == {"chat.admitted": 1, "chat.refused": 2}


def test_minutes_are_clamped_and_zero_closes_now():
    g = gate(max_minutes=30)
    assert g.open(1000, now=0.0)["remaining_seconds"] == 30 * 60
    assert g.open(0, now=5.0)["state"] == "standby"
    assert g.admit("image", now=6.0) is False


def test_idle_close_returns_to_standby_without_use():
    g = gate(idle=5)
    g.open(60, now=0.0)
    assert g.admit("chat", now=200.0) is True  # used: idle timer restarts
    assert g.state(now=200.0 + 299) == "active"
    assert g.state(now=200.0 + 300) == "standby"
    assert g.admit("chat", now=600.0) is False
    assert any(
        e["outcome"] == "idle-closed" for e in g.owner_status(now=601.0)["events"]
    )


def test_open_mode_never_pauses():
    g = gate("open", token="")
    assert g.state(now=0.0) == "open"
    assert g.admit("video", now=1e9) is True


def test_unknown_operations_are_bucketed():
    g = gate("open", token="")
    g.admit("../../etc/passwd", now=0.0)
    assert g.owner_status(now=1.0)["counts"] == {"other.admitted": 1}


@pytest.mark.parametrize(
    ("configured", "presented", "ok"),
    [
        (TOKEN, TOKEN, True),
        (TOKEN, TOKEN + "x", False),
        (TOKEN, "", False),
        ("", "", False),
        ("", TOKEN, False),
        (
            "",
            "\x00unconfigured",
            False,
        ),  # the internal dummy never opens an unconfigured gate
    ],
    ids=["right", "wrong", "empty", "unconfigured-empty", "unconfigured", "dummy"],
)
def test_token_check(configured, presented, ok):
    assert gate(token=configured).verify(presented) is ok


def test_lockout_after_repeated_failures_and_release_after_an_hour():
    g = gate()
    for i in range(LOCKOUT_FAILURES - 1):
        g.note_failure(now=float(i))
    assert g.locked(now=100.0) is False
    g.note_failure(now=100.0)
    assert g.locked(now=101.0) is True
    assert g.locked(now=0.0 + 3600) is False  # the oldest failure aged out


def test_views_separate_public_from_owner_and_bound_the_log():
    g = gate()
    g.open(10, now=0.0)
    for i in range(500):
        g.admit("chat", now=float(i))
    public = g.public_status(now=1.0)
    assert public == {"mode": "window", "state": "active"}
    owner = g.owner_status(now=600.0)
    assert len(owner["events"]) == 200
    assert owner["events"][0]["t"] >= owner["events"][-1]["t"]  # newest first
    assert set(owner) >= {"counts", "events", "remaining_seconds", "scope"}
