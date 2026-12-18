# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Owner-controlled access window for billed backends.

A public proxy whose source is public is probed around the clock. The spend
guard caps a day; this module decides whether billed backends are reachable
**at all** right now. In ``window`` mode the deployment starts in *standby*:
every request that would reach a real (billed) backend is refused before
anything is forwarded, while ``stub/...`` models and ``/health`` keep working.
The owner opens a window of a few minutes (15, 30, 60, ...) when they actually
use the site, and it closes by itself when the window ends or, optionally,
after a stretch with no billed request.

User notes
----------
``PAID_ACCESS_MODE``
    ``window`` (default): standby until the owner opens a window.
    ``open``: billed backends are always reachable (the spend guard still
    applies).
``PROXY_ADMIN_TOKEN``
    A Space **secret** of at least 32 characters with at least 12 distinct
    ones (generate one with ``python -c "import secrets;
    print(secrets.token_urlsafe(32))"``). Without a valid one no window can be
    opened, so a ``window`` deployment stays in standby: fail closed.
``PAID_ACCESS_MAX_MINUTES`` / ``PAID_ACCESS_IDLE_MINUTES``
    Longest window an owner may open (default 240) and an optional automatic
    return to standby after that many minutes without a billed request
    (default 0, off).

Developer notes
---------------
Pure and clock-injected: every method takes ``now`` (seconds on the monotonic
clock, so a wall-clock jump can neither extend nor cut a window), so tests
need no sleeps. The event log shows wall time.
State is process memory (a Space runs one replica); it resets to standby on
restart, which is the safe direction. The owner token is never stored: only
its SHA-256 digest, compared in constant time. The event log is a bounded
ring with no client identity in it.
"""

from __future__ import annotations

import collections
import hashlib
import hmac
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "LOCKOUT_FAILURES",
    "MIN_TOKEN_CHARS",
    "MIN_TOKEN_DISTINCT",
    "PAID_ACCESS_MODES",
    "PaidAccessGate",
    "PaidAccessSettings",
    "token_digest",
]

PAID_ACCESS_MODES = ("window", "open")
MIN_TOKEN_CHARS = 32
#: A token of 32 characters drawn from fewer distinct symbols is a pattern,
#: not a secret (``aaaa...``, ``abab...``): refuse it.
MIN_TOKEN_DISTINCT = 12
#: Bounded labels a caller may record; anything else is stored as ``other``.
OPERATIONS = ("chat", "document", "image", "audio", "video")
_MAX_EVENTS = 200
#: Failed owner-token checks per rolling hour before owner control locks.
LOCKOUT_FAILURES = 50
_LOCKOUT_SECONDS = 3600


def token_digest(token: str) -> bytes:
    """Return the SHA-256 digest of *token* (the only form ever kept)."""
    return hashlib.sha256(str(token).encode("utf-8")).digest()


@dataclass(frozen=True)
class PaidAccessSettings:
    """
    Validated settings of the access window.

    Parameters
    ----------
    mode : str
        ``window`` or ``open``.
    token_digest : bytes
        SHA-256 of the owner token, or ``b""`` when none is configured.
    max_minutes : int
        Longest window an owner may open, 1..1440.
    idle_minutes : int
        Close an open window after this many minutes without a billed
        request; ``0`` disables it.
    """

    mode: str
    token_digest: bytes
    max_minutes: int
    idle_minutes: int

    @classmethod
    def from_environ(
        cls, environ: Mapping[str, str]
    ) -> tuple[PaidAccessSettings, list[str]]:
        """
        Read the settings, never failing: a bad value falls back to the safe one.

        Returns
        -------
        tuple
            ``(settings, problems)``; each problem is a bounded code for the
            startup log, never the value.
        """
        problems: list[str] = []
        mode = (
            str(environ.get("PAID_ACCESS_MODE", "window")).strip().lower() or "window"
        )
        if mode not in PAID_ACCESS_MODES:
            problems.append("PAID_ACCESS_MODE_INVALID")
            mode = "window"
        token = str(environ.get("PROXY_ADMIN_TOKEN", "")).strip()
        digest = b""
        if token and len(token) < MIN_TOKEN_CHARS:
            problems.append("PROXY_ADMIN_TOKEN_TOO_SHORT")
        elif token and len(set(token)) < MIN_TOKEN_DISTINCT:
            problems.append("PROXY_ADMIN_TOKEN_TOO_SIMPLE")
        elif token:
            digest = token_digest(token)
        if mode == "window" and not digest:
            problems.append("PAID_ACCESS_NO_OWNER_TOKEN")
        return (
            cls(
                mode=mode,
                token_digest=digest,
                max_minutes=_bounded_int(
                    environ.get("PAID_ACCESS_MAX_MINUTES"), 240, 1, 1440
                ),
                idle_minutes=_bounded_int(
                    environ.get("PAID_ACCESS_IDLE_MINUTES"), 0, 0, 1440
                ),
            ),
            problems,
        )


def _bounded_int(raw: object, default: int, low: int, high: int) -> int:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(low, min(value, high))


class PaidAccessGate:
    """
    Standby / open-window state, usage counters and a bounded event log.

    Parameters
    ----------
    settings : PaidAccessSettings
        Validated settings.

    Examples
    --------
    >>> gate = PaidAccessGate(
    ...     PaidAccessSettings("window", token_digest("x" * 32), 60, 0)
    ... )
    >>> gate.state(now=0.0)
    'standby'
    >>> gate.open(15, now=0.0)["state"]
    'active'
    >>> gate.admit("chat", now=60.0), gate.admit("chat", now=15 * 60.0)
    (True, False)
    """

    def __init__(self, settings: PaidAccessSettings) -> None:
        self.settings = settings
        self._until = 0.0
        self._last_use = 0.0
        self._opened_at = 0.0
        self._counts: collections.Counter[str] = collections.Counter()
        self._events: collections.deque[tuple[float, str, str]] = collections.deque(
            maxlen=_MAX_EVENTS
        )
        self._failures: collections.deque[float] = collections.deque(
            maxlen=LOCKOUT_FAILURES
        )
        self._wall_offset = time.time() - time.monotonic()

    # -- authority --------------------------------------------------------
    def owner_configured(self) -> bool:
        """Whether an owner token is configured (a window can be opened)."""
        return bool(self.settings.token_digest)

    def verify(self, presented: str) -> bool:
        """
        Check a presented owner token in constant time.

        An unconfigured token never verifies, and an empty presentation is
        compared against a fixed dummy so timing does not reveal either case.
        """
        expected = self.settings.token_digest or token_digest("\x00unconfigured")
        ok = hmac.compare_digest(token_digest(presented or ""), expected)
        return bool(ok and self.settings.token_digest and presented)

    def note_failure(self, *, now: float | None = None) -> None:
        """Record one failed token check (process-wide, across all addresses)."""
        now = time.monotonic() if now is None else now
        self._failures.append(now)
        self._record(now, "owner", "auth-failed")

    def locked(self, *, now: float | None = None) -> bool:
        """Whether :data:`LOCKOUT_FAILURES` failures fell within the last hour."""
        now = time.monotonic() if now is None else now
        return (
            len(self._failures) >= LOCKOUT_FAILURES
            and now - self._failures[0] < _LOCKOUT_SECONDS
        )

    # -- state ------------------------------------------------------------
    def state(self, *, now: float | None = None) -> str:
        """``open`` (mode open), ``active`` (window open) or ``standby``."""
        if self.settings.mode == "open":
            return "open"
        now = time.monotonic() if now is None else now
        if now >= self._until:
            return "standby"
        idle = self.settings.idle_minutes * 60
        if idle and now - max(self._last_use, self._opened_at) >= idle:
            self._until = 0.0
            self._record(now, "window", "idle-closed")
            return "standby"
        return "active"

    def open(self, minutes: int, *, now: float | None = None) -> dict[str, Any]:
        """Open (or replace) a window of *minutes*, clamped to the maximum; 0 closes it."""
        now = time.monotonic() if now is None else now
        minutes = max(0, min(int(minutes), self.settings.max_minutes))
        if minutes == 0:
            self._until = 0.0
            self._record(now, "window", "closed")
        else:
            self._until = now + minutes * 60
            self._opened_at = now
            self._record(now, "window", f"opened-{minutes}m")
        return self.owner_status(now=now)

    def admit(self, operation: str, *, now: float | None = None) -> bool:
        """Count one billed request; return whether it may reach the backend."""
        now = time.monotonic() if now is None else now
        label = operation if operation in OPERATIONS else "other"
        allowed = self.state(now=now) in {"open", "active"}
        self._counts[f"{label}.{'admitted' if allowed else 'refused'}"] += 1
        if allowed:
            self._last_use = now
        self._record(now, label, "admitted" if allowed else "refused")
        return allowed

    def _record(self, now: float, operation: str, outcome: str) -> None:
        # Deadlines use the monotonic clock (immune to wall-clock jumps); the
        # log shows wall time, derived once from the offset between the two.
        self._events.append((round(now + self._wall_offset, 3), operation, outcome))

    # -- views ------------------------------------------------------------
    def public_status(self, *, now: float | None = None) -> dict[str, Any]:
        """Return what anyone may see: the mode and whether real models are reachable."""
        return {"mode": self.settings.mode, "state": self.state(now=now)}

    def owner_status(self, *, now: float | None = None) -> dict[str, Any]:
        """Return the owner's view: remaining time, counters and the recent events."""
        now = time.monotonic() if now is None else now
        state = self.state(now=now)
        return {
            "mode": self.settings.mode,
            "state": state,
            "remaining_seconds": (
                max(0, int(self._until - now)) if state == "active" else 0
            ),
            "max_minutes": self.settings.max_minutes,
            "idle_minutes": self.settings.idle_minutes,
            "counts": dict(sorted(self._counts.items())),
            "events": [
                {"t": t, "operation": op, "outcome": outcome}
                for t, op, outcome in reversed(self._events)
            ],
            "scope": "process",
        }
