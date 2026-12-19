"""Durable SQLite feedback provider with conflict-safe idempotency."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

from .._contracts import (
    FeedbackConflictError,
    canonical_event_bytes,
    feedback_event_request_hash,
    normalize_channel,
    normalize_page_revision,
    normalize_site_id,
    parse_feedback_event,
    tally_pages,
    validate_request_hash,
)

if TYPE_CHECKING:
    from typing import Any

#: ``PRAGMA user_version`` of a database this store writes. A file with any
#: other non-zero value, or an unversioned file that already holds the table,
#: was written by an older store and is refused instead of half-read.
SCHEMA_VERSION = 2
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS feedback_events (
    feedback_id TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    site_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    page_id TEXT NOT NULL,
    event_json TEXT NOT NULL
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS feedback_events_page_idx
ON feedback_events(site_id, channel, page_id)""",
)


class SQLiteFeedbackStore:
    """Small transactional event store; no participant/network identity columns."""

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        self.path = Path(path)
        self.busy_timeout_ms = max(100, min(int(busy_timeout_ms), 30_000))

    def _setup_with_retry(self, conn: sqlite3.Connection) -> None:
        """
        Establish WAL/schema with bounded retry for first-open races.

        SQLite's busy timeout does not reliably cover every journal-mode transition.
        Concurrent first connections can therefore observe ``database is locked``
        before ordinary transactional retry behavior applies. Keep that race inside
        this initialization boundary rather than surfacing it as a failed feedback
        submission.
        """
        deadline = time.monotonic() + self.busy_timeout_ms / 1000
        delay = 0.005
        while True:
            try:
                mode = str(
                    conn.execute("PRAGMA journal_mode").fetchone()[0],
                ).lower()
                if mode != "wal":
                    mode = str(
                        conn.execute("PRAGMA journal_mode=WAL").fetchone()[0],
                    ).lower()
                    if mode != "wal":
                        raise sqlite3.OperationalError(
                            "unable to enable WAL journal mode",
                        )
                self._ensure_schema(conn)
                return
            except sqlite3.OperationalError as exc:  # ruff: ignore[try-except-in-loop]
                locked = "locked" in str(exc).lower() or "busy" in str(exc).lower()
                if not locked or time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.1)

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        """
        Create the current schema, or refuse a file an older store wrote.

        The version check, the ``CREATE`` statements and the version stamp run
        in one ``BEGIN IMMEDIATE`` transaction, so a second process opening the
        same new file waits for the first and then sees a stamped schema; it
        never sees the table without its version and takes it for an old file.
        ``executescript`` is not used: it commits before running.
        """
        conn.execute("BEGIN IMMEDIATE")
        try:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if (
                version == 0
                and conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'feedback_events'"
                ).fetchone()
            ):
                version = 1
            if version not in (0, SCHEMA_VERSION):
                raise sqlite3.DatabaseError(
                    f"feedback database {self.path.name!r} has schema version "
                    f"{version}; this store reads version {SCHEMA_VERSION} only. "
                    "Point FEEDBACK_SQLITE_PATH at a new file."
                )
            if version == 0:
                for statement in _SCHEMA:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.path,
            timeout=self.busy_timeout_ms / 1000,
            isolation_level=None,
        )
        try:
            conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
            self._setup_with_retry(conn)
            conn.execute("PRAGMA synchronous=FULL")
            return conn
        except Exception:
            conn.close()
            raise

    def put(
        self, *, feedback_id: str, request_hash: str, event: dict[str, Any]
    ) -> dict[str, Any]:
        normalized = parse_feedback_event(event)
        if feedback_id != normalized["feedback"]["id"]:
            raise ValueError("feedback_id does not match the durable event")
        validate_request_hash(request_hash)
        expected_hash = feedback_event_request_hash(normalized)
        if request_hash != expected_hash:
            raise ValueError("request_hash does not match the durable feedback event")
        event_json = canonical_event_bytes(normalized).decode("utf-8").rstrip("\n")
        # closing() releases the handle; the inner `with conn` keeps the
        # rollback-on-error transaction semantics.
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT request_hash, event_json FROM feedback_events WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            if row is not None:
                if row[0] != request_hash or row[1] != event_json:
                    conn.rollback()
                    raise FeedbackConflictError(
                        "feedback_id was already used for different feedback content"
                    )
                conn.commit()
                return {
                    "status": "replay",
                    "provider": "sqlite",
                    "feedback_id": feedback_id,
                    "request_hash": request_hash,
                }
            conn.execute(
                "INSERT INTO feedback_events(feedback_id, request_hash, site_id, "
                "channel, page_id, event_json) VALUES(?,?,?,?,?,?)",
                (
                    feedback_id,
                    request_hash,
                    normalized["site_id"],
                    normalized["channel"],
                    normalized["page_id"],
                    event_json,
                ),
            )
            conn.commit()
            return {
                "status": "accepted",
                "provider": "sqlite",
                "feedback_id": feedback_id,
                "request_hash": request_hash,
            }

    def events(
        self, *, site_id: str | None = None, channel: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Return stored events, optionally of one site and one channel.

        Parameters
        ----------
        site_id : str or None, default None
            Only this site's events.
        channel : str or None, default None
            Only this channel's events; needs *site_id*.

        Returns
        -------
        list of dict
            Canonical events, ordered by site, channel, page and feedback ID.

        Raises
        ------
        ValueError
            If *channel* is given without *site_id*, or an identifier is invalid.
        sqlite3.DatabaseError
            If a stored row does not match its own canonical event.
        """
        where: list[str] = []
        params: list[str] = []
        if site_id is not None:
            where.append("site_id = ?")
            params.append(normalize_site_id(site_id))
        if channel is not None:
            if site_id is None:
                raise ValueError("a channel filter needs a site_id filter")
            where.append("channel = ?")
            params.append(normalize_channel(channel))
        query = (
            "SELECT feedback_id, request_hash, site_id, channel, page_id, event_json "
            "FROM feedback_events"
            + (" WHERE " + " AND ".join(where) if where else "")
            + " ORDER BY site_id, channel, page_id, feedback_id"
        )
        # closing() releases the handle; the inner `with conn` keeps the
        # rollback-on-error transaction semantics.
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(query, params).fetchall()
        events: list[dict[str, Any]] = []
        for (
            stored_id,
            stored_hash,
            stored_site,
            stored_channel,
            stored_page,
            raw_json,
        ) in rows:
            try:
                decoded = json.loads(raw_json)
                event = parse_feedback_event(decoded)
                canonical = canonical_event_bytes(event).decode("utf-8").rstrip("\n")
                expected_hash = feedback_event_request_hash(event)
            except (json.JSONDecodeError, ValueError, RecursionError) as exc:
                raise sqlite3.DatabaseError(
                    "stored feedback event is invalid",
                ) from exc
            if canonical != raw_json:
                raise sqlite3.DatabaseError(
                    "stored feedback event is not canonical",
                )
            if (
                stored_id != event["feedback"]["id"]
                or stored_site != event["site_id"]
                or stored_channel != event["channel"]
                or stored_page != event["page_id"]
                or stored_hash != expected_hash
            ):
                raise sqlite3.DatabaseError(
                    "stored feedback event metadata does not match canonical event content"
                )
            events.append(event)
        return events

    def aggregate(
        self, *, site_id: str, channel: str, page_revision: str | None = None
    ) -> dict[str, dict[str, int]]:
        """Return the page tally of one site and channel (see ``tally_pages``)."""
        revision_filter: str | None = None
        if page_revision not in (None, ""):
            revision_filter = normalize_page_revision(page_revision)
            if not revision_filter:
                raise ValueError(
                    "revision-scoped aggregate requires a non-empty page_revision",
                )
        events = self.events(site_id=site_id, channel=channel)
        return tally_pages(
            event
            for event in events
            if revision_filter is None
            or event.get("page_revision", "") == revision_filter
        )
