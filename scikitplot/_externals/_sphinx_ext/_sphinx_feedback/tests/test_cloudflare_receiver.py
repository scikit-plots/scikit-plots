"""
The reference Cloudflare Worker receiver agrees with the Python webhook sender.

Notes
-----
The Worker runs under Node (WebCrypto, ``Request`` and ``Response`` are
globals from Node 18) against an in-memory stand-in for D1 that keeps the one
property the Worker relies on: ``INSERT ... ON CONFLICT DO NOTHING`` reports
``changes`` 1 or 0. Bodies and signatures are produced by the Python sender,
so a drift in either side fails here. Skipped where Node is not installed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from .._contracts import (
    build_feedback_event,
    feedback_event_request_hash,
)
from .._service._webhook import delivery_body, sign

WORKER = Path(__file__).resolve().parents[1] / "_service" / "receivers" / "cloudflare_worker.js"
NODE = shutil.which("node")
SECRET = "worker-secret"  # noqa: S105 - test value

HARNESS = r"""
import { pathToFileURL } from "node:url";
const [workerPath, casesJson] = process.argv.slice(1);
const worker = await import(pathToFileURL(workerPath).href);
const rows = new Map();
const db = {
  prepare(sql) {
    return {
      bind(...args) {
        return {
          async run() {
            if (rows.has(args[0])) return { meta: { changes: 0 } };
            rows.set(args[0], { request_hash: args[1], site_id: args[2], channel: args[3],
                                page_id: args[4], event_json: args[5] });
            return { meta: { changes: 1 } };
          },
          async first() { return rows.get(args[0]) || null; },
        };
      },
    };
  },
};
const env = { FEEDBACK_DB: db, FEEDBACK_WEBHOOK_TOKEN: process.env.SECRET };
const out = [];
for (const c of JSON.parse(casesJson)) {
  const response = await worker.default.fetch(
    new Request("https://ingest.example" + c.path, {
      method: c.method,
      headers: { "content-type": "application/json", "x-feedback-signature-256": c.signature },
      body: c.method === "POST" ? c.body : undefined,
    }),
    env,
  );
  out.push({ status: response.status, body: await response.json() });
}
console.log(JSON.stringify({ replies: out, rows: [...rows.values()] }));
"""


def _event(rating):
    return build_feedback_event(
        {
            "contract": "page.feedback-request.v2",
            "action": "submit",
            "site_id": "docs",
            "channel": "0.5",
            "page_id": "guide/install",
            "feedback_id": "feedback-" + "7" * 48,
            "rating": rating,
            "mode": "quick",
            "contributor": {"display_name": ""},
        }
    )


def _case(rating, *, secret=SECRET, path="/v1/events", method="POST", edit=None):
    event = _event(rating)
    request_hash = feedback_event_request_hash(event)
    if edit is not None:
        # A sender may sign any bytes: the Worker must judge the content.
        edit(event)
    body = delivery_body(event, request_hash).decode("utf-8")
    return {
        "path": path,
        "method": method,
        "body": body,
        "signature": sign(secret, body.encode("utf-8")),
    }


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_worker_stores_once_replays_conflicts_and_checks_signatures():
    cases = [
        _case(1),
        _case(1),
        _case(-1),
        _case(1, secret="wrong"),
        _case(1, path="/elsewhere"),
        _case(1, method="GET"),
        _case(1, edit=lambda e: e.update(contract="page.feedback-event.v1")),
        _case(1, edit=lambda e: e.pop("channel")),
    ]
    # Inherit the environment: on Windows a child needs ``SystemRoot`` (and
    # friends) to initialise its system libraries, as the ``subprocess``
    # documentation states for ``env``; a two-variable environment failed the
    # Windows leg only. ``NODE_OPTIONS`` is dropped so a developer's shell
    # cannot inject flags into the harness.
    env = {key: value for key, value in os.environ.items() if key != "NODE_OPTIONS"}
    env["SECRET"] = SECRET
    result = subprocess.run(  # noqa: S603 - fixed argv
        [NODE, "--input-type=module", "-e", HARNESS, str(WORKER), json.dumps(cases)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
        check=False,
    )
    # Report Node's own error: ``check=True`` showed only the exit status.
    assert result.returncode == 0, (
        f"node exited {result.returncode}\n--- stderr ---\n{result.stderr}"
    )
    output = json.loads(result.stdout)
    replies = output["replies"]
    statuses = [reply["status"] for reply in replies]
    assert statuses == [202, 202, 409, 401, 404, 405, 422, 422]
    assert replies[6]["body"] == {"error": "invalid_delivery"}
    # One row, and its index columns are the event's own identity.
    assert len(output["rows"]) == 1
    row = output["rows"][0]
    assert (row["site_id"], row["channel"], row["page_id"]) == ("docs", "0.5", "guide/install")
    assert json.loads(row["event_json"])["channel"] == "0.5"
    assert replies[0]["body"]["status"] == "accepted"
    assert replies[1]["body"]["status"] == "replay"
    assert replies[0]["body"]["feedback_id"] == "feedback-" + "7" * 48
