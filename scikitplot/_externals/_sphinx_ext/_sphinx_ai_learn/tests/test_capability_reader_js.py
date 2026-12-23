"""The shared capability reader in ``generation-ui.js``, run in Node."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
STATIC = Path(__file__).resolve().parents[1] / "_static"
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node.js")

CATALOG = {
    "contract": "scikitplot-generation-catalog-v1",
    "modalities": [
        {
            "modality": "image",
            "state": "live",
            "preferred": "openai-images",
            "backends": [
                {"id": "openai-images", "execution": "live"},
                {"id": "stub-image", "execution": "test"},
            ],
            "reason": "renderer-configured",
        },
        {"modality": "audio", "state": "test", "preferred": "stub-audio",
         "backends": [{"id": "stub-audio", "execution": "test"}], "reason": "renderer-configured"},
        {"modality": "video", "state": "unavailable", "preferred": None, "backends": [],
         "reason": "disabled-by-operator"},
        {"modality": "text", "state": "bogus", "backends": []},
    ],
}

HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const scenario = JSON.parse(process.argv[2]);
const requests = [];
let clock = 1000;
const doc = {querySelectorAll: () => [], querySelector: () => null, addEventListener() {},
             removeEventListener() {}, createElement: () => ({})};
const window = {addEventListener() {}, removeEventListener() {}, setTimeout, clearTimeout,
                location: {origin: 'https://site.example', href: 'https://site.example/'}};
const fakeFetch = window.fetch = (url) => {
  requests.push(url);
  const answer = scenario.answers[Math.min(requests.length - 1, scenario.answers.length - 1)];
  if (answer === 'offline') return Promise.reject(new TypeError('Failed to fetch'));
  return Promise.resolve(new Response(JSON.stringify(answer.body),
    {status: answer.status || 200, headers: {'Content-Type': 'application/json'}}));
};
const DateShim = {now: () => clock};
const ctx = {window, document: doc, console, URL, Map, Set, Promise, Date: DateShim, JSON, Object,
             Array, String, Number, AbortController, TextDecoder, Response, Headers, Blob,
             setTimeout, clearTimeout, fetch: fakeFetch};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);
const ui = window.AI_LEARN_GENERATION_UI;
(async () => {
  const out = {};
  if (scenario.pure) {
    const body = scenario.pure;
    out.image = ui.catalogEntry(body, 'image');
    out.audio = ui.catalogEntry(body, 'audio');
    out.video = ui.catalogEntry(body, 'video');
    out.text = ui.catalogEntry(body, 'text');
    out.missing = ui.catalogEntry(body, 'whiteboard');
  } else {
    const results = [];
    for (const step of scenario.steps) {
      clock += step.advance || 0;
      try {
        const calls = Array.from({length: step.parallel || 1}, () =>
          ui.discoverCapabilities(step.base, {fresh: step.fresh === true}));
        const packets = await Promise.all(calls);
        results.push({ok: true, same: packets.every(p => p === packets[0]), status: packets[0].response.status});
      } catch (error) { results.push({ok: false, error: String(error.message || error)}); }
    }
    out.results = results;
    out.requests = requests;
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def run(**scenario):
    result = subprocess.run(
        [NODE, "-e", HARNESS, str(STATIC / "generation-ui.js"), json.dumps(scenario)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def body(catalog=CATALOG):
    return {"capabilities": {"generation_catalog": catalog}}


OK = {"body": body()}


@needs_node
def test_catalog_rows_are_validated_per_modality():
    out = run(pure=body())
    assert out["image"]["state"] == "live" and out["image"]["preferred"] == "openai-images"
    assert out["audio"]["state"] == "test"
    assert out["video"] == {"modality": "video", "state": "unavailable", "preferred": None,
                            "backends": [], "reason": "disabled-by-operator"}
    assert out["text"] is None  # unknown state
    assert out["missing"] is None


@needs_node
@pytest.mark.parametrize("catalog", [None, {**CATALOG, "contract": "other-v9"}])
def test_no_catalog_or_a_foreign_one_says_nothing(catalog):
    assert run(pure=body(catalog=catalog))["image"] is None


@needs_node
def test_a_preferred_id_without_a_backend_row_is_not_trusted():
    catalog = {"contract": CATALOG["contract"], "modalities": [
        {"modality": "image", "state": "live", "preferred": "ghost", "backends": [
            {"id": "openai-images", "execution": "live"}]}]}
    out = run(pure=body(catalog=catalog))
    assert out["image"]["preferred"] is None


@needs_node
def test_studios_on_one_page_share_one_request_per_base():
    out = run(answers=[OK], steps=[
        {"base": "https://p.example.org/v1/image", "parallel": 4},
        {"base": "https://p.example.org", "advance": 1000},
    ])
    assert out["requests"] == ["https://p.example.org/"]
    assert out["results"][0]["same"] and out["results"][1]["ok"]


@needs_node
def test_a_recheck_after_the_ttl_or_on_request_reaches_the_server():
    out = run(answers=[OK], steps=[
        {"base": "https://p.example.org"},
        {"base": "https://p.example.org", "advance": 31000},
        {"base": "https://p.example.org", "fresh": True},
    ])
    assert len(out["requests"]) == 3


@needs_node
def test_failures_are_not_cached():
    out = run(answers=["offline", {"body": {}, "status": 503}, OK], steps=[
        {"base": "https://p.example.org"},
        {"base": "https://p.example.org"},
        {"base": "https://p.example.org"},
        {"base": "https://p.example.org"},
    ])
    assert [r["ok"] for r in out["results"]] == [False, False, True, True]
    assert out["results"][1]["error"] == "HTTP 503"
    assert len(out["requests"]) == 3


@needs_node
def test_the_cache_is_bounded():
    steps = [{"base": f"https://p{i}.example.org"} for i in range(9)] + [{"base": "https://p0.example.org"}]
    out = run(answers=[OK], steps=steps)
    assert len(out["requests"]) == 10  # p0 was evicted after 8 newer bases


@needs_node
def test_no_base_is_refused_without_a_request():
    out = run(answers=[OK], steps=[{"base": ""}])
    assert out["results"] == [{"ok": False, "error": "No runtime base to discover."}]
    assert out["requests"] == []
