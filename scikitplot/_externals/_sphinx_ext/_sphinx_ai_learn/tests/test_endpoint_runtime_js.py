"""``endpoint-runtime.js`` in Node: bridges, model discovery, selection, refusal."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parents[1] / "_static" / "endpoint-runtime.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

# The proxy's status document (``GET /``) carries the catalog under
# ``capabilities``: the shape the live Space returns.
CATALOG = {
    "status": "ok",
    "capabilities": {
      "generation_catalog": {
        "contract": "scikitplot-generation-catalog-v1",
        "modalities": [
            {
                "modality": "text",
                "backends": [
                    {"id": "org/live-a", "provider": "custom", "execution": "live"},
                    {"id": "team/*", "provider": "self_hosted", "execution": "live"},
                    {"id": "stub/echo", "provider": "stub", "execution": "test"},
                    {"id": "stub/echo", "provider": "stub", "execution": "test"},
                    {"id": 7, "provider": "x", "execution": "live"},
                ],
            },
            {"modality": "image", "backends": []},
        ],
      }
    },
}

# Loads the script into a fresh context per scenario and prints what the
# studios would see. ``fetch`` answers from the scenario; nothing leaves Node.
HARNESS = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const scenario = JSON.parse(process.argv[2]);
const events = [];
const requests = [];
const store = new Map(Object.entries(scenario.stored || {}));
const window = {
  AI_LEARN_ENDPOINT_CONFIG: scenario.config,
  localStorage: {getItem: k => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v))},
  setTimeout: (fn, ms) => 1, clearTimeout: () => {},
  dispatchEvent: e => events.push(e.type),
  fetch: (url, init) => {
    requests.push({url, credentials: init.credentials, mode: init.mode});
    if (scenario.fail) return Promise.reject(new Error('offline'));
    return Promise.resolve({ok: true, json: () => Promise.resolve(scenario.packet)});
  },
};
if (scenario.preinstalled) window.AI_ASSISTANT_MODEL_API = {preinstalled: true};
const context = {window, CustomEvent: class { constructor(type) { this.type = type; } },
                 AbortController, Promise, Object, Array, String, JSON};
vm.createContext(context);
vm.runInContext(source, context);
const models = window.AI_ASSISTANT_MODEL_API, endpoints = window.AI_ASSISTANT_ENDPOINT_API;
const ids = () => (models && models.listModels ? models.listModels().map(r => r.id) : null);
(async () => {
  const before = ids();
  const changes = [];
  if (models && models.onChange) models.onChange(s => changes.push(s.active && s.active.id));
  await new Promise(r => setImmediate(r)); await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));
  const out = {before, after: ids(), events, requests, changes,
               installed: !!(models && models.listModels)};
  if (out.installed) {
    const state = models.getState();
    out.source = state.source; out.active = state.active && state.active.id;
    out.rejectUnknown = models.selectModel('not/listed');
    out.selectSecond = out.after.length > 1 ? models.selectModel(out.after[1]) : null;
    out.activeAfter = models.getState().active && models.getState().active.id;
    out.stored = [...store.entries()];
    out.chat = endpoints.resolveEndpoint('chat');
    out.image = endpoints.resolveEndpoint('image');
    out.unknownFeature = endpoints.resolveEndpoint('share');
    out.proto = endpoints.resolveEndpoint('__proto__');
    out.profile = endpoints.getProfile(endpoints.getActiveProfile());
    out.otherProfile = endpoints.getProfile('other');
    out.frozen = Object.isFrozen(models) && Object.isFrozen(endpoints);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def run(**scenario):
    result = subprocess.run(
        [NODE, "-e", HARNESS, str(SCRIPT), json.dumps(scenario)],
        capture_output=True,
        text=True, encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def config(**overrides):
    value = {"contract": "ai-learn-endpoint-v1", "base": "https://p.example.org/", "models": [], "stub_models": True}
    value.update(overrides)
    return value


def test_bridges_follow_the_proxy_catalog_and_include_its_stubs():
    out = run(config=config(), packet=CATALOG)
    assert out["installed"] and out["frozen"]
    assert out["events"] == ["ai-assistant-model-api-ready"]
    assert out["requests"] == [{"url": "https://p.example.org/", "credentials": "omit", "mode": "cors"}]
    assert out["before"] == []
    assert out["after"] == ["org/live-a", "stub/echo"]  # no wildcard, no duplicate, no bad id
    assert out["changes"] == ["org/live-a", "stub/echo"]  # discovery, then the selection
    assert out["source"] == "ai-learn-endpoint"
    assert out["chat"] == "https://p.example.org/v1/chat/completions"
    assert out["image"] == "https://p.example.org/v1/image"
    assert out["unknownFeature"] == "" and out["proto"] == ""
    assert out["profile"]["base"] == "https://p.example.org" and out["otherProfile"] is None


def test_site_models_win_over_discovery_and_stubs_can_be_turned_off():
    out = run(config=config(models=["org/site-b", "org/site-a"], stub_models=False), packet=CATALOG)
    assert out["before"] == out["after"] == ["org/site-b", "org/site-a"]
    with_stubs = run(config=config(models=["org/site-b"]), packet=CATALOG)
    assert with_stubs["after"] == ["org/site-b", "stub/echo"]


def test_selection_is_validated_and_remembered_per_proxy():
    out = run(config=config(models=["org/one", "org/two"]), packet=CATALOG)
    assert out["active"] == "org/one"
    assert out["rejectUnknown"] is False
    assert out["selectSecond"] is True and out["activeAfter"] == "org/two"
    assert out["stored"] == [["ai-learn-endpoint-model:https://p.example.org", "org/two"]]
    again = run(config=config(models=["org/one", "org/two"]), packet=CATALOG, stored=dict(out["stored"]))
    assert again["active"] == "org/two"
    stale = run(config=config(models=["org/one"]), packet=CATALOG, stored=dict(out["stored"]))
    assert stale["active"] == "org/one"  # a remembered model the site no longer lists


def test_an_unreachable_or_foreign_proxy_keeps_the_site_models():
    offline = run(config=config(models=["org/one"]), fail=True)
    assert offline["after"] == ["org/one"]
    other = {**CATALOG["capabilities"]["generation_catalog"], "contract": "other-catalog-v9"}
    foreign = run(config=config(), packet={"capabilities": {"generation_catalog": other}})
    assert foreign["after"] == [] and foreign["changes"] == []  # an unknown contract is not read


@pytest.mark.parametrize(
    "scenario",
    [
        {"config": None},
        {"config": {"contract": "other", "base": "https://p.example.org"}},
        {"config": {"contract": "ai-learn-endpoint-v1", "base": ""}},
        {"config": config(), "preinstalled": True},
    ],
    ids=["no-config", "foreign-contract", "no-base", "assistant-present"],
)
def test_the_runtime_stays_out_of_the_way(scenario):
    out = run(packet=CATALOG, **scenario)
    assert out["requests"] == [] and out["events"] == []
    assert not out["installed"]


def test_the_runtime_reads_the_catalog_where_the_proxy_publishes_it():
    """The fixture above must match the real status document, not an invented one.

    Before this test the runtime read ``packet.generation_catalog``, the
    fixture had the same invented shape, and every real proxy (which nests
    the catalog under ``capabilities``) gave an empty live model list.
    """
    proxy = (
        Path(__file__).resolve().parents[2] / "_sphinx_ai_assistant" / "_hf_spaces_proxy" / "_space" / "_server.py"
    )
    if not proxy.is_file():
        pytest.skip("the proxy source is not installed next to this extension")
    src = proxy.read_text(encoding="utf-8")
    # Where the catalog sits, not how the proxy builds it: "/" and "/health".
    assert len(re.findall(r'^ +"capabilities": _public_capabilities\(', src, re.M)) == 2
    assert 'caps["generation_catalog"] = build_generation_catalog(' in src
    runtime = SCRIPT.read_text(encoding="utf-8")
    ui = (SCRIPT.parent / "generation-ui.js").read_text(encoding="utf-8")
    assert "packet && packet.capabilities" in runtime and "caps && caps.generation_catalog" in runtime
    assert "body.capabilities && body.capabilities.generation_catalog" in ui
    old = run(config=config(), packet={"generation_catalog": CATALOG["capabilities"]["generation_catalog"]})
    assert old["after"] == []  # the invented top-level shape is not read
