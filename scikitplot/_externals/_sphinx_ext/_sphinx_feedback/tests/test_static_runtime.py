"""
The browser controller, run under Node, agrees with the Python contract.

Notes
-----
``test_static.py`` reads the script's text; this module runs it. A minimal
stand-in DOM (enough for the controller's own calls), an in-memory
``sessionStorage`` and a fixed random source make the feedback ID known in
advance, so Python computes the request commitment first and the fake
service answers with it. The controller accepts a receipt only when its own
commitment matches, so "accepted" proves that browser and service hash the
same canonical request, channel included. Skipped where Node is not
installed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from .._contracts import feedback_request_hash, parse_feedback_request

SCRIPT = Path(__file__).resolve().parents[1] / "_static" / "sphinx-feedback.js"
NODE = shutil.which("node")
#: The fixed random source fills every byte with this value.
RANDOM_BYTE = 0xAB
FEEDBACK_ID = "feedback-" + f"{RANDOM_BYTE:02x}" * 24

HARNESS = r"""
import { readFileSync } from "node:fs";
const [scriptPath, configJson, answerHash] = process.argv.slice(1);

const kebab = (name) => name.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase());
class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.attributes = new Map();
    this.children = [];
    this.listeners = {};
    this.isConnected = true;
    this.textContent = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    const element = this;
    this.dataset = new Proxy({}, {
      get: (_t, key) => element.attributes.get("data-" + kebab(String(key))),
      set: (_t, key, value) => {
        element.attributes.set("data-" + kebab(String(key)), String(value));
        return true;
      },
    });
  }
  set className(value) { this.attributes.set("class", value); }
  get className() { return this.attributes.get("class") || ""; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.has(name) ? this.attributes.get(name) : null; }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.children.push(node); return node; }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  remove() { this.isConnected = false; }
  focus() {}
  *walk() { for (const child of this.children) { yield child; yield* child.walk(); } }
  matches(selector) {
    const attr = /^\[([a-z-]+)(?:="([^"]*)")?\]$/.exec(selector);
    if (attr) {
      return this.attributes.has(attr[1]) &&
        (attr[2] === undefined || this.attributes.get(attr[1]) === attr[2]);
    }
    return /^[a-z]+$/.test(selector) && this.tagName === selector.toUpperCase();
  }
  querySelectorAll(selector) { return [...this.walk()].filter((n) => n.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
}

const body = new Element("body");
const configNode = new Element("script");
configNode.textContent = configJson;
globalThis.window = globalThis;
window.addEventListener = () => {};
globalThis.document = {
  readyState: "complete",
  body,
  createElement: (tag) => new Element(tag),
  createElementNS: (_ns, tag) => new Element(tag),
  getElementById: (id) => (id === "sphinx-feedback-config" ? configNode : null),
  querySelector: (s) => body.querySelector(s),
  querySelectorAll: (s) => body.querySelectorAll(s),
  addEventListener: () => {},
};
const store = new Map();
globalThis.sessionStorage = {
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
};
const realCrypto = globalThis.crypto;
Object.defineProperty(globalThis, "crypto", {
  value: {
    subtle: realCrypto.subtle,
    getRandomValues: (bytes) => bytes.fill(__RANDOM_BYTE__),
  },
  configurable: true,
});
let sent = null;
globalThis.fetch = async (_url, init) => {
  sent = init.body;
  const request = JSON.parse(init.body);
  return new Response(JSON.stringify({
    ok: true,
    contract: "page.feedback-receipt.v1",
    feedback_id: request.feedback_id,
    status: "accepted",
    request_hash: answerHash,
  }), { status: 202, headers: { "content-type": "application/json" } });
};

(0, eval)(readFileSync(scriptPath, "utf-8"));
const controller = window.__SPHINX_FEEDBACK_CONTROLLER__;
if (controller) await controller.send(1, "quick", "", "");
console.log(JSON.stringify({
  booted: Boolean(controller),
  sent,
  status: controller ? controller.status : "",
  keys: [...store.keys()],
}));
""".replace("__RANDOM_BYTE__", str(RANDOM_BYTE))


def _config(**overrides):
    config = {
        "contract": "page.feedback-config.v2",
        "enabled": True,
        "site_id": "docs",
        "channel": "0.5",
        "page_id": "guide/install",
        "page_revision": "",
        "endpoint": "https://feedback.example.org/v1/feedback",
        "position": "main-bottom",
        "fallback": "main-bottom",
        "page_main": False,
        "quick_enabled": True,
        "buttons_ratings": {"left_button_rating": "left", "right_button_rating": "right"},
        "detailed_enabled": False,
        "comment_enabled": False,
        "contributor_enabled": False,
        "sidebar_selectors": [],
        "main_selectors": [],
        "counter": None,
    }
    config.update(overrides)
    return config


def _expected_request(config):
    return {
        "contract": "page.feedback-request.v2",
        "action": "submit",
        "site_id": config["site_id"],
        "channel": config["channel"],
        "page_id": config["page_id"],
        "feedback_id": FEEDBACK_ID,
        "rating": 1,
        "mode": "quick",
        "contributor": {"display_name": ""},
    }


def _run(config, answer_hash):
    # Inherit the environment (Windows needs SystemRoot); drop NODE_OPTIONS so
    # a developer's shell cannot inject flags into the harness.
    env = {key: value for key, value in os.environ.items() if key != "NODE_OPTIONS"}
    result = subprocess.run(  # noqa: S603 - fixed argv
        [NODE, "--input-type=module", "-e", HARNESS, str(SCRIPT), json.dumps(config),
         answer_hash],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env=env,
        check=False,
    )
    assert result.returncode == 0, (
        f"node exited {result.returncode}\n--- stderr ---\n{result.stderr}"
    )
    return json.loads(result.stdout)


pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def test_browser_request_is_the_v2_contract_with_the_channel():
    config = _config()
    expected = _expected_request(config)
    out = _run(config, feedback_request_hash(expected))
    assert out["booted"] is True
    sent = json.loads(out["sent"])
    assert parse_feedback_request(sent) == parse_feedback_request(expected)
    assert sent["channel"] == "0.5"


def test_browser_and_service_commit_to_the_same_request():
    config = _config()
    out = _run(config, feedback_request_hash(_expected_request(config)))
    # The controller accepts the receipt only if its own SHA-256 commitment
    # equals the one Python computed: one canonical form in both languages.
    assert out["status"] == "Feedback accepted for review."


def test_a_commitment_for_another_channel_is_refused_by_the_browser():
    config = _config()
    other = dict(_expected_request(config), channel="dev")
    out = _run(config, feedback_request_hash(other))
    assert out["status"].startswith("Unable to confirm feedback delivery")


def test_session_state_is_keyed_by_channel():
    config = _config()
    out = _run(config, feedback_request_hash(_expected_request(config)))
    assert out["keys"] == ["sphinx-feedback:accepted:v2:docs:0.5:guide%2Finstall"]


@pytest.mark.parametrize(
    "overrides",
    [{"channel": ""}, {"contract": "page.feedback-config.v1"}],
)
def test_controller_does_not_start_without_a_channel_or_on_a_v1_config(overrides):
    out = _run(_config(**overrides), "0" * 64)
    assert out["booted"] is False
    assert out["sent"] is None
