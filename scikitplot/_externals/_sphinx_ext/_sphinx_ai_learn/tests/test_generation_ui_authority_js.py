"""
``generation-ui.js``: the shared model picker follows its authority's models.

The Learn studios show a model picker (``data-generation-authority-picker``)
synchronized with ``window.AI_ASSISTANT_MODEL_API``. With the endpoint
runtime that API lists its models only after its discovery request answers,
so the picker's buttons must enable when the models arrive, not stay as they
were when the picker first connected.

Notes
-----
**Developer.** Node runs both shipped scripts in one ``vm`` context with a
small fake DOM that holds the picker only; nothing leaves Node (``fetch``
answers from the scenario).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
STATIC = Path(__file__).resolve().parents[1] / "_static"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

CATALOG = {
    "capabilities": {
        "generation_catalog": {
            "contract": "scikitplot-generation-catalog-v1",
            "modalities": [
                {
                    "modality": "text",
                    "backends": [
                        {"id": "org/cheap-a", "provider": "custom", "execution": "live"},
                        {"id": "org/cheap-b", "provider": "custom", "execution": "live"},
                    ],
                }
            ],
        }
    }
}

HARNESS = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const [uiPath, runtimePath, raw] = process.argv.slice(1);
const scenario = JSON.parse(raw);

class Classes { constructor() { this.s = new Set(); } add(c) { this.s.add(c); } remove(c) { this.s.delete(c); } contains(c) { return this.s.has(c); } }
class El {
  constructor(tag, attrs) {
    this.tagName = tag.toUpperCase(); this.attrs = Object.assign({}, attrs || {});
    this.children = []; this.parent = null; this.dataset = {}; this.classList = new Classes();
    this.listeners = {}; this.textContent = ''; this.disabled = false; this.hidden = false; this.title = '';
    this.id = this.attrs.id || '';
  }
  getAttribute(n) { return Object.prototype.hasOwnProperty.call(this.attrs, n) ? this.attrs[n] : null; }
  setAttribute(n, v) { this.attrs[n] = String(v); }
  hasAttribute(n) { return Object.prototype.hasOwnProperty.call(this.attrs, n); }
  append(...kids) { kids.forEach(k => { k.parent = this; this.children.push(k); }); }
  replaceChildren() { this.children = []; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  dispatch(type) { const ev = {type, target: this, stopPropagation() {}, preventDefault() {}}; (this.listeners[type] || []).forEach(fn => fn(ev)); }
  click() { if (!this.disabled) this.dispatch('click'); }
  focus() {}
  all() { return this.children.flatMap(k => [k, ...k.all()]); }
  matches(sel) {
    if (sel === 'button') return this.tagName === 'BUTTON';
    if (sel === 'button:not([disabled])') return this.tagName === 'BUTTON' && !this.disabled;
    const m = sel.match(/^\[([a-z-]+)\]$/); if (m) return this.hasAttribute(m[1]);
    return false;
  }
  querySelector(sel) { return this.all().find(e => e.matches(sel)) || null; }
  querySelectorAll(sel) { return this.all().filter(e => e.matches(sel)); }
  closest(sel) { let e = this; while (e) { if (sel === '.learn-generation-authority' && e.attrs.class === 'learn-generation-authority') return e; e = e.parent; } return null; }
  contains(o) { let e = o; while (e) { if (e === this) return true; e = e.parent; } return false; }
}

const scope = new El('fieldset', {class: 'learn-generation-authority'});
const picker = new El('div', {'data-generation-authority-picker': '', 'data-generation-authority-kind': 'assistant', 'data-generation-authority-managed': 'shared'});
const open = new El('button', {'data-generation-authority-open': '', 'aria-haspopup': 'dialog'});
const label = new El('span', {'data-generation-authority-label': ''});
const badge = new El('span', {'data-generation-authority-badge': ''});
open.append(label, badge);
const more = new El('button', {'data-generation-authority-more': ''});
const menu = new El('div', {'data-generation-authority-menu': '', id: 'learn-assistant-authority-menu'});
menu.hidden = true;
picker.append(open, more, menu);
const status = new El('p', {'data-generation-authority-status': ''});
scope.append(picker, status);

const winListeners = {};
const store = new Map();
const window = {
  AI_LEARN_ENDPOINT_CONFIG: scenario.config || undefined,
  AI_ASSISTANT_CONFIG: scenario.assistantConfig || undefined,
  localStorage: {getItem: k => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v))},
  setTimeout: () => 1, clearTimeout: () => {},
  addEventListener: (t, fn) => { (winListeners[t] = winListeners[t] || []).push(fn); },
  removeEventListener: () => {},
  dispatchEvent: e => { (winListeners[e.type] || []).forEach(fn => fn(e)); return true; },
  fetch: () => scenario.fail ? Promise.reject(new Error('offline'))
    : Promise.resolve({ok: true, json: () => Promise.resolve(scenario.packet)}),
};
if (scenario.dialogApi) {
  window.AI_ASSISTANT_MODEL_API = {
    listModels: () => [], getState: () => null,
    selectModel: () => false, openPicker: () => true, onChange: () => () => {},
  };
}
const document = {
  querySelectorAll: sel => sel.indexOf('data-generation-authority-picker') !== -1 ? [picker] : [],
  createElement: tag => new El(tag),
  addEventListener: () => {},
};
const context = {window, document, CustomEvent: class { constructor(type) { this.type = type; } },
                 AbortController, Promise, Object, Array, String, JSON, Map, Set, Number, URL, Event: class {}};
vm.createContext(context);
const run = p => vm.runInContext(fs.readFileSync(p, 'utf8'), context, {filename: p});
const snap = () => ({open: !open.disabled, more: !more.disabled, haspopup: open.getAttribute('aria-haspopup'),
                     label: label.textContent, status: status.textContent,
                     items: menu.querySelectorAll('button').map(b => b.dataset.modelId)});
(async () => {
  if (scenario.order === 'runtime-first') { run(runtimePath); run(uiPath); }
  else { run(uiPath); if (scenario.config) run(runtimePath); }
  const before = snap();
  for (let i = 0; i < 4; i += 1) await new Promise(r => setImmediate(r));
  const after = snap();
  let chosen = null;
  if (after.more) {
    more.click();
    const item = menu.querySelectorAll('button')[1];
    if (item) { item.click(); chosen = snap(); }
  }
  process.stdout.write(JSON.stringify({before, after, chosen, menuHidden: menu.hidden}));
})().catch(e => { process.stderr.write(String(e && e.stack || e)); process.exit(1); });
"""


def run(**scenario):
    result = subprocess.run(
        [NODE, "-e", HARNESS, str(STATIC / "generation-ui.js"),
         str(STATIC / "endpoint-runtime.js"), json.dumps(scenario)],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def config(**overrides):
    value = {"contract": "ai-learn-endpoint-v1", "base": "https://p.example.org",
             "models": [], "stub_models": False}  # fmt: skip
    value.update(overrides)
    return value


@pytest.mark.parametrize("order", ["ui-first", "runtime-first"])
def test_discovered_models_enable_the_picker_and_can_be_chosen(order):
    out = run(config=config(), packet=CATALOG, order=order)
    # Before discovery answers there is nothing to choose.
    assert out["before"]["more"] is False and out["before"]["open"] is False
    assert out["before"]["status"] == "No model is listed yet. They come when the AI service answers."
    assert out["before"]["label"] == "No model yet"
    # When it answers, both buttons work: no dialog, so the main button opens the menu.
    after = out["after"]
    assert after["open"] is True and after["more"] is True
    assert after["haspopup"] == "menu"
    assert after["items"] == ["org/cheap-a", "org/cheap-b"]
    assert after["label"] == "org/cheap-a"
    assert after["status"] == "Every form of this site uses the same model."
    assert out["chosen"]["label"] == "org/cheap-b"
    assert out["chosen"]["status"] == "org/cheap-b answers from now on, on every page of this site."
    assert out["menuHidden"] is True


def test_site_models_are_choosable_at_once():
    out = run(config=config(models=["org/site-a", "org/site-b"]), fail=True)
    assert out["before"]["more"] is True and out["before"]["open"] is True
    assert out["after"]["items"] == ["org/site-a", "org/site-b"]
    assert out["chosen"]["label"] == "org/site-b"


def test_an_unreachable_proxy_without_site_models_says_why():
    out = run(config=config(), fail=True)
    for snap in (out["before"], out["after"]):
        assert snap["open"] is False and snap["more"] is False
        assert snap["status"] == "No model is listed yet. They come when the AI service answers."
    assert out["chosen"] is None


def test_no_authority_on_the_page_stays_disabled():
    out = run()
    assert out["after"]["open"] is False and out["after"]["more"] is False
    assert out["after"]["status"] == "This page cannot list the models of this site."


def test_an_authority_with_its_own_dialog_keeps_it():
    out = run(dialogApi=True)
    assert out["after"]["open"] is True and out["after"]["more"] is False
    assert out["after"]["haspopup"] == "dialog"
    assert out["after"]["status"] == "The chat of this site uses the same model."
