"""The live studio status (``studio-status.js``), run in Node.

The real ``generation-ui.js`` and, for the publish button, the real
``record-generation.js`` run beside it on a small stand-in page, so these tests
cover the shared request, the texts a reader sees and the button's state.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
PACKAGE = Path(__file__).resolve().parents[1]
STATIC, TEMPLATES = PACKAGE / "_static", PACKAGE / "_templates" / "learn"
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node.js")

HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const dir = process.argv[1], scenario = JSON.parse(process.argv[2]);
const requests = [], timers = [], confirms = [], windowListeners = {};
function node(extra) {
  const listeners = {};
  return Object.assign({dataset: {}, textContent: '', title: '', hidden: false, disabled: false,
    style: {}, value: '', querySelector: () => null, querySelectorAll: () => [],
    getAttribute: () => null, setAttribute() {}, removeAttribute() {}, replaceChildren() {},
    addEventListener(name, f) { (listeners[name] = listeners[name] || []).push(f); },
    fire: async (name, event) => { for (const f of listeners[name] || []) await f(event || {}); },
    dispatchEvent(event) { (listeners[event.type] || []).forEach(f => f(event));
      if (event.bubbles && this.bubblesTo) this.bubblesTo.dispatchEvent(event); return true; }}, extra);
}
const chip = () => { const strong = node(); return node({strong, querySelector: s => s === 'strong' ? strong : null}); };
const chips = {mode: chip(), generation: chip(), publication: chip()};
const line = node(), button = node(), target = node(), pubStatus = node();
const root = node({dataset: {recordKind: 'topic'}});
const list = node({bubblesTo: root,
  dataset: {studioPublishes: String(scenario.publishes !== false), studioFeature: scenario.feature || 'chat',
            studioRuntime: scenario.runtime || 'endpoint'},
  parentElement: {querySelector: s => s === '[data-studio-status-line]' && scenario.publishes !== false ? line : null},
  querySelector: s => { const m = /data-studio-(\w+)\]/.exec(s); return (m && chips[m[1]]) || null; }});
const data = node({textContent: JSON.stringify({site_id: 's', revision: 'tree-0123456789abcdef', topics: [], sources: []})});
root.querySelector = s => ({'[data-studio-status]': list, '[data-record-publish]': button,
  '[data-record-publication-target]': target, '[data-record-publication-status]': pubStatus,
  '.learn-record-generation-data': data})[s] || null;
const models = []; let model = scenario.model === undefined ? 'openai/gpt-x' : scenario.model;
const endpointApi = {resolveEndpoint: f => scenario.base ? scenario.base + ({publication: '/v1/learn', chat: '/v1/chat/completions'}[f] || '/v1/' + f) : '',
  onProfileChange: f => { endpointApi.changed = f; return () => {}; }};
const modelApi = {getState: () => ({active: model ? {id: model, model} : null}), onChange: f => { models.push(f); return () => {}; }};
const window = {setTimeout: (f, ms) => { timers.push({f, ms}); return timers.length; }, clearTimeout() {},
  addEventListener(n, f) { (windowListeners[n] = windowListeners[n] || []).push(f); }, removeEventListener() {},
  location: {href: 'https://site.example/', origin: 'https://site.example'},
  confirm: text => { confirms.push(text); return scenario.confirm !== false; }};
if (!scenario.late) { window.AI_ASSISTANT_ENDPOINT_API = endpointApi; window.AI_ASSISTANT_MODEL_API = modelApi; }
const draft = {contract: 'learn.record-creation-draft.v1', kind: 'topic', title: 'T', provenance: {generated_at: '2026-12-22T00:00:00.000Z'}};
// The draft was kept by an earlier version of the studio; there is no database here.
const store = {'learn-record-result:v1:s:topic:old': JSON.stringify(draft)};
for (const [name, value] of Object.entries({getItem: key => store[key] ?? null, setItem(key, value) { store[key] = value; }, removeItem(key) { delete store[key]; }}))
  Object.defineProperty(store, name, {value});
const fetchFake = (url, init) => {
  const method = (init && init.method) || 'GET';
  requests.push(method + ' ' + url);
  const key = url.endsWith('/v1/learn') ? (method === 'POST' ? 'post' : 'learn') : 'caps';
  const answer = scenario[key];
  if (answer === undefined || answer === 'offline') return Promise.reject(new TypeError('Failed to fetch'));
  return Promise.resolve(new Response(JSON.stringify(answer.body), {status: answer.status || 200, headers: {'Content-Type': 'application/json'}}));
};
class Event_ { constructor(type, init) { this.type = type; this.bubbles = !!(init && init.bubbles); } }
let drafts = null;
const doc = {querySelectorAll: s => s === '[data-studio-status]' ? [list] : (s === '[data-record-generation]' && scenario.record ? [root] : []),
  querySelector: () => null, addEventListener() {}, removeEventListener() {}, createElement: () => node({append() {}, focus() {}})};
const ctx = {window, document: doc, console, URL, URLSearchParams, Map, Set, Promise, Date, JSON, Object, Array, String, Number, Boolean,
  RegExp, Error, AbortController, TextDecoder, Response, Headers, Blob, setTimeout, clearTimeout, fetch: fetchFake,
  CustomEvent: Event_, localStorage: store, location: {search: ''}, navigator: {}};
ctx.globalThis = ctx; window.localStorage = store;
vm.createContext(ctx);
const load = name => vm.runInContext(fs.readFileSync(dir + '/' + name, 'utf8'), ctx);
const settle = () => new Promise(r => setTimeout(r, 15));
const snap = () => Object.assign({line: line.textContent, button: button.disabled, target: target.textContent},
  ...Object.entries(chips).map(([k, c]) => ({[k]: [c.strong.textContent, c.dataset.state || '']})));
(async () => {
  load('generation-ui.js'); load('studio-status.js'); if (scenario.record) {
    load('draft-store.js'); const open = window.AI_LEARN_DRAFTS.open;
    window.AI_LEARN_DRAFTS.open = scope => (drafts = open(scope)); load('record-generation.js'); }
  const out = {first: snap()};
  await settle(); out.settled = snap();
  if (scenario.late) {
    if (scenario.late === 'arrives') { window.AI_ASSISTANT_ENDPOINT_API = endpointApi; window.AI_ASSISTANT_MODEL_API = modelApi;
      (windowListeners['ai-assistant-model-api-ready'] || []).forEach(f => f()); }
    else { ctx.Date.now = () => 1e15; timers.filter(t => t.ms === 8000).forEach(t => t.f()); }
    await settle(); out.late = snap();
  }
  if (scenario.nextModel !== undefined) { model = scenario.nextModel; const n = requests.length; models.forEach(f => f({})); out.changed = snap(); out.extra = requests.length - n; }
  if (scenario.click) { const done = button.fire('click'); if (scenario.learnAfter) scenario.learn = scenario.learnAfter; await done; await settle(); out.clicked = snap(); out.pubStatus = pubStatus.textContent; }
  if (drafts) out.drafts = drafts.rows().map(row => [row.title, row.state, row.message]);
  out.requests = requests; out.confirms = confirms;
  process.stdout.write(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
"""

BASE = "https://proxy.example"


def caps(state="live", *backends, reason=""):
    rows = backends or ({"id": "openai/gpt-x", "execution": "live"}, {"id": "stub/echo", "execution": "test"})
    return {"body": {"capabilities": {"generation_catalog": {
        "contract": "scikitplot-generation-catalog-v1",
        "modalities": [{"modality": "text", "state": state, "backends": list(rows), "reason": reason}],
    }}}}


def learn(**changes):
    return {"body": {"contract": "learn.publication-capability.v2", "site_id": "s", "enabled": True,
                     "mode": "github", "ready": True, "repository": "owner/site",
                     "draft_pull_requests": False, **changes}}


OFF = {"body": {"contract": "learn.publication-capability.v2", "site_id": "s", "enabled": False,
                "ready": False, "reason": "site-publication-off"}}


def run(**scenario):
    done = subprocess.run([NODE, "-e", HARNESS, str(STATIC), json.dumps(scenario)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@needs_node
def test_a_ready_text_studio_names_the_model_and_the_repository():
    out = run(base=BASE, caps=caps(), learn=learn())
    assert out["first"]["mode"] == ["Checking", "pending"]
    now = out["settled"]
    assert now["mode"] == ["Online", "ready"]
    assert now["generation"] == ["Ready", "ready"]
    assert now["publication"] == ["owner/site", "ready"]
    assert now["line"] == ("Drafts are written by openai/gpt-x. "
                           "A reviewed draft opens a pull request in owner/site.")
    # One capability request and one publication request, nothing else.
    assert sorted(out["requests"]) == [f"GET {BASE}/", f"GET {BASE}/v1/learn"]


@needs_node
def test_a_site_with_draft_pull_requests_says_so():
    out = run(base=BASE, caps=caps(), learn=learn(draft_pull_requests=True))
    assert "opens a draft pull request in owner/site" in out["settled"]["line"]


@needs_node
@pytest.mark.parametrize(
    ("answer", "chip", "text"),
    [
        (OFF, ["Off for this site", "off"], "turned off for this site"),
        ({"body": {**OFF["body"], "site_id": None, "reason": "site-not-configured"}},
         ["Site not registered", "off"], "does not know this site"),
        (learn(ready=False), ["Not ready", "off"], "not set up"),
        (learn(ready=False, reason="destination-refused"), ["Refused", "off"], "Only the site's owner can fix this"),
        (learn(mode="stub"), ["Test only", "test"], "nothing is sent to owner/site"),
        (learn(repository="https://evil.example/x"), ["Unknown", "pending"], "valid repository"),
        (learn(contract="learn.publication-capability.v1"), ["Unknown", "pending"], "did not say"),
        ({"status": 500, "body": {}}, ["Unknown", "pending"], "did not say"),
        ("offline", ["Unknown", "pending"], "did not say"),
    ],
)
def test_publication_is_never_shown_as_ready_without_the_proxys_word(answer, chip, text):
    now = run(base=BASE, caps=caps(), learn=answer)["settled"]
    assert now["publication"] == chip
    assert text in now["line"]


@needs_node
@pytest.mark.parametrize(
    ("catalog", "model", "chip"),
    [
        (caps(), "stub/echo", ["Test model", "test"]),
        (caps(), "other/model", ["Model not listed", "pending"]),
        (caps("live", {"id": "openai/*", "execution": "live"}), "openai/anything", ["Ready", "ready"]),
        (caps("live", {"id": "openai/*", "execution": "live"}), "openaix/anything", ["Model not listed", "pending"]),
        (caps(), "", ["Choose a model", "pending"]),
        (caps("unavailable"), "openai/gpt-x", ["Unavailable", "off"]),
        ({"body": {"capabilities": {}}}, "openai/gpt-x", ["Unknown", "pending"]),
    ],
)
def test_generation_follows_the_selected_model(catalog, model, chip):
    assert run(base=BASE, caps=catalog, model=model, learn=learn())["settled"]["generation"] == chip


@needs_node
@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ("provider-out-of-credit", "no credit left"),
        ("provider-key-rejected", "did not accept this site's key"),
        ("provider-key-missing", "not set up yet"),
        ("model-not-served", "no longer serves"),
        ("constructor", "no text model available now"),  # an unknown reason is never shown raw
    ],
)
def test_a_provider_that_cannot_answer_says_why(reason, text):
    now = run(base=BASE, caps=caps("unavailable", reason=reason), learn=learn())["settled"]
    assert now["generation"] == ["Unavailable", "off"]
    assert text in now["line"]
    # The test models still answer: the reader learns why nothing real does.
    test_only = caps("test", {"id": "stub/echo", "execution": "test"}, reason=reason)
    now = run(base=BASE, caps=test_only, learn=learn(), model="stub/echo")["settled"]
    assert now["generation"] == ["Test model", "test"]
    assert (text in now["line"]) == (reason != "constructor")


def several(**second):
    """Two providers: the page then names a model together with its provider."""
    out = caps()
    out["body"]["capabilities"]["generation_catalog"]["text_choice"] = {"providers": [
        {"id": "first", "name": "First AI", "state": "ready", "models": [{"id": "openai/gpt-x"}, None]},
        {"id": "second", "name": "Second AI", "state": "ready",
         "models": [{"id": "lab/small"}, {"id": "lab/ended", "reason": "model-not-served"}, {"id": "own/*"}], **second},
        None,
    ]}
    return out


@needs_node
@pytest.mark.parametrize(
    ("catalog", "model", "chip", "text"),
    [
        (several(), "lab/small@second", ["Ready", "ready"], "written by lab/small from Second AI."),
        (several(), "own/any@second", ["Ready", "ready"], "written by own/any from Second AI."),
        (several(), "openai/gpt-x", ["Ready", "ready"], "written by openai/gpt-x."),
        (several(), "lab/ended@second", ["Unavailable", "off"], "Second AI does not answer now for lab/ended. The AI provider no longer serves"),
        (several(state="refused", reason="provider-out-of-credit"), "lab/small@second", ["Unavailable", "off"], "no credit left"),
        (several(), "lab/small@first", ["Model not listed", "pending"], "does not list lab/small@first"),
        (several(), "lab/small@third", ["Model not listed", "pending"], "does not list"),
        (several(models="broken"), "lab/small@second", ["Model not listed", "pending"], "does not list"),
        (several(state="refused", reason="constructor"), "lab/small@second", ["Unavailable", "off"], "for lab/small. Choose another model."),
    ],
)
def test_a_model_of_one_provider_is_known_with_its_provider(catalog, model, chip, text):
    now = run(base=BASE, caps=catalog, model=model, learn=learn())["settled"]
    assert now["generation"] == chip
    assert text in now["line"]


@needs_node
def test_choosing_another_model_updates_the_status_without_a_request():
    out = run(base=BASE, caps=caps(), learn=learn(), nextModel="stub/echo")
    assert out["changed"]["generation"] == ["Test model", "test"]
    assert out["extra"] == 0


@needs_node
def test_a_local_proxy_is_named_local():
    now = run(base="http://127.0.0.1:8000", caps=caps(), learn=learn())["settled"]
    assert now["mode"] == ["Local", "ready"]


@needs_node
def test_a_page_without_an_endpoint_is_offline_and_sends_nothing():
    out = run(base="", runtime="none", late="never")
    for state in ("first", "settled", "late"):  # at once: there is nothing to wait for
        assert out[state]["mode"] == ["Offline", "off"]
        assert out[state]["publication"] == ["Offline", "off"]
    assert out["requests"] == []


@needs_node
def test_an_unreachable_proxy_is_not_offline_and_not_ready():
    now = run(base=BASE, caps="offline", learn="offline")["settled"]
    assert now["mode"] == ["Unreachable", "off"]
    assert now["generation"] == ["Unavailable", "off"]
    assert "No answer from proxy.example" in now["line"]


@needs_node
def test_a_service_that_answers_with_an_http_error_is_reachable():
    now = run(base=BASE, caps={"status": 404, "body": {}}, learn="offline")["settled"]
    assert now["mode"] == ["Online", "ready"]
    assert now["generation"] == ["Unknown", "pending"]


@needs_node
@pytest.mark.parametrize(("late", "mode"), [("arrives", ["Online", "ready"]), ("never", ["Offline", "off"])])
def test_the_assistant_panel_may_arrive_later_or_never(late, mode):
    out = run(base=BASE, caps=caps(), learn=learn(), runtime="assistant", late=late)
    assert out["settled"]["mode"] == ["Checking", "pending"]
    assert out["late"]["mode"] == mode


@needs_node
def test_a_media_studio_gets_the_mode_only():
    out = run(base=BASE, caps=caps(), learn=learn(), publishes=False, feature="image")
    assert out["settled"]["mode"] == ["Online", "ready"]
    assert out["settled"]["publication"] == ["", ""]
    assert out["requests"] == [f"GET {BASE}/"]  # never asks where to publish


# --- the publish button ---------------------------------------------------------

RECEIPT = {"body": {"contract": "learn.publication-receipt.v1", "mode": "github", "state": "queued", "message": "Queued."}}


@needs_node
def test_publishing_names_the_target_before_it_sends():
    out = run(base=BASE, caps=caps(), learn=learn(), post=RECEIPT, record=True, click=True)
    assert out["settled"]["button"] is False
    assert "pull request in owner/site" in out["settled"]["target"]
    (question,) = out["confirms"]
    assert "pull request in owner/site" in question
    assert out["requests"].count(f"POST {BASE}/v1/learn") == 1
    assert out["clicked"]["button"] is False  # usable again afterwards
    # The draft stays, and the list of drafts knows that it was sent.
    assert out["drafts"] == [["T", "sent", "Queued."]]


@needs_node
def test_a_test_receipt_does_not_mark_the_draft_as_sent():
    stub = {"body": {**RECEIPT["body"], "mode": "stub", "state": "simulated"}}
    out = run(base=BASE, caps=caps(), learn=learn(), post=stub, record=True, click=True)
    assert out["drafts"] == [["T", "draft", ""]]


@needs_node
def test_a_site_that_cannot_publish_disables_the_button_and_sends_nothing():
    out = run(base=BASE, caps=caps(), learn=OFF, record=True, click=True)
    assert out["settled"]["button"] is True
    assert "turned off for this site" in out["settled"]["target"]
    assert "copy or download" in out["settled"]["target"]
    assert out["confirms"] == []
    assert not [r for r in out["requests"] if r.startswith("POST")]


@needs_node
def test_an_unknown_answer_leaves_the_decision_to_the_server():
    out = run(base=BASE, caps=caps(), learn="offline", post=RECEIPT, record=True, click=True)
    assert out["settled"]["button"] is False
    assert "decides where it is published" in out["confirms"][0]
    assert out["requests"].count(f"POST {BASE}/v1/learn") == 1


@needs_node
def test_a_refused_publication_is_not_offered_again():
    refused = {"status": 502, "body": {"detail": "GitHub answered 403"}}
    out = run(base=BASE, caps=caps(), learn=learn(), post=refused, record=True, click=True,
              learnAfter=learn(ready=False, reason="destination-refused"))
    assert out["settled"]["button"] is False
    assert "403" in out["pubStatus"]
    assert out["drafts"] == [["T", "draft", ""]]
    assert out["clicked"]["button"] is True
    assert "refused this site's publishing key for owner/site" in out["clicked"]["target"]
    assert "copy or download" in out["clicked"]["target"]


@needs_node
def test_declining_the_question_sends_nothing():
    out = run(base=BASE, caps=caps(), learn=learn(), record=True, click=True, confirm=False)
    assert len(out["confirms"]) == 1
    assert not [r for r in out["requests"] if r.startswith("POST")]


# --- the media studios' own scripts ----------------------------------------------

MEDIA = r"""
const fs = require('node:fs'), vm = require('node:vm');
const [dir, kind, raw] = process.argv.slice(1), scenario = JSON.parse(raw), requests = [];
// Any element a studio asks for exists and is always the same one.
function node(sel) {
  const kids = new Map();
  const n = {sel, dataset: {}, textContent: '', value: '', style: {}, hidden: false, disabled: false, options: [], files: [],
    classList: {add() {}, remove() {}, toggle() {}, contains: () => false},
    querySelector(s) { if (!kids.has(s)) kids.set(s, node(s)); return kids.get(s); }, querySelectorAll: () => [],
    addEventListener() {}, removeEventListener() {}, setAttribute() {}, removeAttribute() {}, getAttribute: () => null,
    append() {}, appendChild() {}, prepend() {}, replaceChildren() {}, remove() {}, matches: () => false, closest: () => null, focus() {}};
  return n;
}
const root = node('root');
root.dataset = {siteId: 's', revision: 'tree-0123456789abcdef', runtime: scenario.runtime};
const page = JSON.stringify({contract: 'learn.' + kind + '-generation-page.v1', site_id: 's', runtime: scenario.runtime, revision: 'tree-0123456789abcdef', topics: [], sources: [], videos: []});
const make = root.querySelector.bind(root);
root.querySelector = s => { const n = make(s); if (/-(?:data|payload)\b/.test(s) && !n.textContent) n.textContent = page; return n; };
const base = 'https://proxy.example', R = {image: '/v1/image', audio: '/v1/audio', video: '/v1/video', document: '/v1/document', chat: '/v1/chat/completions'};
const profile = {label: 'Site', base}; Object.keys(R).forEach(k => { profile[k] = (scenario.routes || base) + R[k]; });
const api = scenario.runtime === 'none' ? undefined : {resolveEndpoint: f => base + R[f], getActiveProfile: () => 'site', getProfile: () => profile, onProfileChange: () => () => {}};
const window = {addEventListener() {}, removeEventListener() {}, setTimeout, clearTimeout, AI_ASSISTANT_ENDPOINT_API: api,
  location: {href: 'https://site.example/', origin: 'https://site.example', search: ''}};
const document = {visibilityState: 'visible', querySelectorAll: s => new RegExp('data-' + kind + '-gener').test(s) ? [root] : [], querySelector: () => null,
  addEventListener() {}, removeEventListener() {}, createElement: s => node(s), createTextNode: () => node('t'), getElementById: () => null};
const fetch = async url => { requests.push(url); if (scenario.body === 'offline') throw new TypeError('Failed to fetch'); return new Response(JSON.stringify(scenario.body), {headers: {'Content-Type': 'application/json'}}); };
const store = {getItem: () => null, setItem() {}, removeItem() {}};
const ctx = {window, document, console, URL, URLSearchParams, Response, Blob, AbortController, TextDecoder, setTimeout, clearTimeout,
  setInterval: () => 0, clearInterval() {}, fetch, localStorage: store, sessionStorage: store, location: window.location, navigator: {}, CustomEvent: class {}, crypto};
ctx.globalThis = ctx; window.localStorage = store; window.crypto = crypto;
const errors = []; process.on('unhandledRejection', e => errors.push(String(e.message || e)));
vm.createContext(ctx);
for (const f of ['generation-ui.js', kind + '-generation.js']) vm.runInContext(fs.readFileSync(dir + '/' + f, 'utf8'), ctx);
setTimeout(() => { const c = make('[data-' + kind + '-ready-generation]');
  process.stdout.write(JSON.stringify({errors, requests, label: c.querySelector('strong').textContent, state: c.dataset.state})); process.exit(0); }, 60);
"""


def media(kind, runtime, body, routes=None):
    scenario = {"runtime": runtime, "body": body, "routes": routes}
    done = subprocess.run([NODE, "-e", MEDIA, str(STATIC), kind, json.dumps(scenario)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def media_capabilities(*, video_enabled=True):
    return {"capabilities": {
        "provider_artifact_output": {"contract": "scikitplot-provider-artifact-output-v1", "generators": [
            {"id": "img", "kind": "image", "label": "Img"}]},
        "video_generation": {"enabled": video_enabled, "contract": "learn.video-generation-request.v1",
                             "job_contract": "learn.video-generation-job.v1", "mode": "upstream"},
    }}


@needs_node
@pytest.mark.parametrize("runtime", ["endpoint", "assistant"])
def test_the_whiteboard_studio_reads_the_proxys_answer(runtime):
    # A second `var ui` inside the discovery hid the outer one and threw here.
    out = media("whiteboard", runtime, media_capabilities())
    assert out["errors"] == []
    assert (out["label"], out["state"]) == ("Ready", "ready")


@needs_node
@pytest.mark.parametrize("runtime", ["endpoint", "assistant"])
@pytest.mark.parametrize(("enabled", "chip"), [(True, ("Ready", "ready")), (False, ("Disabled", "off"))])
def test_the_video_studio_asks_the_proxy_on_every_runtime(runtime, enabled, chip):
    out = media("video", runtime, media_capabilities(video_enabled=enabled))
    assert out["errors"] == []
    assert out["requests"] == [f"{BASE}/"]
    assert (out["label"], out["state"]) == chip


@needs_node
@pytest.mark.parametrize("kind", ["audio", "document", "whiteboard", "video"])
def test_no_media_studio_is_ready_when_the_service_does_not_answer(kind):
    out = media(kind, "endpoint", "offline")
    assert (out["label"], out["state"]) == ("Unverified", "pending")


@needs_node
@pytest.mark.parametrize("kind", ["audio", "document", "video"])
def test_a_route_the_operator_set_apart_still_works_without_discovery(kind):
    out = media(kind, "endpoint", "offline", routes="https://other.example")
    assert (out["label"], out["state"]) == ("Explicit route", "ready")


@needs_node
def test_the_video_studio_sends_nothing_without_a_runtime():
    out = media("video", "none", {})
    assert (out["label"], out["state"], out["requests"]) == ("Disabled", "off", [])


# --- the pages ------------------------------------------------------------------


def test_all_nine_studios_share_the_status_header():
    header = (TEMPLATES / "generation-studio-header.html").read_text(encoding="utf-8")
    assert header.count("data-studio-status ") == 2  # text and media variants
    assert header.count("data-studio-mode ") == 2
    assert header.count('data-studio-publishes="true"') == 1
    assert header.count("data-studio-publication ") == 1
    studios = ("record", "audio", "video", "document", "whiteboard")  # record serves five kinds
    for name in studios:
        text = (TEMPLATES / f"{name}-generation.html").read_text(encoding="utf-8")
        assert '{% include "learn/generation-studio-header.html" %}' in text, name


def test_media_pages_do_not_claim_a_publish_step_they_do_not_have():
    for name in ("audio", "document", "whiteboard"):
        text = (STATIC / f"{name}-generation.js").read_text(encoding="utf-8")
        assert not re.search(r"ready-publishing\]', '[^']*', 'ready'", text), name
        assert "submitPublication" not in text
