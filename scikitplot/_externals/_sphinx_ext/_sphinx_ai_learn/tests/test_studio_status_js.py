"""What the AI service can do now (``studio-status.js``), run in Node on the real forms.

The real ``generation-ui.js`` and, for the publish button, the real ``record-generation.js``
run beside it, so these tests cover the shared request, the texts a reader sees and the
button's state.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from .._form import KINDS, form_kind

jinja2 = pytest.importorskip("jinja2")
NODE = shutil.which("node")
HERE = Path(__file__).resolve().parent
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node.js")

HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm');
const dir = process.argv[2], page = new Page(html), {document} = page;
const requests = [], timers = [], confirms = [], heard = {}, one = selector => document.querySelector(selector);
const root = one('.learn-generation-shell'), line = one('[data-studio-status-line]'), button = one('[data-record-publish]');
one('[data-studio-status]').dataset.studioRuntime = scenario.runtime || 'endpoint';
const models = []; let model = scenario.model === undefined ? 'openai/gpt-x' : scenario.model, calls = 0;
const endpointApi = {resolveEndpoint: f => scenario.base ? scenario.base + ({publication: '/v1/learn', chat: '/v1/chat/completions'}[f] || '/v1/' + f) : '',
  getActiveProfile: () => 'site', getProfile: () => scenario.profile || {base: scenario.base},
  onProfileChange: f => { endpointApi.changed = f; return () => {}; }};
const modelApi = {getState: () => ({active: model ? {id: model, model} : null}), onChange: f => { models.push(f); return () => {}; }};
const window = {setTimeout: (f, ms) => { timers.push({f, ms}); return timers.length; }, clearTimeout() {}, MutationObserver: page.MutationObserver,
  addEventListener(n, f) { (heard[n] ||= []).push(f); }, removeEventListener() {}, dispatchEvent() {},
  tell: name => (heard[name] || []).forEach(f => f({type: name})),
  location: {href: 'https://site.example/', origin: 'https://site.example'},
  confirm: text => { confirms.push(text); return scenario.confirm !== false; }};
if (!scenario.late) { window.AI_ASSISTANT_ENDPOINT_API = endpointApi; window.AI_ASSISTANT_MODEL_API = modelApi; }
const draft = {contract: 'learn.record-creation-draft.v1', kind: 'topic', title: 'T', summary: 'S.', provenance: {generated_at: '2026-12-22T00:00:00.000Z'}};
// The draft was kept by an earlier version of the studio; there is no database here.
const store = {'learn-record-result:v1:s:topic:old': JSON.stringify(draft)};
for (const [name, value] of Object.entries({getItem: key => store[key] ?? null, setItem(key, value) { store[key] = value; }, removeItem(key) { delete store[key]; }}))
  Object.defineProperty(store, name, {value});
const answerTo = (url, init) => {
  const method = init?.method || 'GET';
  requests.push(method + ' ' + url);
  if (method === 'POST') document.activeElement = document.body;  // The button is off by now, and a browser takes the keyboard from it.
  const key = url.endsWith('/v1/learn') ? (method === 'POST' ? 'post' : 'learn') : 'caps';
  const answer = scenario[key];
  if (answer === undefined || answer === 'offline') return Promise.reject(new TypeError('Failed to fetch'));
  return Promise.resolve(new Response(JSON.stringify(answer.body), {status: answer.status || 200, headers: {'Content-Type': 'application/json'}}));
};
const fetch = (url, init) => { calls += 1; return answerTo(String(url), init).finally(() => { calls -= 1; }); };
const ctx = {window, document, console, URL, URLSearchParams, Date, AbortController, TextDecoder, TextEncoder, Response, Headers, Blob, setTimeout, clearTimeout, fetch, crypto: globalThis.crypto,
  Event: page.Event, CustomEvent: page.CustomEvent, MutationObserver: page.MutationObserver, localStorage: store, location: {search: ''}, navigator: {onLine: true}};
ctx.globalThis = ctx; window.localStorage = store;
vm.createContext(ctx);
const load = name => vm.runInContext(fs.readFileSync(`${dir}/${name}.js`, 'utf8'), ctx), wait = ms => new Promise(done => setTimeout(done, ms));
const settle = async () => { for (let quiet = 0, i = 0; quiet < 5 && i < 60; i += 1) { await wait(4); quiet = calls ? 0 : quiet + 1; } };
const now = () => window.AI_LEARN_STUDIO_STATUS.generation(root) || {};
const chip = name => { const node = one(`[data-studio-${name}]`); return [node?.querySelector('strong').textContent, node?.dataset.state]; };
const snap = () => ({line: line.textContent, button: button?.disabled, target: one('[data-publication-target]')?.textContent, can: now().can, renderer: now().renderer?.id || '',
  mode: chip('mode'), generation: chip('generation'), publication: chip('publication')});
const saying = () => one('[data-generation-status-message]').textContent;
(async () => {
  ['readable', 'generation-ui', 'generation-context', 'create-form', 'text-generation-ui', 'publication-box', 'studio-status'].forEach(load); let drafts = null;
  if (scenario.record) {
    load('draft-store'); const open = window.AI_LEARN_DRAFTS.open;
    window.AI_LEARN_DRAFTS.open = scope => (drafts = open(scope)); for (const name of ['text', 'section-request', 'entry-draft', 'draft-parts', 'record-generation']) load(name); }
  const out = {first: snap()};
  await settle(); out.settled = snap(); out.says = saying();
  if (scenario.late) {
    if (scenario.late === 'arrives') { window.AI_ASSISTANT_ENDPOINT_API = endpointApi; window.AI_ASSISTANT_MODEL_API = modelApi;
      (heard['ai-assistant-model-api-ready'] || []).forEach(f => f()); }
    else { ctx.Date.now = () => 1e15; timers.filter(t => t.ms === 8000).forEach(t => t.f()); }
    await settle(); out.late = snap();
  }
  if (scenario.nextModel !== undefined) { model = scenario.nextModel; const n = requests.length; models.forEach(f => f({})); out.changed = snap(); out.extra = requests.length - n; }
  if (scenario.click) { document.activeElement = button; if (scenario.click === 'gray') button.dispatchEvent(new page.Event('click', {bubbles: true})); else button.click(); if (scenario.learnAfter) scenario.learn = scenario.learnAfter; await settle(); out.clicked = snap(); out.pubStatus = one('[data-record-publication-status]').textContent; }
  for (const [name, change] of scenario.then || []) { Object.assign(scenario, change); ctx.navigator.onLine = name !== 'offline';
    const n = requests.length; window.tell(name); if (!scenario.quick) await settle(); out[name] = {...snap(), asked: requests.slice(n)}; }
  if (scenario.quick) { await settle(); out.last = snap(); }
  if (drafts) out.drafts = drafts.rows().map(row => [row.title, row.state, row.message]);
  const at = document.activeElement;
  out.keyboard = at === button ? 'publish' : at === one('[data-publication-save]') ? 'save' : 'elsewhere';
  out.requests = requests; out.confirms = confirms;
  process.stdout.write(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1); });
"""


def page(kind):
    """The form of one kind, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    form = form_kind(kind)
    payload = json.dumps({"site_id": "s", "revision": "tree-0123456789abcdef", "topics": [], "sources": [], "made": []})
    return env.get_template(f"learn/{'record' if form['group'] == 'entry' else 'media'}-generation.html").render(
        form=form, payload=payload, site_id="s", revision="r", runtime="", topics=[], sources=[], learn_explore={"records": "", "new": {}})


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


def run(feature="chat", **scenario):
    """A page whose form needs `feature`, and what happens on it."""
    kind = next(kind for kind in ("topic", *KINDS) if form_kind(kind)["feature"] == feature)
    code = (HERE / "_page.js").read_text(encoding="utf-8") + f"const html = {json.dumps(page(kind))}, scenario = {json.dumps(scenario)};" + HARNESS
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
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
    assert out["settled"]["line"] == "This site has no AI service."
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


def media(state="live", modality="audio", backend="maker"):
    """What the proxy says about one kind of media."""
    return {"body": {"capabilities": {"generation_catalog": {
        "contract": "scikitplot-generation-catalog-v1",
        "modalities": [{"modality": modality, "state": state, "preferred": backend,
                        "backends": [{"id": "other", "execution": "live"}, {"id": backend, "model": "voice-x", "execution": "live"}]}],
    }}}}


@needs_node
@pytest.mark.parametrize(
    ("feature", "answer", "chip", "can", "text"),
    [
        ("audio", media(), ["Ready", "ready"], True, "Audio is spoken by voice-x."),
        ("image", media(modality="image"), ["Ready", "ready"], True, "Whiteboards are drawn by voice-x."),
        ("video", media(modality="video"), ["Ready", "ready"], True, "Videos are made by voice-x."),
        ("audio", media("test"), ["Test only", "test"], True, "a short test tone, not speech"),
        ("image", media("test", "image"), ["Test only", "test"], True, "a sample picture, not a whiteboard"),
        ("video", media("test", "video"), ["Test only", "test"], True, "no video is made"),
        ("audio", media("unavailable"), ["Not available", "off"], False, "no voice service yet"),
        ("image", media(modality="audio"), ["Not available", "off"], False, "no picture service yet"),
        ("video", {"body": {}}, ["Not available", "off"], False, "does not make videos yet"),
        ("video", "offline", ["Unavailable", "off"], False, "No answer from proxy.example"),
        # A document is written by the text model; when that one refuses, another one is asked.
        ("document", caps(), ["Ready", "ready"], True, "written by openai/gpt-x"),
        ("document", caps("unavailable"), ["Unavailable", "off"], True, "no text model"),
        ("document", "offline", ["Unavailable", "off"], False, "No answer from proxy.example"),
    ],
)
def test_a_media_studio_says_what_it_can_make(feature, answer, chip, can, text):
    out = run(base=BASE, caps=answer, learn=learn(), feature=feature)
    assert out["settled"]["generation"] == chip
    assert out["settled"]["can"] is can
    assert text in out["settled"]["line"]
    assert "publish" not in out["settled"]["line"].lower()
    assert out["requests"] == [f"GET {BASE}/"]  # never asks where to publish


@needs_node
def test_a_media_studio_can_make_nothing_before_the_service_answered():
    out = run(base=BASE, caps=media(), feature="audio")
    assert out["first"]["can"] is False
    assert out["settled"]["renderer"] == "maker"


@needs_node
@pytest.mark.parametrize("feature", ["audio", "video", "document"])
def test_an_address_that_the_owner_chose_is_used_as_it_is(feature):
    out = run(base=BASE, caps="offline", feature=feature, profile={"base": BASE, feature: "https://other.example/make"})
    assert out["settled"]["generation"] == ["Ready", "ready"]
    assert "a service that this site's owner chose" in out["settled"]["line"]
    assert out["requests"] == []
    # The address that belongs to the service anyway is no choice of the owner.
    out = run(base=BASE, caps="offline", feature=feature, profile={"base": f"{BASE}/", feature: f"{BASE}/v1/{feature}/"})
    assert out["settled"]["generation"] == ["Unavailable", "off"]


@needs_node
def test_a_picture_needs_the_name_of_its_renderer_which_only_the_service_tells():
    out = run(base=BASE, caps="offline", feature="image", profile={"base": BASE, "image": "https://other.example/make"})
    assert out["settled"]["can"] is False
    assert out["requests"] == [f"GET {BASE}/"]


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
@pytest.mark.parametrize("click", [True, "gray"])
def test_a_site_that_cannot_publish_disables_the_button_and_sends_nothing(click):
    """Nobody can press the gray button. A script can, and nothing is sent then either."""
    out = run(base=BASE, caps=caps(), learn=OFF, record=True, click=click)
    assert out["settled"]["button"] is True
    assert "turned off for this site" in out["settled"]["target"]
    assert "Save the file: the owner of the site" in out["settled"]["target"]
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
    assert out["keyboard"] == "save"  # the way that is still open
    assert out["drafts"] == [["T", "draft", ""]]
    assert out["clicked"]["button"] is True
    assert "refused this site's publishing key for owner/site" in out["clicked"]["target"]
    assert "Save the file: the owner of the site" in out["clicked"]["target"]


@needs_node
def test_a_page_that_opens_takes_the_keyboard_from_nobody():
    out = run(base=BASE, caps=caps(), learn=OFF, record=True)
    assert (out["settled"]["button"], out["keyboard"]) == (True, "elsewhere")


@needs_node
def test_a_lost_publication_says_so_and_can_be_tried_again():
    out = run(base=BASE, caps=caps(), learn=learn(), post="offline", record=True, click=True)
    assert out["pubStatus"] == ("Publication failed; this draft is still local. "
                                "The connection broke before an answer came. Your request may have arrived.")
    assert (out["clicked"]["button"], out["keyboard"]) == (False, "publish")


@needs_node
def test_declining_the_question_sends_nothing():
    out = run(base=BASE, caps=caps(), learn=learn(), record=True, click=True, confirm=False)
    assert len(out["confirms"]) == 1
    assert not [r for r in out["requests"] if r.startswith("POST")]


@needs_node
def test_the_head_notices_that_the_connection_is_gone_and_that_it_is_back():
    """What was known half a minute ago is not true any more."""
    gone, back = {"caps": "offline", "learn": "offline"}, {"caps": caps(), "learn": learn()}
    out = run(base=BASE, caps=caps(), learn=learn(), then=[["offline", gone], ["online", back]])
    assert out["settled"]["generation"] == ["Ready", "ready"]
    assert out["offline"]["mode"] == ["Unreachable", "off"]
    assert out["offline"]["generation"] == ["Unavailable", "off"] and out["offline"]["can"] is False
    assert out["offline"]["line"] == "You are offline, so there is no way to proxy.example."
    assert out["online"]["generation"] == ["Ready", "ready"] and out["online"]["can"] is True


@needs_node
def test_a_connection_that_is_back_at_once_is_noticed_too():
    """The question that was asked without a connection still waits then. Its failure says nothing about now."""
    gone, back = {"caps": "offline", "learn": "offline"}, {"caps": caps(), "learn": learn()}
    out = run(base=BASE, caps=caps(), learn=learn(), quick=True, then=[["offline", gone], ["online", back]])
    assert (out["last"]["mode"], out["last"]["generation"], out["last"]["can"]) == (["Online", "ready"], ["Ready", "ready"], True)


@needs_node
def test_a_service_on_this_computer_works_without_a_connection():
    local = "http://127.0.0.1:8000"
    out = run(base=local, caps=caps(), learn=learn(), then=[["offline", {}]])
    assert out["offline"]["mode"] == ["Local", "ready"]
    assert out["offline"]["generation"] == ["Ready", "ready"]
    # When it is off, that is not because of the connection.
    out = run(base=local, caps=caps(), learn=learn(), then=[["offline", {"caps": "offline"}]])
    assert "No answer from the AI service on this computer" in out["offline"]["line"]


@needs_node
def test_the_head_asks_again_after_a_request_without_an_answer():
    out = run(base=BASE, caps=caps(), learn=learn(), then=[["ai-learn-no-answer", {"learn": "offline"}]])
    # The shared answer of the service is still good here: generation-ui.js forgets it when it is not.
    assert out["ai-learn-no-answer"]["asked"] == [f"GET {BASE}/v1/learn"]
    assert out["ai-learn-no-answer"]["publication"] == ["Unknown", "pending"]


# --- the pages ------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_every_form_says_what_the_service_can_do_and_only_an_entry_goes_to_a_repository(kind):
    html = page(kind)
    for mark in ("status ", "mode ", "generation "):
        assert html.count(f"data-studio-{mark}") == 1, mark
    assert html.count("data-studio-publication ") == (KINDS[kind]["group"] == "entry")
    assert html.count("data-studio-status-line") == 1


def standby(answer, state="standby"):
    """The same document from a service whose owner paused what costs money."""
    answer = json.loads(json.dumps(answer))
    answer["body"]["capabilities"]["spend_guard"] = {"access": {"mode": "window", "state": state}}
    return answer


PAUSED = "The owner of this site has paused the AI models for now."


@needs_node
@pytest.mark.parametrize("state", ["active", "open", "", None])
def test_only_a_pause_is_shown_as_one(state):
    out = run(base=BASE, caps=standby(caps(), state), learn=learn())["settled"]
    assert (out["generation"], out["can"]) == (["Ready", "ready"], True)


@needs_node
def test_a_pause_is_said_before_the_press_and_ends_by_itself():
    """The service says in public that its owner paused the models. A page that says "Ready" would send the reader to a refusal."""
    out = run(base=BASE, caps=standby(caps()), learn=learn(), then=[["online", {"caps": caps()}]], record=True)
    paused, later = out["settled"], out["online"]
    assert (paused["generation"], paused["can"], paused["mode"]) == (["Paused", "off"], False, ["Online", "ready"])
    assert paused["line"].startswith(PAUSED)
    assert out["says"] == "Write what you want, or choose what it is about."
    assert (later["generation"], later["can"]) == (["Ready", "ready"], True)


@needs_node
@pytest.mark.parametrize(("model", "label", "can"), [("stub/echo", "Test model", True), ("my-own", "Model not listed", True), ("", "Choose a model", True), ("lab/any", "Paused", False), ("gpt-x@demo", "Paused", False), ("gpt-x@elsewhere", "Model not listed", True)])
def test_a_pause_holds_back_what_costs_the_site_money(model, label, can):
    answer = standby(caps("live", {"id": "openai/gpt-x", "execution": "live"}, {"id": "lab/*", "execution": "live"}, {"id": "stub/echo", "execution": "test"}))
    answer["body"]["capabilities"]["generation_catalog"]["text_choice"] = {"providers": [{"id": "demo", "name": "Demo", "state": "ready", "reason": None, "models": [{"id": "gpt-x"}]}]}
    out = run(base=BASE, model=model, caps=answer, learn=learn())["settled"]
    assert (out["generation"][0], out["can"]) == (label, can)


@needs_node
@pytest.mark.parametrize(("backend", "state", "profile", "label", "can"), [
    ({"id": "maker-1", "model": "maker-1", "execution": "live"}, "live", None, "Paused", False),
    ({"id": "stub/wav", "model": "wav", "execution": "test"}, "test", None, "Test only", True),
    ({"id": "maker-1", "model": "maker-1", "execution": "live"}, "live", {"base": BASE, "audio": "https://voice.example/speak"}, "Ready", True),
], ids=["real", "test", "own"])
def test_a_pause_of_the_service_that_makes_a_medium(backend, state, profile, label, can):
    """A test sample costs nothing, and no pause reaches an address of the owner's own."""
    answer = standby(caps())
    answer["body"]["capabilities"]["generation_catalog"]["modalities"].append({"modality": "audio", "state": state, "preferred": backend["id"], "backends": [backend]})
    out = run("audio", base=BASE, caps=answer, **({"profile": profile} if profile else {}))["settled"]
    assert (out["generation"][0], out["can"]) == (label, can)
