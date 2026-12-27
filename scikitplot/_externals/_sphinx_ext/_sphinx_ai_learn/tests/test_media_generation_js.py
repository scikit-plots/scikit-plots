"""The studios for documents, audio, whiteboards and videos (``media-generation.js``), run in Node.

The real ``generation-ui.js`` and ``draft-store.js`` run beside it on a small
stand-in page. The disk is shared by all pages of a test, time passes only when a
test says so, and the AI service is a function of the test, so a reload, a lost
answer or a service that forgets a job can be told exactly. How the studios look
and feel is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from .test_draft_store_js import BROWSER

STATIC = Path(__file__).resolve().parents[1] / "_static"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

HARNESS = BROWSER + r"""
const dir = process.argv[1], AI = 'https://ai.example', log = [], files = [], asked = [];
const scripts = ['generation-ui.js', 'draft-store.js', 'media-generation.js'].map(name => fs.readFileSync(dir + '/' + name, 'utf8'));
let calls = 0;
// Wait until nothing happens any more; a service that never answers is waited for a moment only.
const tick = async () => { for (let quiet = 0, i = 0; quiet < 5 && i < 60; i += 1) { await wait(4); quiet = disk.open || calls ? 0 : quiet + 1; } };
const reply = (body, status = 200, type = 'application/json') => new Response(body instanceof Uint8Array ? body : JSON.stringify(body), {status, headers: {'Content-Type': type}});
// The AI service. A test changes what it answers.
let service = async () => reply({}, 404);
const TOPIC = {id: 't1', title: 'Step size', summary: 'How far a model moves.', domains: ['optimization'], related: ['s1']};
const SOURCE = {id: 's1', title: 'A paper', summary: 'Proof.', publisher: 'ACM', format: 'paper', url: 'https://doi.example/1'};
class El {
  constructor(tag) { Object.assign(this, {tagName: tag.toUpperCase(), dataset: {}, attributes: {}, kids: [], on: {}, found: new Map(), textContent: '', value: '', hidden: false, className: ''}); }
  // Part of the template: the same selector finds the same element.
  querySelector(s) { if (!this.found.has(s)) this.found.set(s, Object.assign(new El('div'), {parent: this})); return this.found.get(s); }
  querySelectorAll(s) { return /:checked/.test(s) ? [{getAttribute: () => 'general'}] : []; }
  addEventListener(name, f) { (this.on[name] = this.on[name] || []).push(f); } removeEventListener() {}
  dispatchEvent(e) { for (const f of this.on[e.type] || []) f(e); return true; }
  setAttribute(n, v) { this.attributes[n] = String(v); } removeAttribute(n) { delete this.attributes[n]; if (n === 'href') delete this.href; } getAttribute(n) { return this.attributes[n] ?? null; }
  append(...nodes) { for (const n of nodes) { if (n instanceof El) { n.remove(); n.parent = this; } this.kids.push(n); } }
  insertBefore(n, at) { n.remove(); n.parent = this; this.kids.splice(at ? this.kids.indexOf(at) : this.kids.length, 0, n); }
  replaceChildren(...nodes) { this.kids = []; this.append(...nodes); } before() {}
  remove() { if (this.parent) this.parent.kids = this.parent.kids.filter(k => k !== this); this.parent = null; }
  get firstElementChild() { return this.kids[0] || null; } get nextElementSibling() { return this.parent.kids[this.parent.kids.indexOf(this) + 1] || null; }
  focus() { this.page.activeElement = this; } scrollIntoView() {} closest() { let at = this; while (at && !at.hidden) at = at.parent; return at || null; }
  click() { if (this.tagName === 'A') files.push(this.download); (this.on.click || []).forEach(f => f({})); }
  // Text of an element made by a script.
  get words() { return this.hidden ? '' : [this.textContent, ...this.kids.map(k => k instanceof El ? k.words : String(k))].filter(Boolean).join(' '); }
}
function page(kind, more = {}) {
  const timers = [], body = new El('body'), root = new El('section'), form = root.querySelector('form'), card = root.querySelector('[data-media-result]');
  const document = {body, activeElement: body, querySelectorAll: s => s === '[data-media-generation]' ? [root] : [], querySelector: () => null, addEventListener() {}, removeEventListener() {},
    createElement: tag => Object.assign(new El(tag), {page: document}), createTextNode: text => text};
  for (const s of ['[data-generation-submit]', '[data-generation-library-filter]', '[name="instructions"]', '[data-generation-context-filter="topic"]', '[data-generation-context-prompt]']) root.querySelector(s).page = document;
  card.querySelector('[data-media-title]').page = document;
  root.dataset.mediaGeneration = kind;
  root.querySelector('[data-media-payload]').textContent = JSON.stringify({site_id: 'site', revision: more.revision || 'r1', topics: [TOPIC, {id: 't2', title: 'Adım büyüklüğü'}], sources: [SOURCE, {id: 's2', title: 'Another paper'}], made: [{id: 'w1', title: 'Old board', related: ['x', 't1'], href: '../old/index.html'}]});
  const field = (name, value, options) => Object.assign(new El('input'), {name, value, ...(options ? {options: options.map(v => ({value: v}))} : {}), ...(typeof value === 'boolean' ? {type: 'checkbox', checked: value} : {})});
  const fields = [field('instructions', kind === 'video' ? '' : 'Be brief.'), ...({
    document: [field('document_title', ''), field('format', 'markdown', ['markdown', 'rst', 'text']), field('structure', 'auto', ['auto', 'outline']), field('include_glossary', false)],
    whiteboard: [field('size', '1536x1024', ['1536x1024']), field('quality', 'auto', ['auto', 'high']), field('number_flow', false)],
    audio: [field('pacing', 'auto', ['auto', 'concise'])], video: [field('style', 'explainer', ['explainer']), field('captions', true)]}[kind])];
  form.elements = Object.fromEntries(fields.map(f => [f.name, f])); form.querySelectorAll = () => fields;
  const chosen = {active: 'topic', id: 't1', prompt: '', url: '', ...more.context};
  const context = {activeType: () => chosen.active, singleId: () => chosen.id, prompt: () => chosen.prompt, url: () => chosen.url, snapshot: () => ({...chosen}), restore: s => Object.assign(chosen, s),
    applyQuery() {}, setActive: t => { chosen.active = t; }, selectId: (type, id) => (type === 'topic' && id === 't1') ? (chosen.active = type, chosen.id = id, true) : false};
  const renderer = {id: 'maker', model: 'maker-1', ...more.renderer}, state = {can: true, state: 'ready', detail: 'No service.', endpoint: AI + '/v1/' + ({whiteboard: 'image'}[kind] || kind), renderer: kind === 'document' ? null : renderer, ...more.service};
  const heard = {}, window = {AI_LEARN_CONTEXT_API: {get: () => context}, AI_LEARN_STUDIO_STATUS: {generation: () => state, refresh: async () => more.later ? Object.assign(state, more.later) : state},
    AI_ASSISTANT_MODEL_API: {getState: () => ({active: {id: 'lab/small', model: 'lab/small'}})}, location: {href: 'https://site.example/new.html'},
    addEventListener(n, f) { (heard[n] = heard[n] || []).push(f); }, removeEventListener(n, f) { heard[n] = (heard[n] || []).filter(g => g !== f); }, dispatchEvent() {}, confirm: text => { asked.push(text); return true; }};
  const localStorage = {getItem: k => store_[k] ?? null, setItem: (k, v) => { store_[k] = v; }, removeItem: k => { delete store_[k]; }};
  const ctx = {window, document, localStorage, location: {href: 'https://site.example/new.html?x=1', origin: 'https://site.example', pathname: '/new.html', search: more.search || ''}, navigator: {}, console, crypto: globalThis.crypto,
    URL, URLSearchParams, Blob, Response, AbortController, DOMException, TextDecoder, TypeError, Event: class { constructor(type) { this.type = type; } }, CustomEvent: class { constructor(type) { this.type = type; } }, Date: Clock, BroadcastChannel,
    indexedDB: {open: () => { const r = later(() => { r.result = database(); if (!disk.rows) r.onupgradeneeded(); return r.result; }); return r; }},
    setTimeout: (f, ms) => timers.push({f, at: now_ + ms}), clearTimeout: id => { if (timers[id - 1]) timers[id - 1].f = null; },
    fetch: async (url, init = {}) => { const entry = {url: String(url), method: init.method || 'GET', headers: init.headers || {}, body: init.body ? JSON.parse(init.body) : null}; log.push(entry);
      return new Promise((ok, no) => { init.signal?.addEventListener('abort', () => no(new DOMException('stopped', 'AbortError'))); calls += 1; Promise.resolve(service(entry)).then(ok, no).finally(() => { calls -= 1; }); }); }};
  ctx.globalThis = ctx; Object.assign(window, {setTimeout: ctx.setTimeout, clearTimeout: ctx.clearTimeout}); let now_ = 0;
  vm.createContext(ctx); for (const code of scripts) vm.runInContext(code, ctx);
  const part = name => card.querySelector('[data-media-' + name + ']'), status = root.querySelector('[data-generation-status]');
  const me = {root, chosen, fields: form.elements, state, document, heard,
    press: async () => { form.dispatchEvent({type: 'submit', preventDefault() {}}); await tick(); },
    click: async name => { part(name).click(); await tick(); },
    // Time passes: what is due runs, one after the other.
    pass: async ms => { const end = now_ + ms; for (;;) { const next = timers.filter(t => t.f && t.at <= end).sort((a, b) => a.at - b.at)[0]; if (!next) break; now_ = next.at; const f = next.f; next.f = null; f(); await tick(); } now_ = end; },
    close: () => { for (const f of heard.pagehide || []) f({persisted: false}); for (const t of timers) t.f = null; },
    says: () => status.querySelector('[data-generation-status-message]').textContent, shown: () => card.hidden ? null : [part('title').textContent, part('state').textContent],
    buttons: () => ['cancel', 'download', 'copy', 'reuse', 'delete', 'link'].filter(n => !part(n).hidden), view: root.querySelector('[data-media-view]'), list: () => root.querySelector('[data-generation-library]').querySelector('[data-generation-library-grid]').kids.map(k => k.words), part};
  return me;
}
const store_ = {}, open = async (kind, more) => { const p = page(kind, more); await tick(); return p; };
const entries = () => Object.values(disk.rows || {}).sort((a, b) => a.order - b.order);
// The other half of ``bindAgain``: the box that asks before the same thing is paid twice.
const again = p => p.document.activeElement.parent.kids;
"""


def run(story, *setup):
    code = HARNESS + "\n".join(setup) + "\n(async () => { const out = await (async () => {" + story + (
        "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-e", code, str(STATIC)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


#: A service that writes a document at once.
WRITER = """
let documents = 0;
service = async ({url}) => url === AI + '/v1/document' ? reply({content: `Text ${documents += 1}`, mime_type: 'text/markdown', selected_model: 'lab/small'}) : reply({}, 404);
"""
#: A service that speaks: a job with a key, then a file with a key of its own.
SPEAKER = """
const jobs = {}, taken = {}; let ready = false;
const about = (id, state) => ({generation_id: id, generation_capability: 'key-' + id, execution: {state, stage: state === 'running' ? 'synthesizing' : state, progress: 0.4},
  artifacts: state === 'ready' ? [{artifact_id: 'f-' + id, artifact_capability: 'filekey-' + id}] : []});
service = async ({url, method, headers}) => {
  const [, route, id, action] = url.slice(AI.length + 3).split('/').length > 1 ? [null, ...url.slice(AI.length + 4).split('/')] : [null, url.slice(AI.length + 4)];
  if (route === 'generated-artifacts') return headers['X-Artifact-Capability'] === 'filekey-' + id.slice(2) ? reply(new Uint8Array(4), 200, 'audio/wav') : reply({}, 404);
  if (!id) { const name = taken[headers['Idempotency-Key']] = taken[headers['Idempotency-Key']] || 'j' + (Object.keys(jobs).length + 1); jobs[name] = 'running'; return reply(about(name, 'queued'), 202); }
  if (!jobs[id] || headers['X-Generation-Capability'] !== 'key-' + id) return reply({error: {message: 'Unknown.'}}, 404);
  if (action === 'cancel') { if (ready) return reply({}, 409); jobs[id] = 'cancelled'; }
  return reply(about(id, ready ? 'ready' : jobs[id]));
};
"""


def test_a_document_is_kept_with_its_settings_and_survives_a_reload():
    out = run("""
      const p = await open('document'); p.fields.format.value = 'rst'; p.fields.include_glossary.checked = true; p.fields.document_title.value = ' My  title ';
      await p.press(); const first = {says: p.says(), shown: p.shown(), buttons: p.buttons(), list: p.list().length, busy: 'aria-disabled' in p.root.querySelector('[data-generation-submit]').attributes, guard: (p.heard.beforeunload || []).length};
      p.close(); const q = await open('document', {revision: 'r2', context: {id: 't2'}}); const [row] = entries();
      const later = {shown: q.shown(), text: q.view.kids[0].textContent, row: [row.title, row.state, row.model, row.base_revision, await row.file.text(), row.file.type]};
      q.fields.format.value = 'markdown'; await q.click('reuse');
      return {first, later, sent: log[0].body, again: [q.chosen.id, q.fields.format.value, q.fields.include_glossary.checked], requests: log.length};
    """, WRITER)
    assert out["first"] == {"says": "The document is ready. It is saved in this browser.", "shown": ["My title", "Only in this browser"],
                            "buttons": ["download", "copy", "reuse", "delete"], "list": 1, "busy": False, "guard": 0}
    assert out["later"] == {"shown": ["My title", "Only in this browser"], "text": "Text 1",
                            "row": ["My title", "draft", "lab/small", "r1", "Text 1", "text/markdown"]}
    assert out["again"] == ["t1", "rst", True]
    assert out["requests"] == 1
    sent = out["sent"]
    assert (sent["title"], sent["format"], sent["selected_model"]) == ("My title", "rst", "lab/small")
    for words in ("Title: Step size", "Context: How far a model moves.", "Document instructions: Be brief.", "Audience: general",
                  "Title of the document:", "glossary"):
        assert words in sent["prompt"]


def test_the_same_again_is_asked_before_it_is_paid_twice():
    out = run("""
      const p = await open('document'); await p.press(); await p.press();
      const box = again(p).map(k => k.textContent), asked_ = {says: p.says(), requests: log.length};
      again(p)[2].click(); await tick(); const second = p.shown();
      p.chosen.id = 't2'; await p.press();
      return {box, asked_, second, versions: entries().map(r => [r.title, r.version]), requests: log.length};
    """, WRITER)
    assert out["box"][0].startswith("You already made this on")
    assert out["box"][1:] == ["Open it", "Make another version"]
    assert out["asked_"] == {"says": "You already made this with the same settings.", "requests": 1}
    assert out["versions"] == [["Step size", 1], ["Step size", 2], ["Adım büyüklüğü", 1]]
    assert out["requests"] == 3


@pytest.mark.parametrize(
    ("kind", "change", "text", "focus"),
    [
        ("document", "p.chosen.id = ''", "Choose a topic.", '[data-generation-context-filter="topic"]'),
        ("audio", "p.fields.instructions.value = ' '", "Write what you want in “Shape the explanation”.", '[name="instructions"]'),
        ("whiteboard", "p.chosen.active = 'prompt'", "Write a prompt.", "[data-generation-context-prompt]"),
        ("whiteboard", "Object.assign(p.chosen, {active: 'prompt', prompt: 'x'.repeat(12000)})", "characters too long for the service. Shorten the prompt or the instructions.",
         "[data-generation-context-prompt]"),
        ("video", "Object.assign(p.chosen, {active: 'prompt', prompt: 'x'.repeat(6001)})", "This is 1 characters too long", "[data-generation-context-prompt]"),
        ("audio", "Object.assign(p.state, {can: false})", "No service. Nothing was sent. You can save the form or copy the request.", None),
    ],
)
def test_what_cannot_work_is_not_sent_and_the_reader_hears_why(kind, change, text, focus):
    out = run(f"""
      const p = await open('{kind}'); {change}; await p.press();
      const at = {json.dumps(focus)}; return [p.says(), log.length, entries().length, !at || p.document.activeElement === p.root.querySelector(at)];
    """)
    assert text in out[0]
    assert out[1:] == [0, 0, True]


def test_a_service_that_was_away_when_the_page_opened_is_asked_again():
    assert run("""
      const p = await open('document', {service: {can: false, detail: 'No answer from ai.example.'}, later: {can: true}}); await p.press(); return [p.says(), entries().length];
    """, WRITER) == ["The document is ready. It is saved in this browser.", 1]


def test_a_job_goes_on_after_the_page_was_closed_and_its_key_is_forgotten():
    out = run("""
      const p = await open('audio'); await p.press(); const began = {says: p.says(), shown: p.shown(), buttons: p.buttons(), job: entries()[0].draft.job};
      await p.pass(2000); const stage = p.shown()[1]; p.close(); const before = log.length; await p.pass(60000); const quiet = log.length === before;
      ready = true; const q = await open('audio'); const resumed = q.shown(); await q.pass(2000); const [row] = entries();
      return {began, stage, quiet, resumed, says: q.says(), shown: q.shown(), player: q.view.kids[0].tagName, buttons: q.buttons(), state: row.state, size: row.file.size, disk: JSON.stringify(row).includes('key-'), posts: log.filter(r => r.method === 'POST').length};
    """, SPEAKER)
    assert out["began"]["job"] == {"id": "j1", "key": "key-j1", "address": "https://ai.example/v1/audio", "stage": "queued", "progress": 0.4}
    assert out["began"]["says"] == "The service is making “Step size”. You can leave this page and come back within an hour."
    assert out["began"]["buttons"] == ["cancel", "reuse", "delete"]
    assert out["stage"] == "Speaking · 40 %"
    assert out["quiet"]
    assert out["resumed"] == ["Step size", "Speaking · 40 %"]
    assert (out["says"], out["shown"], out["player"]) == ("“Step size” is ready.", ["Step size", "Only in this browser"], "AUDIO")
    assert (out["state"], out["size"], out["disk"], out["posts"]) == ("draft", 4, False, 1)


def test_the_keys_of_a_job_go_only_to_the_address_that_gave_them():
    assert run("""
      const p = await open('audio'); await p.press(); p.close(); ready = true;
      const q = await open('audio', {service: {endpoint: 'https://new.example/v1/audio'}}); await q.pass(5000);
      return [entries()[0].state, [...new Set(log.map(r => new URL(r.url).host))]];
    """, SPEAKER) == ["draft", ["ai.example"]]


@pytest.mark.parametrize("address", ["http://other.example/v1/audio", "", "javascript:alert(1)", "https://user:secret@ai.example/v1/audio"])
def test_a_damaged_job_sends_its_key_nowhere(address):
    assert run(f"""
      const p = await open('audio'); await p.press(); p.close(); entries()[0].draft.job.address = {json.dumps(address)};
      const n = log.length, q = await open('audio'); await q.pass(5000); return [log.length - n, entries()[0].state, q.shown()[1]];
    """, SPEAKER) == [0, "failed", "Not made. The address of the service is damaged."]


def test_an_answer_that_got_lost_is_not_paid_twice():
    out = run("""
      const speak = service; service = async r => { if (r.method === 'GET') return reply({}); await speak(r); throw new TypeError('Failed to fetch'); };
      const p = await open('audio'); await p.press(); const says = p.says(); p.chosen.id = 't2'; await p.press(); service = speak;
      p.chosen.id = 't1'; await p.press(); p.chosen.id = 't2'; await p.press(); await p.press(); again(p)[2].click(); await tick();
      const [a, b, c, d, e] = log.filter(r => r.method === 'POST').map(r => r.headers['Idempotency-Key']);
      return {says, same: [a === c, b === d], other: [a !== b, e !== d], rows: entries().map(r => [r.draft.job.id, r.title, r.version])};
    """, SPEAKER)
    # Another version is another job, and no request gets the job of another one.
    assert out == {"says": "The audio was not made: The connection broke before an answer came. Your request may have arrived.", "same": [True, True], "other": [True, True],
                   "rows": [["j1", "Step size", 1], ["j2", "Adım büyüklüğü", 1], ["j3", "Adım büyüklüğü", 2]]}


def test_a_document_that_stopped_at_the_limit_is_kept_and_said_to_be_cut():
    out = run("""
      let reason = 'length'; service = async () => reply({content: 'Half a sen', mime_type: 'text/markdown', selected_model: 'lab/small', finish_reason: reason});
      const p = await open('document'); await p.press(); const cut = [p.says(), p.shown(), entries()[0].cut, p.buttons()]; p.close();
      const q = await open('document'); const later = [q.shown()[1], q.list()[0]];
      reason = 'stop'; q.fields.format.value = 'rst'; await q.press();
      return {cut, later, whole: [q.says(), q.shown()[1], entries()[1].cut]};
    """)
    end = "Its end is missing: the model reached its length limit."
    assert out["cut"] == [
        "The document stopped at the length limit, so its end is missing. It is saved in this browser. Ask for less, or choose another model.",
        ["Step size", f"Only in this browser. {end}"], True, ["download", "copy", "reuse", "delete"]]
    # Who comes back tomorrow is told too, in the result and in the list.
    assert out["later"][0] == f"Only in this browser. {end}" and end in out["later"][1]
    assert out["whole"] == ["The document is ready. It is saved in this browser.", "Only in this browser", False]


@pytest.mark.parametrize("reason", ["", "finish_reason: null", "finish_reason: 'tired'"])
def test_a_document_of_a_service_that_does_not_know_is_not_called_cut(reason):
    assert run(f"""
      service = async () => reply({{content: 'Text', mime_type: 'text/markdown', {reason}}});
      const p = await open('document'); await p.press(); return [p.says(), entries()[0].cut];
    """) == ["The document is ready. It is saved in this browser.", False]


def test_an_answer_that_does_not_name_the_job_stores_nothing():
    assert run("""
      service = async () => reply({execution: {state: 'queued'}}, 202); const p = await open('audio'); await p.press(); return [p.says(), entries().length, p.shown()];
    """) == ["The audio was not made: The AI service took the request but did not say which job it is.", 0, None]


@pytest.mark.parametrize(
    ("answer", "state", "text"),
    [
        ("new TypeError('Failed to fetch')", "running", "No news of “Step size”: The AI service does not answer. It may still be starting. Asking again…"),
        ("reply({error: {message: 'Busy.'}}, 503)", "running", "No news of “Step size”: Busy. Asking again…"),
        ("reply({detail: 'Slow down'}, 429)", "running", "Slow down. Asking again…"),
        ("reply({}, 404)", "failed", "The service does not have it any more. Make it again with the same settings."),
        ("reply({error: {message: 'Not for this site.'}}, 403)", "failed", "“Step size”: Not for this site."),
        ("reply({...about('j1', 'failed'), error: {message: 'The voice broke.'}})", "failed", "“Step size”: The voice broke."),
        ("reply({...about('j1', 'ready'), artifacts: []})", "failed", "does not have it any more"),
    ],
)
def test_only_an_answer_ends_a_job(answer, state, text):
    out = run(f"""
      const p = await open('audio'); await p.press(); const speak = service; service = async () => {{ const a = {answer}; if (a instanceof Error) throw a; return a; }};
      await p.pass(4000); const then = [entries()[0].state, p.says()]; service = speak; ready = true; await p.pass(20000);
      return {{then, now: entries()[0].state, buttons: p.buttons()}};
    """, SPEAKER)
    assert out["then"][0] == state
    assert text in out["then"][1]
    assert out["now"] == ("draft" if state == "running" else "failed")
    assert out["buttons"] == (["download", "reuse", "delete"] if state == "running" else ["reuse", "delete"])


def test_cancelling_a_job_tells_the_service_and_leaves_nothing_behind():
    assert run("""
      const p = await open('audio'); await p.press(); await p.click('cancel'); const gone = [jobs.j1, entries().length, p.shown(), p.says()];
      await p.press(); ready = true; await p.click('cancel'); const late = p.shown(); await p.pass(3000);
      return {gone, late, then: p.shown()};
    """, SPEAKER) == {"gone": ["cancelled", 0, None, "It was cancelled. The form is unchanged."],
                      # It was finished already: the reader gets it.
                      "late": ["Step size", "Waiting to start · 40 %"], "then": ["Step size", "Only in this browser"]}


def test_deleting_a_running_job_stops_it_first():
    assert run("""
      const p = await open('audio'); await p.press(); await p.click('delete'); await p.pass(60000);
      return [asked, jobs.j1, entries().length, p.list().length, log.filter(r => r.method === 'GET').length];
    """, SPEAKER) == [["Stop making “Step size” and delete it?"], "cancelled", 0, 0, 0]


def test_a_picture_that_is_being_made_can_be_cancelled():
    out = run("""
      service = async ({url}) => url.endsWith('/cancel') ? reply({}) : new Promise(() => {});
      const p = await open('whiteboard'); await p.press(); const during = [p.shown(), p.buttons(), p.heard.beforeunload.length, entries().length]; await p.press();
      p.document.activeElement = p.part('cancel'); await p.click('cancel');
      return {during, after: [p.shown(), p.says(), p.heard.beforeunload.length], focus: p.document.activeElement === p.root.querySelector('[data-generation-submit]'),
        sent: log.map(r => r.url.slice(AI.length)), token: log[0].body.cancel_token === log[1].body.cancel_token};
    """)
    # A second press while it is being made sends nothing, and leaving the page is asked about.
    assert out == {"during": [["Step size", "Working"], ["cancel"], 1, 0], "after": [None, "It was cancelled. The form is unchanged.", 0], "focus": True,
                   "sent": ["/v1/image", "/v1/artifacts/provider-output/cancel"], "token": True}


def test_every_picture_has_a_name_of_its_own_and_only_a_picture_is_taken():
    out = run("""
      let type = 'image/png'; service = async () => reply(new Uint8Array(9), 200, type);
      const p = await open('whiteboard', {service: {state: 'test'}}); await p.press(); await p.press(); again(p)[2].click(); await tick();
      const [one, two] = log.map(r => r.body), rows = entries(); type = 'image/svg+xml'; p.chosen.id = 't2'; await p.press(); const refused = [p.says(), entries().length];
      service = async () => reply({error: {message: 'No picture service.'}}, 404); await p.press();
      return {names: [one.dedupe_key !== two.dedupe_key, /^[0-9a-f]{32}$/.test(one.dedupe_key), /^[0-9a-f]{64}$/.test(one.cancel_token)],
        rest: {...one, dedupe_key: 0, cancel_token: 0, prompt: one.prompt.split('\\n')[0]}, rows: rows.map(r => [r.file.type, r.version, r.draft.result]), refused, why: p.says(), shown: p.shown(), note: p.list()[0]};
    """)
    assert out["names"] == [True, True, True]
    assert out["rest"] == {"contract": "scikitplot-provider-artifact-output-v1", "generator_id": "maker", "kind": "image", "prompt": "Title: Step size",
                           "mime_type": "image/png", "options": {"size": "1536x1024", "quality": "auto"}, "dedupe_key": 0, "cancel_token": 0}
    assert out["rows"] == [["image/png", 1, {"sample": True}], ["image/png", 2, {"sample": True}]]
    assert "unexpected content type: image/svg+xml" in out["refused"][0]
    assert out["refused"][1] == 2
    assert out["why"] == "The whiteboard was not made: No picture service."
    # After a failure the reader sees the last result again, and a sample never looks like the real thing.
    assert out["shown"] == ["Step size", "Only in this browser. This is a sample picture, not a whiteboard."]
    assert "sample picture" in out["note"]


FILM = """
const film = (state, more) => ({generation_id: 'v1', status: state, stage: state, progress: 0.5, ...more});
let answer = film('running'); service = async ({method}) => reply(method === 'POST' ? film('queued') : answer, method === 'POST' ? 202 : 200);
"""


def test_a_video_request_holds_the_topic_with_its_sources_and_no_private_address():
    sent = run("const p = await open('video'); await p.press(); return log[0].body;", FILM)
    assert sent["input"] == {"mode": "topic", "topic": {
        "id": "t1", "title": "Step size", "summary": "How far a model moves.", "domains": ["optimization"],
        "sources": [{"id": "s1", "title": "A paper", "summary": "Proof.", "publisher": "ACM", "format": "paper", "url": "https://doi.example/1"}]}}
    assert sent["provenance"] == {"site_id": "site", "catalog_revision": "r1", "source_page": "https://site.example/new.html"}
    assert sent["client_request_id"]
    assert (sent["model_selection"]["model"], sent["presentation"]["captions"]) == ("lab/small", True)


@pytest.mark.parametrize(
    ("result", "shown", "buttons", "href"),
    [
        ("{url: 'https://video.example/1'}", "Only in this browser", ["reuse", "delete", "link"], "https://video.example/1"),
        ("{url: 'javascript:alert(1)'}", "Only in this browser", ["reuse", "delete"], None),
        ("{url: '', test_mode: true}", "Only in this browser. This was a test: no video was made.", ["reuse", "delete"], None),
    ],
)
def test_a_finished_video_is_a_link_that_is_safe_to_open(result, shown, buttons, href):
    out = run(f"""
      const p = await open('video'); await p.press(); await p.pass(2000); const stage = p.shown()[1]; answer = film('ready', {{result: {result}, execution: {{renderer: 'cutter'}}}}); await p.pass(5000);
      return {{stage, shown: p.shown()[1], buttons: p.buttons(), href: p.part('link').href ?? null, meta: p.part('meta').textContent}};
    """, FILM)
    assert out["stage"] == "Working · 50 %"
    assert (out["shown"], out["buttons"], out["href"]) == (shown, buttons, href)
    assert ("Made by cutter" in out["meta"]) is ("test" not in shown)


def test_a_result_that_the_browser_cannot_store_is_shown_and_the_reader_is_told():
    out = run("""
      const p = await open('document'); disk.broken = 'QuotaExceededError'; await p.press(); const doc = [p.says(), p.shown()[1], p.buttons()];
      return {doc, disk: entries().length};
    """, WRITER)
    assert out["doc"][0] == ("The document is ready. It is not saved: this browser has no more room for this site. "
                             "Copy or download it before you leave the page.")
    assert out["doc"][1:] == ["Not saved: gone when you leave this page", ["download", "copy", "reuse", "delete"]]
    assert out["disk"] == 0


def test_a_new_version_of_a_published_one_starts_from_its_topic():
    out = run("""
      const p = await open('whiteboard', {search: '?from=whiteboard&id=w1', context: {id: ''}}), note = p.root.querySelector('[data-media-variant]');
      const q = await open('whiteboard', {search: '?from=audio&id=w1', context: {id: ''}});
      const film_ = await open('video', {search: '?from=video&id=w1'}); await film_.press();
      return [note.hidden, note.words, note.kids[1].href, p.chosen.id, q.chosen.id, log[0].body.derived_from_video_id];
    """, FILM)
    assert out == [False, "A new version of  Old board .", "../old/index.html", "t1", "", "w1"]


def test_pasted_text_and_titles_of_any_language_work():
    out = run("""
      const p = await open('document', {context: {active: 'prompt', prompt: 'From a PDF\\u000c\\u0002 with\\n\\ntwo parts'}}); await p.press();
      p.fields.document_title.value = 'Adım büyüklüğü — 学习率 🙂'; await p.press(); await p.click('download'); p.fields.document_title.value = '🙂'; await p.press(); await p.click('download');
      return {prompt: log[0].body.prompt.slice(0, 37), title: log[0].body.title, files, id: entries()[2].id};
    """, WRITER)
    assert out["prompt"] == "Prompt: From a PDF   with\n\ntwo parts\n"
    assert out["title"] == "From a PDF with two parts"
    assert out["files"] == ["adım-büyüklüğü-学习率.md", f"{out['id']}.md"]


def test_a_saved_choice_that_is_gone_keeps_the_default():
    assert run("""
      store_['learn-document:v2:site:draft'] = JSON.stringify({version: 1, state: {format: 'pdf', structure: 'outline', include_glossary: 'yes', instructions: 'Mine', context: {id: 't2'}}});
      const p = await open('document'); return [p.fields.format.value, p.fields.structure.value, p.fields.include_glossary.checked, p.fields.instructions.value, p.chosen.id];
    """) == ["markdown", "outline", False, "Mine", "t2"]


def test_two_tabs_show_one_job_and_a_card_keeps_its_place_while_it_changes():
    out = run("""
      const p = await open('audio'), q = await open('audio'); await p.press(); const seen = [q.list().length, q.shown()];
      const grid = q.root.querySelector('[data-generation-library]').querySelector('[data-generation-library-grid]'), card = grid.kids[0]; await q.pass(2000); const same = grid.kids[0] === card, words = card.words;
      ready = true; await q.pass(5000); const player = q.view.kids[0], end = q.shown(); p.chosen.id = 't2'; await p.press();
      return {seen, same, stage: words.includes('Speaking · 40 %'), end, playing: q.view.kids[0] === player, made: entries().length, posts: log.filter(r => r.method === 'POST').length};
    """, SPEAKER)
    assert out == {"seen": [1, None], "same": True, "stage": True, "end": ["Step size", "Only in this browser"], "playing": True, "made": 2, "posts": 2}
