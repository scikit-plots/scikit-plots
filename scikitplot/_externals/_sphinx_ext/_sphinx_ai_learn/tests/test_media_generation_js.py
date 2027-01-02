"""Making a document, audio, a whiteboard or a video (``media-generation.js``), run in Node on the real templates.

``_page.js`` is the page, with the real form (``create-form.js``) and the real picker of a topic
(``generation-context.js``). The disk is shared by all pages of a test, time passes only when a test
says so, and the AI service is a function of the test, so a reload, a lost answer or a service that
forgets a job can be told exactly. How the pages look and feel is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from .._form import KINDS, form_kind
from .test_draft_store_js import BROWSER

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

TOPICS = [
    {"id": "t1", "title": "Step size", "summary": "How far a model moves.", "domains": ["optimization"], "related": ["s1"]},
    {"id": "t2", "title": "Adım büyüklüğü"},
]
SOURCES = [
    {"id": "s1", "title": "A paper", "summary": "Proof.", "publisher": "ACM", "format": "paper", "url": "https://doi.example/1"},
    {"id": "s2", "title": "Another paper"},
]
MEDIA = [kind for kind, row in KINDS.items() if row["group"] == "media"]


def page(kind):
    """The page of one kind, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    made = [{"id": "w1", "title": "Old board", "related": ["x", "t1"], "href": "../old/index.html"}]
    payload = {"site_id": "site", "revision": "r1", "topics": TOPICS, "sources": SOURCES, "made": made}
    return env.get_template("learn/media-generation.html").render(
        form=form_kind(kind), site_id="site", runtime="https://ai.example", topics=TOPICS, sources=SOURCES, payload=json.dumps(payload))


HARNESS = r"""
const dir = process.argv[2], AI = 'https://ai.example', log = [], files = [], asked = [], copied = [];
const scripts = ['readable', 'generation-ui', 'generation-context', 'create-form', 'draft-store', 'media-generation'].map(name => fs.readFileSync(`${dir}/${name}.js`, 'utf8'));
let calls = 0;
// Wait until nothing happens any more; a service that never answers is waited for a moment only.
const tick = async () => { for (let quiet = 0, i = 0; quiet < 5 && i < 60; i += 1) { await wait(4); quiet = disk.open || calls ? 0 : quiet + 1; } };
const reply = (body, status = 200, type = 'application/json') => new Response(body instanceof Uint8Array ? body : JSON.stringify(body), {status, headers: {'Content-Type': type}});
// The AI service. A test changes what it answers.
let service = async () => reply({}, 404);
const store_ = {}, tabs = {};
/* A page of one kind. `about`: what it is about, [type, id or text], and [] for nothing. `tab`: where it is opened. */
async function open(kind, {about = ['topic', 't1'], tab = 'A', revision, search = '', hash = '', from = 'https://site.example/explore.html', renderer, later: after, service: known, model = 'lab/small', chat = `${AI}/v1/chat/completions`, again: how = 'navigate'} = {}) {
  const page = new Page(pages[kind]), {document} = page, one = s => document.querySelector(s), timers = [], heard = {}, root = one('.learn-generation-shell');
  document.referrer = from;
  if (revision) { const data = one('[data-media-payload]'); data.textContent = JSON.stringify({...JSON.parse(data.textContent), revision}); }
  document.addEventListener('click', event => { if (event.target.tagName === 'A' && event.target.download) files.push(event.target.download); });
  const maker = {id: 'maker', model: 'maker-1', ...renderer};
  const state = {can: true, state: 'ready', detail: 'No service.', endpoint: `${AI}/v1/${{whiteboard: 'image'}[kind] || kind}`, renderer: kind === 'document' ? null : maker, ...known};
  const location = {href: 'https://site.example/new.html?x=1', origin: 'https://site.example', pathname: '/new.html', search, hash};
  const window = {MutationObserver: page.MutationObserver,
    AI_LEARN_STUDIO_STATUS: {generation: () => state, refresh: async () => after ? Object.assign(state, after) : state},
    AI_ASSISTANT_MODEL_API: {getState: () => ({active: model ? {id: model, model} : null}), onChange() {}, openPicker: () => true}, AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: () => chat}, location,
    addEventListener(n, f) { (heard[n] ||= []).push(f); }, removeEventListener(n, f) { heard[n] = (heard[n] || []).filter(g => g !== f); }, dispatchEvent() {},
    confirm: text => { asked.push(text); return true; },
  };
  let now = 0;
  const storage = all => ({getItem: k => all[k] ?? null, setItem: (k, v) => { all[k] = String(v); }, removeItem: k => { delete all[k]; }}), localStorage = storage(store_), sessionStorage = storage(tabs[tab] ??= {});
  const ctx = {window, document, localStorage, sessionStorage, location, navigator: {clipboard: {writeText: async text => { copied.push(text); }}}, console, crypto: globalThis.crypto,
    performance: {getEntriesByType: () => [{type: how}]}, URL, URLSearchParams, Blob, Response, AbortController, DOMException, TextDecoder, TextEncoder, TypeError, Event: page.Event, CustomEvent: page.CustomEvent, MutationObserver: page.MutationObserver, Date: Clock, BroadcastChannel,
    indexedDB: {open: () => { const r = later(() => { r.result = database(); if (!disk.rows) r.onupgradeneeded(); return r.result; }); return r; }},
    setTimeout: (f, ms) => timers.push({f, at: now + ms}), clearTimeout: id => { if (timers[id - 1]) timers[id - 1].f = null; },
    fetch: async (url, init = {}) => { const entry = {url: String(url), method: init.method || 'GET', headers: init.headers || {}, body: init.body ? JSON.parse(init.body) : null}; log.push(entry);
      return new Promise((ok, no) => { init.signal?.addEventListener('abort', () => no(new DOMException('stopped', 'AbortError'))); calls += 1; Promise.resolve(service(entry)).then(ok, no).finally(() => { calls -= 1; }); }); }};
  ctx.globalThis = ctx; Object.assign(window, {setTimeout: ctx.setTimeout, clearTimeout: ctx.clearTimeout});
  vm.createContext(ctx); for (const code of scripts) vm.runInContext(code, ctx);
  const part = name => one(`[data-media-${name}]`), field = name => one({title: '[data-form-title]', wish: '[data-form-wish]', standard: '[data-form-standard]', text: '[data-generation-context-prompt]', address: '[data-generation-context-url]'}[name] || `[data-form-setting="${name}"]`);
  const context = window.AI_LEARN_CONTEXT_API.get(root), type = (node, value) => { node.value = value; node.dispatchEvent(new page.Event('input', {bubbles: true})); };
  const me = {page, document, window, state, heard, one, part, context,
    /* Choose as a reader does: a setting, a tick, or what stands in a field. */
    set(name, value) {
      const node = field(name);
      if (node.type === 'radio') document.querySelectorAll(`[data-form-setting="${name}"]`).find(one => one.value === value).click();
      else if (node.type === 'checkbox') { if (node.checked !== value) node.click(); } else type(node, value);
    },
    get(name) { const node = field(name); return node.type === 'radio' ? document.querySelectorAll(`[data-form-setting="${name}"]`).find(one => one.checked).value : node.type === 'checkbox' ? node.checked : node.value; },
    about(kind, value) {
      if (!kind) one('[data-generation-context-none] input').click();
      else if (kind === 'topic' || kind === 'source') one(`[data-generation-context-record][data-context-kind="${kind}"][value="${value}"]`).click();
      else type(field(kind), value);
    },
    press: async () => { one('[data-create-form]').requestSubmit(); await tick(); },
    click: async name => { part(name).click(); await tick(); },
    // Time passes: what is due runs, one after the other.
    pass: async ms => { const end = now + ms; for (;;) { const next = timers.filter(t => t.f && t.at <= end).sort((a, b) => a.at - b.at)[0]; if (!next) break; now = next.at; const f = next.f; next.f = null; f(); await tick(); } now = end; },
    close: () => { for (const f of heard.pagehide || []) f({persisted: false}); for (const t of timers) t.f = null; },
    says: () => one('[data-generation-status-message]').textContent, shown: () => part('result').hidden ? null : [part('title').textContent, part('state').textContent],
    line: name => page.words(`[data-form-line="${name}"] [data-form-said]`), busy: () => one('[data-generation-submit]').hasAttribute('aria-disabled'),
    // Where the keyboard is, and whether the reader can see it.
    at: selector => document.activeElement === one(selector),
    buttons: () => ['cancel', 'download', 'copy', 'reuse', 'delete', 'link'].filter(n => !part(n).hidden), view: part('view'), cards: () => one('[data-generation-library-grid]').children, list: () => me.cards().map(k => k.textContent)};
  await tick();
  if (about.length) { me.about(...about); await tick(); }
  return me;
}
const entries = () => Object.values(disk.rows || {}).sort((a, b) => a.order - b.order);
// The other half of ``bindAgain``: the box that asks before the same thing is paid twice.
const again = p => p.one('.learn-drafts-again').children;
// A click of a mouse or a finger. `detail` counts them; `click()` is the keyboard's, with 0.
const tap = async (p, node, detail = 1) => { node.dispatchEvent(Object.assign(new p.page.Event('click', {bubbles: true}), {detail})); await tick(); };
// Another tab of the same site changes a draft, or takes it away with null.
const elsewhere = async (row, fields) => { const other = (await open('document', {tab: 'B', about: []})).window.AI_LEARN_DRAFTS.open(row.scope); await other.ready; await (fields ? other.update(row.id, fields) : other.remove(row.id)); await tick(); };
"""


def run(story, *setup):
    pages = json.dumps({kind: page(kind) for kind in MEDIA})
    code = (BROWSER + (HERE / "_page.js").read_text(encoding="utf-8") + f"const pages = {pages};" + HARNESS + "\n".join(setup) + "\n(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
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
      const p = await open('document'); p.set('format', 'rst'); p.set('include_glossary', true); p.set('title', ' My  title '); p.set('wish', 'Be brief.');
      await p.press(); const first = {says: p.says(), shown: p.shown(), buttons: p.buttons(), list: p.list().length, busy: p.busy(), guard: (p.heard.beforeunload || []).length};
      p.close(); const q = await open('document', {revision: 'r2', about: ['topic', 't2']}); const [row] = entries();
      const later = {shown: q.shown(), text: q.view.children[0].textContent, row: [row.title, row.state, row.model, row.base_revision, await row.file.text(), row.file.type]};
      q.set('format', 'markdown'); q.set('wish', 'Something else.'); await q.click('reuse');
      return {first, later, sent: log[0].body, again: [q.context.singleId('topic'), q.get('format'), q.get('include_glossary'), q.get('wish')], requests: log.length};
    """, WRITER)
    assert out["first"] == {"says": "The document is ready. It is saved in this browser.", "shown": ["My title", "Only in this browser"],
                            "buttons": ["download", "copy", "reuse", "delete"], "list": 1, "busy": False, "guard": 0}
    assert out["later"] == {"shown": ["My title", "Only in this browser"], "text": "Text 1",
                            "row": ["My title", "draft", "lab/small", "r1", "Text 1", "text/markdown"]}
    assert out["again"] == ["t1", "rst", True, "Be brief."]
    assert out["requests"] == 1
    sent = out["sent"]
    assert (sent["title"], sent["format"], sent["selected_model"]) == ("My title", "rst", "lab/small")
    for words in ("Title: Step size", "Context: How far a model moves.", "Document instructions: Create a concise, source-grounded learning document", "next questions. Be brief.",
                  "Audience: general", "Title of the document:", "glossary"):
        assert words in sent["prompt"]


def test_the_same_again_is_asked_before_it_is_paid_twice():
    out = run("""
      const p = await open('document'); await p.press(); await p.press();
      const box = again(p).map(node => node.textContent), asked_ = {says: p.says(), requests: log.length};
      again(p)[1].click(); await tick(); const second = p.shown();
      p.about('topic', 't2'); await p.press();
      return {box, asked_, second, versions: entries().map(r => [r.title, r.version]), requests: log.length};
    """, WRITER)
    assert out["box"] == ["Show it", "Make another version"]
    assert out["asked_"]["says"].startswith("You already made this with the same settings, on ")
    assert out["asked_"]["says"].endswith(". Nothing was sent.")
    assert out["asked_"]["requests"] == 1
    assert out["versions"] == [["Step size", 1], ["Step size", 2], ["Adım büyüklüğü", 1]]
    assert out["requests"] == 3


def test_a_double_click_never_pays_twice():
    """Its second click lands on what the first one brought. The keyboard has no double click, and a press after a moment is meant."""
    out = run("""
      const p = await open('document'); await p.press(); await p.press(); const n = () => log.length, one = n(), at = () => p.document.activeElement.textContent;
      again(p)[1].focus(); await tap(p, again(p)[1], 2); const keyboard_ = at(); await p.pass(150); await tap(p, again(p)[1]); const twice = [n() - one, p.one('.learn-drafts-again').hidden, keyboard_];
      await p.pass(900); await tap(p, again(p)[1]); const meant = n() - one; await p.press(); again(p)[1].click(); await tick(); return {twice, meant, keyboard: n() - one};
    """, WRITER)
    # A click takes the keyboard along. After a refused one it is at the button that costs nothing.
    assert out == {"twice": [0, False, "Show it"], "meant": 1, "keyboard": 2}


@pytest.mark.parametrize(("change", "ends"), [("p.window.AI_ASSISTANT_MODEL_API.getState = () => ({active: {id: 'lab/other', model: 'lab/other'}});", True), ("p.state.can = false;", False), ("", False)], ids=["model", "away", "nothing"])
def test_the_question_ends_when_the_same_would_not_be_made_any_more(change, ends):
    """Another model writes another document. News about the service, and a service that is away, end nothing."""
    out = run("const p = await open('document'); await p.press(); await p.press(); const asked = p.says();" + change + """
      p.one('[data-studio-status]').dispatchEvent(new p.page.CustomEvent('ai-learn-studio-status', {bubbles: true}));
      return {ended: p.one('.learn-drafts-again').hidden, main: !p.one('[data-generation-submit]').hidden, same: p.says() === asked, says: p.says()};
    """, WRITER)
    assert (out["ended"], out["main"], out["same"]) == (ends, ends, not ends)
    if ends:
        assert out["says"] == "Ready: one request. Press “Generate document”. Nothing is published."


LIBRARY = r"""
const grid = p => p.one('[data-generation-library-grid]'), item = (p, name) => p.cards().find(card => card.textContent.includes(name));
const inside = (card, label) => card.querySelectorAll('button').find(node => node.textContent === label), press = async (card, label) => { inside(card, label).click(); await tick(); };
const status = p => p.one('[data-generation-library-status]').textContent, show = async (p, mode) => { const node = p.one('[data-generation-library-filter]'); node.value = mode; node.dispatchEvent(new p.page.Event('change', {bubbles: true})); await tick(); };
const nothing = p => { const node = p.one('[data-generation-library-empty]'); return node.hidden ? null : [node.querySelector('p').textContent, !node.querySelector('button').hidden]; };
"""


def test_archive_asks_nothing_and_undo_stands_in_its_place():
    """Nothing is lost, so no question. The way back stands where the reader looks, and the keyboard is there."""
    out = run(LIBRARY + """
      const p = await open('document'); await p.press(); p.about('topic', 't2'); await p.press(); const before = p.cards().map(card => card.dataset.generationLibraryId || null), at = p.cards().indexOf(item(p, 'Step size'));
      await press(item(p, 'Step size'), 'Archive'); const gone = p.cards()[at], back = inside(gone, 'Undo'), told = [asked.length, p.cards().length, gone.querySelector('p').textContent, p.document.activeElement === back, back.getAttribute('aria-describedby') === gone.querySelector('p').id, status(p), entries()[0].state];
      back.click(); await tick(); const undone = [p.cards().map(card => card.dataset.generationLibraryId), p.document.activeElement === p.cards()[at].querySelector('summary'), status(p), entries()[0].state]; return {before, told, undone};
    """, WRITER)
    assert out["told"] == [0, 2, "“Step size” is in the archive.", True, True, "1 document shown from this browser.", "archived"]
    assert out["undone"] == [out["before"], True, "2 documents shown from this browser.", "draft"]


def test_the_way_back_goes_with_the_next_thing():
    """Another entry goes to the archive, or the reader looks at the other list: the notice is over, and nothing changes back."""
    out = run(LIBRARY + """
      const p = await open('document'); await p.press(); p.about('topic', 't2'); await p.press(); await press(item(p, 'Step size'), 'Archive'); await press(item(p, 'Adım'), 'Archive'); const second = p.list().map(text => text.replace('Undo', ''));
      await show(p, 'archived'); const kept = [p.cards().length, status(p)]; await press(item(p, 'Step size'), 'Restore'); const restored = p.list().map(text => text.replace('Undo', '')); await show(p, 'active');
      return {second, kept, restored: restored.filter(text => text.startsWith('“')), last: [p.cards().length, status(p)]};
    """, WRITER)
    assert out == {"second": ["“Adım büyüklüğü” is in the archive."], "kept": [2, "2 documents shown from this browser."], "restored": ["“Step size” is active again."], "last": [1, "1 document shown from this browser."]}


def test_another_tab_that_moves_the_entry_later_brings_no_old_notice():
    out = run(LIBRARY + """
      const p = await open('document'); await p.press(); await press(p.cards()[0], 'Archive'); inside(p.cards()[0], 'Undo').click(); await tick(); await elsewhere(entries()[0], {state: 'archived'}); return [p.cards().length, status(p), nothing(p)];
    """, WRITER)
    assert out == [0, "0 documents shown from this browser.", ["No active documents. 1 is in the archive.", True]]


def test_an_empty_list_says_why_it_is_empty():
    """The words "You have no documents yet" were wrong when all of them were in the archive."""
    out = run(LIBRARY + """
      const p = await open('document'), first = nothing(p); await show(p, 'archived'); const none = nothing(p); await show(p, 'active'); await p.press(); const some = nothing(p); await show(p, 'archived'); const archive = nothing(p); await show(p, 'active');
      await press(p.cards()[0], 'Archive'); const undo = nothing(p); await show(p, 'active'); const all = nothing(p); p.one('[data-generation-library-archive]').click(); await tick(); return {first, none, some, archive, undo, all, there: [p.cards().length, p.at('[data-generation-library-filter]'), p.one('[data-generation-library-filter]').value]};
    """, WRITER)
    yet = ["You have no documents yet. What you make is listed here, only in this browser.", False]
    assert (out["first"], out["none"], out["some"], out["undo"]) == (yet, yet, None, None)
    assert (out["archive"], out["all"]) == (["The archive is empty.", False], ["No active documents. 1 is in the archive.", True])
    assert out["there"] == [1, True, "archived"]


def test_the_menu_of_an_entry_closes_as_a_reader_expects():
    out = run(LIBRARY + """
      const p = await open('document'); await p.press(); p.about('topic', 't2'); await p.press(); const [a, b] = p.cards().map(card => card.querySelector('details')), opened = () => [a.open, b.open], seen = [];
      const click = node => node.dispatchEvent(new p.page.Event('click', {bubbles: true})), key = (node, name) => node.dispatchEvent(Object.assign(new p.page.Event('keydown', {bubbles: true}), {key: name}));
      a.open = true; click(a.querySelector('div')); seen.push(opened()); b.open = true; click(b.querySelector('div')); seen.push(opened()); click(p.one('h2')); seen.push(opened()); a.open = true; key(a.querySelector('button'), 'a'); seen.push(opened()); key(a.querySelector('button'), 'Escape'); seen.push(opened(), p.document.activeElement === a.querySelector('summary')); return seen;
    """, WRITER)
    assert out == [[True, False], [False, True], [False, False], [True, False], [False, False], True]


def test_a_browser_that_does_not_store_the_change_leaves_the_entry_where_it_is():
    out = run(LIBRARY + """
      const p = await open('document'); await p.press(); const card = p.cards()[0]; disk.broken = 'Error'; await press(card, 'Archive'); return [p.cards().length, status(p), p.document.activeElement === p.cards()[0].querySelector('summary')];
    """, WRITER)
    assert out == [1, "This browser did not store the change.", True]


@pytest.mark.parametrize("times", [1, 2])
def test_an_undo_that_was_not_stored_can_be_pressed_again(times):
    """The notice still says "is in the archive", so the next press has to mean the same as the first one."""
    out = run(LIBRARY + """
      const p = await open('document'); await p.press(); await press(p.cards()[0], 'Archive'); const undo = async () => { await press(p.cards()[0], 'Undo'); return [entries()[0].state, status(p)]; }, seen = [];
      disk.broken = 'Error'; for (let i = 0; i < TIMES; i++) seen.push(await undo()); seen.push(p.document.activeElement === inside(p.cards()[0], 'Undo')); disk.broken = ''; seen.push(await undo()); return seen;
    """.replace("TIMES", str(times)), WRITER)
    assert out == [["archived", "This browser did not store the change."]] * times + [True, ["draft", "1 document shown from this browser."]]


def test_a_service_that_was_paused_since_the_page_asked_is_told_in_the_same_words():
    out = run("""service = async () => reply({detail: 'Real models are paused by the site owner (standby).'}, 503);
      const p = await open('audio', {later: {can: false, paused: true, detail: 'The owner paused it.'}}); await p.press(); const q = await open('audio', {tab: 'B', later: {can: true}}); await q.press(); return [p.says(), q.says()];""")
    assert out == ["The owner paused it. You can copy the request.", "The audio was not made: Real models are paused by the site owner (standby)."]


@pytest.mark.parametrize("fields", ["null", "{state: 'archived'}"], ids=["deleted", "archived"])
def test_the_question_ends_when_its_draft_goes_away_in_another_tab(fields):
    out = run(f"""
      const p = await open('document'); await p.press(); await p.press(); const box = p.one('.learn-drafts-again'), asked = box.hidden; await elsewhere(entries()[0], {{message: 'x'}}); const kept = box.hidden;
      await elsewhere(entries()[0], {fields}); return [asked, kept, box.hidden, p.says()];
    """, WRITER)
    assert out == [False, False, True, "Ready: one request. Press “Generate document”. Nothing is published."]


@pytest.mark.parametrize(
    ("kind", "change", "text", "focus"),
    [
        ("document", "p.about()", "Nothing was sent. Write what you want, or choose what it is about.", "[data-form-wish]"),
        ("audio", "p.about('address', 'http://10.0.0.1/a')", "Nothing was sent. This address does not work here. Use a public one that begins with https", "[data-generation-context-url]"),
        ("audio", "p.about('address', 'https://example.org/a')", "Nothing was sent. The AI does not open the address. Write what you want, or choose something else.", "[data-form-wish]"),
        ("whiteboard", "p.about('text', 'x'.repeat(12000))", "characters too long. Shorten what you wrote.", "[data-generation-context-prompt]"),
        ("whiteboard", "p.set('wish', 'x'.repeat(12000))", "characters too long. Shorten what you wrote.", "[data-form-wish]"),
        ("video", "p.about('text', 'x'.repeat(6001))", "This is 1 character too long. Shorten what you wrote.", "[data-generation-context-prompt]"),
        ("video", "p.set('wish', 'x'.repeat(4002))", "This is 2 characters too long. Shorten what you wrote.", "[data-form-wish]"),
        ("audio", "Object.assign(p.state, {can: false})", "No service. Nothing was sent. You can copy the request.", None),
    ],
)
def test_what_cannot_work_is_not_sent_and_the_reader_hears_why(kind, change, text, focus):
    """The keyboard goes to the field that has to change, and the line around it opens."""
    out = run(f"""
      const p = await open('{kind}'); {change}; await p.press();
      const at = {json.dumps(focus)}; return [p.says(), log.length, entries().length, !at || p.at(at)];
    """)
    assert text in out[0]
    assert out[1:] == [0, 0, True]


def test_without_a_model_a_text_cannot_be_written_and_a_picture_can():
    assert run("""
      const p = await open('document', {model: ''}); await p.press(); const text = [p.says(), p.at('[data-generation-authority-open]'), log.length];
      service = async () => reply(new Uint8Array(9), 200, 'image/png'); const q = await open('whiteboard', {model: ''}); await q.press();
      const r = await open('audio', {model: '', service: {can: false, detail: 'No AI service here.'}}); return [text, log.length, r.says()];
    """) == [["Nothing was sent. No model is chosen. Choose a model.", True, 0], 1, "No AI service here. You can copy the request."]


@pytest.mark.parametrize(("kind", "field"), [("document", "prompt"), ("whiteboard", "prompt"), ("audio", "text"), ("video", "input")])
def test_a_wish_alone_is_enough(kind, field):
    """No topic is needed: the words of the reader are what it is about, and they are sent once."""
    out = run(f"""
      const p = await open('{kind}', {{about: []}}); p.set('wish', 'How a tree  grows\\nfrom a seed.'); const line = [p.line('about'), p.says()]; await p.press();
      return {{line, sent: log[0].body, title: entries()[0]?.title ?? null}};
    """, "service = async () => reply({error: {message: 'Later.'}}, 503);")
    assert out["line"] == ["Only what you write below", f"Ready: one request. Press “Generate {kind}”. Nothing is published."]
    said = json.dumps(out["sent"][field])
    assert said.count("How a tree") == 1
    assert "Prompt: How a tree" in said or out["sent"][field] == {"mode": "prompt", "prompt": "How a tree  grows\nfrom a seed."}


def test_the_standard_text_of_the_site_goes_along_until_the_reader_takes_it_away():
    out = run("""
      const p = await open('audio', {about: []}); p.set('wish', 'Say it simply.'); await p.press(); p.set('standard', false); const line = p.line('settings'); await p.press();
      return {line, texts: log.filter(row => row.method === 'POST').map(row => row.body.text)};
    """, SPEAKER)
    standard = KINDS["audio"]["standard"]
    assert [text.count(standard) for text in out["texts"]] == [1, 0]
    assert all("Say it simply." in text for text in out["texts"])
    assert out["line"] == "Normal speed · without the standard text"


def test_the_page_says_before_the_press_what_a_press_would_do():
    assert run("""
      const p = await open('whiteboard', {about: []}), said = [p.says()]; p.about('source', 's2'); said.push(p.says(), p.line('about'));
      const q = await open('video', {service: {can: false, state: 'off', detail: 'This site does not make videos yet.'}}); said.push(q.says());
      const r = await open('audio', {service: {can: false, state: 'pending', detail: 'Asking.'}}); said.push(r.says()); return [...said, log.length];
    """) == ["Write what you want, or choose what it is about.", "Ready: one request. Press “Generate whiteboard”. Nothing is published.", "Another paper",
             "This site does not make videos yet. You can copy the request.", "Ready: one request. Press “Generate audio”. Nothing is published.", 0]


def test_the_request_can_be_copied_and_nothing_is_sent():
    out = run("""
      const p = await open('document', {about: []}); await p.page.press('[data-generation-copy-request]'); await tick(); const empty = [p.says(), copied.length];
      p.about('topic', 't1'); p.page.press('[data-generation-copy-request]'); await tick(); return {empty, says: p.says(), copied: JSON.parse(copied[0]), sent: log.length};
    """)
    assert out["empty"] == ["Nothing was copied. Write what you want, or choose what it is about.", 0]
    assert out["says"] == "The request is copied. Nothing was sent. Paste it into any AI."
    assert (out["copied"]["contract"], out["copied"]["title"], out["sent"]) == ("assistant.document-generation-request.v1", "Step size", 0)


def test_what_nobody_can_see_is_not_sent_and_not_copied():
    out = run("""
      const p = await open('whiteboard', {about: []}); p.one('[data-form-wish]').value = 'An\\u200b owl.'; p.page.press('[data-generation-copy-request]'); await tick();
      await p.press(); return [JSON.parse(copied[0]).prompt, log.find(entry => entry.method === 'POST').body.prompt];
    """)
    assert ["An owl." in text and "\u200b" not in text for text in out] == [True, True]


def test_a_service_that_was_away_when_the_page_opened_is_asked_again():
    assert run("""
      const p = await open('document', {service: {can: false, detail: 'No answer from ai.example.'}, later: {can: true}}); await p.press(); return [p.says(), entries().length];
    """, WRITER) == ["The document is ready. It is saved in this browser.", 1]


def test_a_job_goes_on_after_the_page_was_closed_and_its_key_is_forgotten():
    out = run("""
      const p = await open('audio'); await p.press(); const began = {says: p.says(), shown: p.shown(), buttons: p.buttons(), job: entries()[0].draft.job};
      await p.pass(2000); const stage = p.shown()[1]; p.close(); const before = log.length; await p.pass(60000); const quiet = log.length === before;
      ready = true; const q = await open('audio'); const resumed = q.shown(); await q.pass(2000); const [row] = entries();
      return {began, stage, quiet, resumed, says: q.says(), shown: q.shown(), player: q.view.children[0].tagName, buttons: q.buttons(), state: row.state, size: row.file.size, disk: JSON.stringify(row).includes('key-'), posts: log.filter(r => r.method === 'POST').length};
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
      const p = await open('audio'); await p.press(); const says = p.says(); p.about('topic', 't2'); await p.press(); service = speak;
      p.about('topic', 't1'); await p.press(); p.about('topic', 't2'); await p.press(); await p.press(); again(p)[1].click(); await tick();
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
      reason = 'stop'; q.set('format', 'rst'); await q.press();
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
      p.part('cancel').focus(); await p.click('cancel');
      return {during, after: [p.shown(), p.says(), p.heard.beforeunload.length], focus: p.at('[data-generation-submit]'),
        sent: log.map(r => r.url.slice(AI.length)), token: log[0].body.cancel_token === log[1].body.cancel_token};
    """)
    # A second press while it is being made sends nothing, and leaving the page is asked about.
    assert out == {"during": [["Step size", "Working"], ["cancel"], 1, 0], "after": [None, "It was cancelled. The form is unchanged.", 0], "focus": True,
                   "sent": ["/v1/image", "/v1/artifacts/provider-output/cancel"], "token": True}


def test_every_picture_has_a_name_of_its_own_and_only_a_picture_is_taken():
    out = run("""
      let type = 'image/png'; service = async () => reply(new Uint8Array(9), 200, type);
      const p = await open('whiteboard', {service: {state: 'test'}}); await p.press(); await p.press(); again(p)[1].click(); await tick();
      const [one, two] = log.map(r => r.body), rows = entries(); type = 'image/svg+xml'; p.about('topic', 't2'); await p.press(); const refused = [p.says(), entries().length];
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
      return {{stage, shown: p.shown()[1], buttons: p.buttons(), href: p.part('link').getAttribute('href'), meta: p.part('meta').textContent}};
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
      const p = await open('whiteboard', {search: '?from=whiteboard&id=w1', about: []}), note = p.part('variant'); delete store_['learn-form:v1:site'];
      const q = await open('whiteboard', {search: '?from=audio&id=w1', about: []});
      const film_ = await open('video', {search: '?from=video&id=w1', about: []}); await film_.press();
      return [note.hidden, note.textContent, note.querySelector('a').href, p.context.singleId('topic'), q.context.singleId('topic'), log[0].body.derived_from_video_id];
    """, FILM)
    assert out == [False, "A new version of Old board.", "../old/index.html", "t1", "", "w1"]


def test_pasted_text_and_titles_of_any_language_work():
    out = run("""
      const p = await open('document', {about: ['text', 'From a PDF\\u000c\\u0002 with\\n\\ntwo parts']}); await p.press();
      p.set('title', 'Adım büyüklüğü — 学习率 🙂'); await p.press(); await p.click('download'); p.set('title', '🙂'); await p.press(); await p.click('download');
      return {prompt: log[0].body.prompt.slice(0, 37), title: log[0].body.title, files, id: entries()[2].id};
    """, WRITER)
    assert out["prompt"] == "Prompt: From a PDF   with\n\ntwo parts\n"
    assert out["title"] == "From a PDF with two parts"
    assert out["files"] == ["adım-büyüklüğü-学习率.md", f"{out['id']}.md"]


def test_a_form_of_an_earlier_version_comes_back_once():
    """Until December 2026 each kind had a form of its own. It is offered. A choice that is gone keeps the default."""
    out = run(f"""
      const NAME = 'learn-document:v2:site:draft', old = {{format: 'pdf', structure: 'outline', include_glossary: 'yes', document_title: 'Mine', lenses: {{audiences: ['expert', 'gone'], purposes: [], skills: ['gaps'], roles: []}}, context: {{active: 'topic', topic_ids: ['t2']}}}};
      store_[NAME] = JSON.stringify({{version: 1, saved_at: '2024-12-20T12:00:00.000Z', state: {{...old, instructions: {json.dumps(KINDS["document"]["standard"] + " In short.")}}}}});
      const p = await open('document', {{about: []}}), offered = [p.get('wish'), p.page.words('[data-form-left]')]; p.page.press('[data-form-open]');
      const first = [p.get('format'), p.get('structure'), p.get('include_glossary'), p.get('title'), p.get('wish'), p.get('standard'), p.context.singleId('topic'), p.line('whom')];
      p.set('wish', 'Longer.'); p.close(); const q = await open('document', {{about: [], again: 'reload'}}); return {{offered, first, later: [q.get('wish'), q.page.words('[data-form-left]')], gone: !(NAME in store_)}};
    """)
    assert out["first"] == ["markdown", "outline", False, "Mine", "In short.", True, "t2", "Expert · Understand · Say what is not known · no role"]
    assert out["offered"] == ["", "You saved a form here on December 20, 2024. Open Delete"]
    assert out["later"] == ["Longer.", None]
    assert out["gone"]


@pytest.mark.parametrize("damaged", ["{", "[]", "null", '{"state": 7}', '{"state": {"instructions": 5, "lenses": "all", "context": []}}'])
def test_a_damaged_form_of_an_earlier_version_leaves_an_empty_one(damaged):
    assert run(f"""
      store_['learn-audio:v2:site:draft'] = {json.dumps(damaged)}; const p = await open('audio', {{about: []}}), open_ = p.page.words('[data-form-open]'); if (open_) p.page.press('[data-form-open]'); return [p.get('pacing'), p.get('title') ?? '', p.context.chosen().length, p.busy()];
    """.replace("p.get('title') ?? ''", "''")) == ["auto", "", 0, False]


def test_a_result_of_an_earlier_version_can_be_made_again():
    """A result keeps the settings that made it, as the page of that time wrote them."""
    out = run(f"""
      const p = await open('document'); await p.press(); const [row] = entries();
      row.draft.settings = {{format: 'text', structure: 'reference', include_glossary: true, document_title: 'Old', instructions: {json.dumps(KINDS["document"]["standard"])}, lenses: {{audiences: ['student'], purposes: ['teach'], skills: [], roles: []}}, context: {{active: 'source', source_ids: ['s1']}}}};
      p.close(); const q = await open('document', {{about: []}}); q.set('format', 'rst'); q.set('wish', 'Mine'); await q.click('reuse');
      const seen = [q.get('format'), q.get('structure'), q.get('include_glossary'), q.get('title'), q.get('wish'), q.get('standard'), q.line('about'), q.line('whom'), q.says()];
      // What stood in the form before is not lost.
      q.page.press('[data-form-open]'); return [...seen, q.get('format'), q.get('wish')];
    """, WRITER)
    assert out == ["text", "reference", True, "Old", "", True, "A paper", "Student · Teach · no task · no role", "The form holds the settings of “Step size” again.", "rst", "Mine"]


def test_two_tabs_show_one_job_and_a_card_keeps_its_place_while_it_changes():
    out = run("""
      const p = await open('audio'), q = await open('audio'); await p.press(); const seen = [q.list().length, q.shown()];
      const [card] = q.cards(); await q.pass(2000); const same = q.cards()[0] === card, words = card.textContent;
      ready = true; await q.pass(5000); const player = q.view.children[0], end = q.shown(); p.about('topic', 't2'); await p.press();
      return {seen, same, stage: words.includes('Speaking · 40 %'), end, playing: q.view.children[0] === player, made: entries().length, posts: log.filter(r => r.method === 'POST').length};
    """, SPEAKER)
    assert out == {"seen": [1, None], "same": True, "stage": True, "end": ["Step size", "Only in this browser"], "playing": True, "made": 2, "posts": 2}
