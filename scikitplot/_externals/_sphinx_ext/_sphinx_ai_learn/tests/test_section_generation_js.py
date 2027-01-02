"""Writing a section with AI (``section-generation.js``), run in Node on the real templates.

``_page.js`` is the page, ``BROWSER`` the disk that all tabs share, and the AI service
a function of the test. How it looks and feels is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

from .._form import section_form
from .test_draft_store_js import BROWSER

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

SUBJECT = {
    "id": "topic-step", "kind": "topic", "title": "Step size", "summary": "How far a model moves.", "related": ["topic-loss", "topic-gone"],
    "sections": [
        {"id": "summary", "title": "Summary", "body": "The published text.", "citations": [], "instructions": "Be brief."},
        {"id": "pitfalls", "title": "Pitfalls", "body": "", "citations": [{"source_id": "source-book", "locator": ""}]},
        {"id": "video", "title": "Video", "body": "", "citations": []},
    ],
}
RECORDS = [{"id": "topic-loss", "title": "Loss", "summary": "What is made small.", "mark": "a" * 16}, {"id": "source-book", "title": "A Book", "summary": "On paper.", "url": "https://example.com/book"}]
CHAT = {"mode": "chat", "workflow_id": "learn.section-generation.v2", "skill": "topic-synthesis", "agent": "learning-section-agent"}
SPECS = [
    {"id": "summary", "title": "Summary", "description": "What it is.", "generation": CHAT},
    {"id": "pitfalls", "title": "Pitfalls", "description": "What goes wrong.", "generation": CHAT},
    {"id": "video", "title": "Video", "description": "A video.", "generation": {"mode": "none", "reason": "It has a studio."}},
]


def page(revision="r1", *, more=(), evidence=False, without=(), gaps=""):
    """The part of a topic page that holds its sections, written by the real templates.

    The record can have `more` sections. With `evidence` each part has the panel of its references.
    `gaps` is the text of a part that names what is missing, on a site with a form for open problems.
    """
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    listed = [{"id": spec["id"], "title": spec["title"], "anchor": spec["id"], "level": 2} for spec in SPECS]
    html = [env.get_template("learn/toc.html").render(learn_sections=listed, learn_subject=SUBJECT), '<div class="learn-page" data-learn-page>']
    parts = [(spec, content) for spec, content in zip(SPECS, SUBJECT["sections"]) if spec["id"] not in without]
    for spec, content in parts:
        body = content["body"]
        books = [{**citation, "title": "A Book", "url": "https://example.com/book"} for citation in content["citations"]] if evidence is True else []
        context = {"subject": SUBJECT, "spec": spec, "filled": bool(body), "byline": {}, "studio": {}, "source_creation_href": "#", "citations": books,
                   **({"problem_href": "../new.html?mode=topic&id=topic-step"} if gaps and spec["id"] == "summary" else {})}
        html += [f"<section><h2>{spec['title']}<a class=\"headerlink\" href=\"#x\">#</a></h2>",
                 env.get_template("learn/section-start.html").render(**context),
                 f'<div class="learn-section-content" id="content-{SUBJECT["id"]}-{spec["id"]}"><div class="learn-prose">{gaps if gaps and spec["id"] == "summary" else f"<p>{body}</p>" if body else ""}</div>'
                 + ("" if body else '<p class="learn-empty">Nobody wrote it yet.</p>') + "</div>",
                 env.get_template("learn/section-end.html").render(**context), "</section>"]
    payload = {"site_id": "site", "revision": revision, "subject": {**SUBJECT, "sections": [*(SUBJECT["sections"] if evidence == "part" else (content for _, content in parts)), *more]}, "sections": SPECS, "records": RECORDS, "evidence_sources": RECORDS[1:]}
    html += ['<p class="learn-message"></p>', env.get_template("learn/page-data.html").render(payload=json.dumps(payload), has_desk=True, form=section_form()), "</div>"]
    return "".join(html)


HARNESS = r"""
const dir = process.argv[2], sent = [], asked = [], stored = {};
const scripts = ['readable', 'text', 'generation-ui', 'text-generation-ui', 'draft-store', 'publication-box', 'evidence-review', 'create-form', 'section-request', 'section-generation', 'topic', 'studio-status'].map(name => fs.readFileSync(`${dir}/${name}.js`, 'utf8'));
let calls = 0, number = 0;
const tick = async () => { for (let quiet = 0, i = 0; quiet < 5 && i < 80; i += 1) { await wait(4); quiet = disk.open || calls ? 0 : quiet + 1; } };
const reply = (body, status = 200) => new Response(JSON.stringify(body), {status, headers: {'Content-Type': 'application/json'}});
const answer = (text, reason = 'stop') => reply({id: 'answer-1', choices: [{message: {content: text}, finish_reason: reason}]});
// The AI service. A test changes what it answers.
let service = async () => answer(`Text ${number += 1}`);
const stopped = signal => new Promise((yes, no) => signal?.addEventListener('abort', () => no(new DOMException('Stopped', 'AbortError'))));
// What it says about publishing, asked without a body. Files that the page saves.
let where = () => { throw new TypeError('Failed to fetch'); };
const saved = [];
class Address extends URL { static createObjectURL(blob) { saved.push(blob); return 'blob:x'; } static revokeObjectURL() {} }
async function tab({revision = 'r1', confirm = () => true, service: there = true, model = 'lab/small'} = {}) {
  const page = new Page(pages[revision]), {document} = page, heard = {};
  // As in a browser, its own names are what is stored.
  const localStorage = new Proxy({getItem: k => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: k => { delete stored[k]; }}, {ownKeys: () => Object.keys(stored), getOwnPropertyDescriptor: (own, k) => ({enumerable: k in stored, configurable: true, value: stored[k]})});
  const window = {MutationObserver: page.MutationObserver,
    AI_ASSISTANT_MODEL_API: {getState: () => ({active: model && {id: model, model, label: 'Small'}}), listModels: () => [], onChange() {}},
    AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: () => there ? 'https://ai.example/v1/chat/completions' : ''},
    addEventListener(type, f) { (heard[type] ||= []).push(f); }, removeEventListener() {}, dispatchEvent() {},
    confirm: text => { asked.push(text); return confirm(text); }, setTimeout, clearTimeout, location: {href: 'https://site.example/topic.html'},
  };
  const ctx = {window, document, localStorage, navigator: {}, console, crypto: globalThis.crypto, location: window.location, Event: page.Event, CustomEvent: page.CustomEvent, MutationObserver: page.MutationObserver, HTMLImageElement: class {},
    URL: Address, Blob, Response, AbortController, DOMException, TextDecoder, TextEncoder, Promise, TypeError, Date: Clock, BroadcastChannel, setTimeout, clearTimeout,
    indexedDB: {open: () => { const r = later(() => { r.result = database(); if (!disk.rows) r.onupgradeneeded(); return r.result; }); return r; }},
    fetch: async (url, init) => { if (!init.body) return where(); const body = JSON.parse(init.body); sent.push({url: String(url), body}); calls += 1; try { return await Promise.race([service(body, String(url)), stopped(init.signal)]); } finally { calls -= 1; } }};
  ctx.globalThis = ctx; vm.createContext(ctx); for (const code of scripts) vm.runInContext(code, ctx);
  await tick();
  const inside = (id, part) => `[data-section="${id}"] ${part}`;
  return {
    page, document,
    press: async (id, part) => { page.press(inside(id, part)); await tick(); },
    find: (id, part) => document.querySelector(inside(id, part)), count: selector => document.querySelectorAll(selector).length,
    shown: id => ({text: page.words(inside(id, '.learn-prose')), state: page.words(inside(id, '[data-state-label]')), button: document.querySelector(inside(id, '[data-generate]')).textContent}),
    says: (id, part = '[data-section-ai-status]') => page.words(inside(id, part)), message: () => page.words('.learn-message'), focus: () => document.activeElement,
    clipboard: list => { ctx.navigator.clipboard = {writeText: async words => { list.push(words); }}; },
    type: (id, part, value) => { document.querySelector(inside(id, part)).value = value; },
    // As in a browser: what a script tells the window is heard there.
    hears: () => { window.dispatchEvent = event => (heard[event.type] || []).forEach(act => act(event)); },
  };
}
const drafts = () => Object.values(disk.rows || {}).sort((a, b) => a.order - b.order);
const line = name => `[data-form-line="${name}"] > summary`, said = name => `${line(name)} [data-form-said]`, WISH = '[data-form-wish]', DEEP = '[data-form-setting="depth"][value="deep"]';
const RUN = '[data-section-ai-run]', OPEN = '[data-options]', GO = '[data-generate]', EDIT = '[data-edit]', SAVE = '[data-ai-edit] [type=submit]';
"""


CAPABILITY = {"contract": "learn.publication-capability.v2", "site_id": "s", "enabled": True, "mode": "github", "ready": True, "repository": "lab/owls", "draft_pull_requests": False}


GAPS = f"<ul><li><p>No <b>study</b> compares\n them &amp; why?</p></li><li><p>Outer</p><ul><li><p>Inner</p></li></ul></li><li><p>{'word ' * 119}a😀bcdef end</p></li></ul>"


def run(story):
    long = [{"id": f"part-{n}", "title": f"Part {n}", "body": "x" * 5000, "citations": []} for n in range(9)]
    pages = json.dumps({"r1": page(), "r2": page("r2"), "evidence": page(evidence=True), "long": page(more=long),
                        # The page of one part, and a topic whose author left the summary out.
                        "part": page(evidence="part", without=["summary"]), "bare": page(without=["summary"]),
                        "gaps": page(gaps=GAPS), "gap": page(gaps="<p>No study compares them.</p>")})
    code = (BROWSER + (HERE / "_page.js").read_text(encoding="utf-8") + f"const pages = {pages};" + HARNESS + "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_page_has_one_desk_and_a_section_gets_its_own_when_it_is_opened():
    out = run("""
      const t = await tab(), desks = () => t.count('[data-section-ai-panel]'), before = desks(); await t.press('summary', OPEN); const first = [desks(), t.says('summary', '[data-section-ai-title]'), t.document.activeElement === t.find('summary', WISH)];
      await t.press('pitfalls', OPEN); await t.press('pitfalls', '[data-section-ai-close]'); await t.press('pitfalls', OPEN);
      const ids = t.document.querySelectorAll('[id]').map(node => node.id), twice = ids.filter((id, i) => ids.indexOf(id) !== i);
      const missing = t.document.querySelectorAll('[aria-controls]').map(node => node.getAttribute('aria-controls')).filter(id => !ids.includes(id));
      return {before, first, after: desks(), twice, missing, hints: ['summary', 'pitfalls'].map(id => t.find(id, WISH).value),
        model: t.says('summary', said('model')), whom: t.says('summary', said('whom')), settings: t.says('summary', said('settings')), video: t.count('[data-section="video"] [data-generate]')};
    """)
    assert out == {"before": 0, "first": [1, "Generate Summary", True], "after": 2, "twice": [], "missing": [], "hints": ["Be brief.", ""],
                   "model": "Small", "whom": "General · Understand", "settings": "Some detail", "video": 0}


def test_one_press_makes_one_section_and_says_before_what_the_ai_gets():
    """The first part of a page and every other one: one press, one request, for this part alone."""
    out = run("""
      const t = await tab(), GETS = '[data-section-gets]', before = ['summary', 'pitfalls'].map(id => t.says(id, GETS)); await t.press('summary', GO);
      const made = [t.shown('summary'), t.shown('pitfalls').text, sent.length], page = sent[0].body.context.page_text, settings = t.find('summary', '[data-section-ai-settings]').hidden;
      await t.press('summary', GO); const twice = [sent.length, t.says('summary')];
      await t.press('summary', OPEN); t.find('summary', '[data-section-ai-parts]').checked = true; t.find('summary', '[data-section-ai-settings]').dispatchEvent(new t.page.Event('change'));
      const gets = t.says('summary', GETS); await t.press('summary', OPEN); await t.press('summary', GO); const folded = t.find('summary', '[data-section-ai-settings]').hidden;
      return {before, made, page, settings, twice, gets, folded, said: sent.map(row => /The other published sections/.test(row.body.context.page_text))};
    """)
    assert out["before"] == ["The AI gets: only this section · 1 linked record · the words “Be brief.” · for general readers, to understand · some detail · Small",
                             "The AI gets: only this section · 1 reference · 1 linked record · for general readers, to understand · some detail · Small"]
    assert out["made"] == [{"text": "Text 1", "state": "Your AI draft", "button": "Regenerate Now"}, "", 1]
    assert "Target section: Summary" in out["page"]
    assert (out["settings"], out["folded"]) == (True, True)
    # The same request again costs money again, so it is asked first.
    assert (out["twice"][0], out["twice"][1].partition(", on ")[0]) == (1, "You already made this with the same settings")
    # The other sections are read only when the reader says so. This one is the only section with a text.
    assert out["gets"] == out["before"][0]
    assert out["said"] == [False]


def test_the_line_counts_what_is_really_in_the_request():
    """The reader changes what the AI gets in three places, and the line follows each of them at once."""
    out = run("""
      const GETS = '[data-section-gets]', PARTS = '[data-section-ai-parts]', said = [], t = await tab({revision: 'evidence'}), look = page => said.push(page.says('pitfalls', GETS).split(' · for ')[0]);
      look(t); await t.press('pitfalls', '[data-verify]'); await t.press('pitfalls', '[data-evidence-clear-context]'); look(t); await t.press('pitfalls', GO); await t.press('pitfalls', '[data-evidence-select-all]'); look(t);
      await t.press('pitfalls', OPEN); await t.press('pitfalls', line('about')); await t.press('pitfalls', PARTS); look(t); await t.press('pitfalls', line('whom')); await t.press('pitfalls', '[data-form-audience="expert"]'); const readers = t.says('pitfalls', GETS); await t.press('pitfalls', RUN);
      // The desk of a draft has the settings that made it, so the tick is there already.
      const long = await tab({revision: 'long'}); await long.press('pitfalls', OPEN); look(long); await long.press('pitfalls', RUN);
      return {said, readers, sent: sent.map(({body: {context: {page_text: text}}}) => [/A Book/.test(text), /The published text/.test(text), text.length, /Related catalog records/.test(text)])};
    """)
    alone, linked = "The AI gets: only this section", "1 linked record"
    assert out["said"] == [f"{alone} · 1 reference · {linked}", f"{alone} · {linked}", f"{alone} · 1 reference · {linked}", f"The AI gets: this section · 1 other section · 1 reference · {linked}",
                           "The AI gets: this section · 8 other sections · 1 reference · the end is left out, because it is too long"]
    assert out["readers"].endswith(" · for general readers and experts, to understand · some detail · Small")
    assert [row[:2] for row in out["sent"]] == [[False, False], [True, True], [True, True]]
    assert out["sent"][2][2:] == [32000, False]


def test_the_other_sections_go_along_only_when_the_reader_wants_it():
    out = run("""
      const t = await tab(), PARTS = '[data-section-ai-parts]'; await t.press('pitfalls', OPEN); await t.press('pitfalls', RUN); t.find('pitfalls', PARTS).checked = true; await t.press('pitfalls', RUN);
      const later = await tab(); await later.press('pitfalls', OPEN);
      return {given: sent.map(row => /The other published sections[^]*## Summary\\nThe published text/.test(row.body.context.page_text)), kept: drafts().map(row => row.draft.provenance.read_parts ?? null), back: later.find('pitfalls', PARTS).checked};
    """)
    assert out == {"given": [False, True], "kept": [None, True], "back": True}


@pytest.mark.parametrize("model", ["lab/small", ""])
def test_without_a_service_the_reason_stands_beside_the_button_and_the_request_is_copied(model):
    out = run(f"const model = '{model}';" + """
      const t = await tab({service: false, model}), copied = []; t.clipboard(copied); const before = t.says('pitfalls', '[data-section-gets]'); await t.press('pitfalls', GO); const at = t.focus() === t.find('pitfalls', '[data-section-ai-copy]');
      const said = t.says('pitfalls'); await t.press('pitfalls', '[data-section-ai-copy]'); return {before, open: !t.find('pitfalls', '[data-section-ai-settings]').hidden, at, said, after: t.says('pitfalls'), sent: sent.length, asks: JSON.parse(copied[0]).user_message.includes('“Pitfalls”')};
    """)
    reason = "This site has no AI service. Copy the request, and use it with any AI."
    assert out == {"before": reason, "open": True, "at": True, "said": f"Nothing was sent. {reason}", "after": "Generation request copied. No network request was sent.", "sent": 0, "asks": True}


def test_without_a_model_the_settings_open_where_one_is_chosen():
    out = run("""
      const copy = async t => { const copied = []; t.clipboard(copied); await t.press('summary', '[data-section-ai-copy]'); return [copied.length, t.says('summary')]; };
      const t = await tab({model: ''}), told = t.says('summary', '[data-section-gets]'); await t.press('summary', GO); return [told.endsWith('no model is chosen yet'), t.says('summary'), t.focus() === t.find('summary', line('model')) && t.focus().parentElement.open, sent.length, await copy(t)];
    """)
    assert out == [True, "Nothing was sent. No model is chosen. Choose a model.", True, 0, [0, "Nothing was copied. No model is chosen. Choose a model."]]


def test_the_line_says_the_settings_of_the_draft_before_the_press():
    """The press uses them, so a line about the usual ones would be wrong."""
    out = run("""
      const t = await tab(); await t.press('pitfalls', OPEN); for (const part of ['[data-section-ai-parts]', '[data-form-audience="expert"]', '[data-form-audience="general"]', '[data-form-role="skeptic"]', DEEP]) t.find('pitfalls', part).click();
      t.type('pitfalls', WISH, 'Be kind.'); await t.press('pitfalls', RUN);
      const later = await tab(), before = later.says('pitfalls', '[data-section-gets]'), folded = later.find('pitfalls', '[data-section-ai-panel]').hidden; return {before, folded, body: sent[0].body};
    """)
    assert out["before"] == "The AI gets: this section · 1 other section · 1 reference · 1 linked record · the words “Be kind.” · for experts, to understand · much detail · roles: A guide, A critic · Small"
    assert out["folded"] is True
    assert "domain expert" in out["body"]["user_message"]


@pytest.mark.parametrize(("wish", "said"), [("Be brief.", "the words “Be brief.”"), ("x" * 80, f"the words “{'x' * 60}…”")])
def test_the_line_names_the_words_that_go_along(wish, said):
    out = run(f"""
      const t = await tab(), first = t.says('summary', '[data-section-gets]'); await t.press('summary', OPEN); const field = t.find('summary', WISH); field.value = '{wish}'; field.dispatchEvent(new t.page.Event('input', {{bubbles: true}})); await t.press('summary', '[data-section-ai-close]');
      const typed = t.says('summary', '[data-section-gets]'); field.value = ''; field.dispatchEvent(new t.page.Event('input', {{bubbles: true}})); return [first, typed, t.says('summary', '[data-section-gets]')];
    """)
    # The author of this page wrote words for the model too. They are sent, so they are named.
    assert "the words “Be brief.”" in out[0]
    assert said in out[1]
    assert "the words" not in out[2]


def test_the_line_names_the_notes_of_a_review():
    out = run("""
      const t = await tab({revision: 'evidence'}), line = () => t.says('pitfalls', '[data-section-gets]').includes('your review notes'), before = line();
      await t.press('pitfalls', '[data-verify]'); const note = t.find('pitfalls', '[data-evidence-note]'); note.value = 'Page 4 only.'; note.dispatchEvent(new t.page.Event('input', {bubbles: true})); note.dispatchEvent(new t.page.Event('change', {bubbles: true}));
      await t.press('pitfalls', '[data-evidence-save]'); const after = line(); await t.press('pitfalls', GO); return [before, after, sent[0].body.context.page_text.includes('Page 4 only.')];
    """)
    assert out == [False, True, True]


@pytest.mark.parametrize("how", [
    pytest.param("t.page.press(inside('[data-section-ai-cancel]')); go(); await tick();", id="stop"),
    pytest.param("go(); await tick(); await t.press('pitfalls', GO); t.document.querySelectorAll('.learn-drafts-again button')[1].focus(); t.focus().click(); await tick();", id="another-version"),
])
def test_the_keyboard_is_at_the_button_again_when_the_settings_are_folded(how):
    """The button that was pressed goes away, and the one in the folded settings cannot take the keyboard."""
    out = run(f"""
      let go; const held = new Promise(done => {{ go = done; }}), inside = part => '[data-section="pitfalls"] ' + part; service = async () => {{ await held; return answer('A text'); }};
      const t = await tab(); t.page.press(inside(GO)); await wait(60); {how} return [t.focus() === t.find('pitfalls', GO), t.says('pitfalls'), sent.length];
    """)
    assert out == ([True, "Generation cancelled. No draft was changed.", 1] if "cancel" in how else [True, "AI draft ready for review. Edit or regenerate it; published catalog text is unchanged.", 2])


def test_another_setting_ends_the_question_about_the_same_ones():
    out = run("""
      const t = await tab(), box = () => t.find('summary', '.learn-drafts-again'), says = () => t.says('summary'); await t.press('summary', OPEN); await t.press('summary', RUN); await t.press('summary', RUN);
      const asked = [box().hidden, says().startsWith('You already made this with the same settings, on '), box().querySelectorAll('button').map(node => node.textContent)];
      const settings = t.find('summary', '[data-section-ai-settings]'); settings.dispatchEvent(new t.page.Event('change', {bubbles: true})); const changed = [box().hidden, says(), sent.length];
      await t.press('summary', RUN); box().querySelectorAll('button')[0].click(); await tick(); return {asked, changed, shown: [box().hidden, says(), sent.length, t.focus() === t.find('summary', '.learn-prose')]};
    """)
    assert out["asked"] == [False, True, ["Show it", "Make another version"]]
    assert out["changed"] == [True, "Ready: one request. Press “Regenerate Now”. Nothing is published.", 1]
    # The button is gone, so the keyboard goes on at the text.
    assert out["shown"] == [True, "Nothing was sent.", 1, True]


def test_the_question_of_a_section_ends_with_its_draft():
    out = run("""
      const t = await tab(), box = () => t.find('summary', '.learn-drafts-again'); await t.press('summary', OPEN); await t.press('summary', RUN); await t.press('summary', RUN); const other = await tab(), [row] = drafts();
      const asked = box().hidden, click = Object.assign(new t.page.Event('click', {bubbles: true}), {detail: 2}); box().querySelectorAll('button')[1].dispatchEvent(click); await tick();
      const twice = [box().hidden, sent.length]; await other.press('summary', '[data-discard-ai]'); return {asked, twice, gone: [box().hidden, t.says('summary'), sent.length]};
    """)
    assert out == {"asked": False, "twice": [False, 1], "gone": [True, "Ready: one request. Press “Generate Now”. Nothing is published.", 1]}


def test_a_section_says_that_the_models_are_paused_once_it_has_heard_of_it():
    """Reading a page asks nobody, so the first press finds out. The next one asks before it sends, and goes on when the pause is over."""
    out = run("""
      let paused = true; const t = await tab(), gets = () => t.says('summary', '[data-section-gets]'), modalities = [{modality: 'text', state: 'live', backends: [{id: 'lab/small', execution: 'live'}]}];
      where = () => reply({capabilities: {generation_catalog: {contract: 'scikitplot-generation-catalog-v1', modalities}, spend_guard: {access: {state: paused ? 'standby' : 'open'}}}}); t.hears();
      const write = service; service = async (...given) => paused ? reply({detail: 'Paused.'}, 503) : write(...given); const before = gets(); await t.press('summary', GO); const told = [t.says('summary'), gets(), t.says('pitfalls', '[data-section-gets]') === gets(), sent.length];
      await t.press('summary', GO); const again = [t.says('summary'), sent.length]; paused = false; await t.press('summary', GO); return {before: before.startsWith('The AI gets:'), told, again, later: [t.says('summary').startsWith('AI draft ready'), gets().startsWith('The AI gets:'), sent.length]};
    """)
    pause = "The owner of this site has paused the AI models for now."
    assert out["before"] is True
    assert out["told"] == [f"{pause} You can copy the request.", f"{pause} You can copy the request under Options.", True, 1]
    assert out["again"] == [f"{pause} Nothing was sent. You can copy the request.", 1]
    assert out["later"] == [True, True, 2]


def test_each_gap_leads_to_the_form_of_an_open_problem_with_its_words():
    """The words stand behind the "#", so no server gets them. A draft of the reader has gaps, too, and nothing stands there twice."""
    out = run("""
      const links = t => t.find('summary', '.learn-prose').querySelectorAll('[data-make-problem]').map(node => [node.parentNode.textContent.replace(/\\s+/g, ' '), node.getAttribute('href')]);
      const t = await tab({revision: 'gaps'}), first = links(t); service = async () => answer('- Mine.\\n- Yours.'); await t.press('summary', GO); const draft = links(t); await t.press('summary', '[data-discard-ai]'); const back = links(t);
      const one = links(await tab({revision: 'gap'})), none = links(await tab()); return {first, draft: draft.map(row => row[1]), same: JSON.stringify(back) === JSON.stringify(first), one, none};
    """)
    base, name = "../new.html?mode=topic&id=topic-step#idea=", " Make it an open problem"
    assert out["first"][0] == ["No study compares them & why?" + name, base + "No%20study%20compares%20them%20%26%20why%3F"]
    assert out["first"][1] == ["Inner" + name, base + "Inner"]
    # The form takes 600 characters, and half a letter is none.
    long = unquote(out["first"][2][1][len(base):])
    assert (len(out["first"]), long[:595]) == (3, "word " * 119)
    assert len(long.encode("utf-16-le")) // 2 <= 600
    assert long.endswith("…")
    assert out["draft"] == [base + "Mine.", base + "Yours."]
    assert out["same"] is True
    assert out["one"] == [["No study compares them." + name, base + "No%20study%20compares%20them."]]
    assert out["none"] == []


def test_drafts_of_the_old_overview_come_into_the_first_section_once():
    """Until 2026-12 the page had an overview of its own, which was published into this section, too."""
    old = {"contract": "learn.page-overview-draft.v1", "body": "An old overview.", "model": "lab/old", "generated_at": "2026-12-01T10:00:00Z", "base_revision": "r1", "guidance": "In short.", "depth": "deep",
           "profile": {"audiences": ["expert"], "purposes": ["teach"], "skills": ["explain"], "roles": ["explainer"]}, "contexts": ["summary", "sections"], "source_ids": [], "context_ids": ["topic-step"], "context_marks": {}}
    out = run(f"""
      const row = {{contract: 'learn.local-draft.v1', scope: 'site:topic-step:overview', title: 'Overview', request: 'x', base_revision: 'r1', version: 1, message: ''}}, old = {json.dumps(old)};
      stored['learn-ai-overview:v1:site:topic-step:r0'] = JSON.stringify({{...old, body: 'A much older one.'}});
      const first = await tab(); disk.rows.one = {{...row, id: 'one', order: 1, state: 'sent', message: 'Queued.', model: 'lab/old', created_at: '2026-12-01T10:00:00Z', draft: old}};
      const t = await tab(), rows = () => drafts().map(row => [row.scope, row.state, row.message, row.draft.body, row.draft.provenance?.depth, row.draft.provenance?.read_parts ?? null]);
      const once = rows(); await tab(); return {{once, again: rows().length, shown: t.shown('summary').text, others: t.shown('pitfalls').text, key: Object.keys(stored)}};
    """)
    assert sorted(out["once"], key=lambda row: row[3]) == [
        ["site:topic-step:section:summary", "draft", "", "A much older one.", "deep", True],
        ["site:topic-step:section:summary", "sent", "Queued.", "An old overview.", "deep", True]]
    assert out["again"] == 2
    assert out["shown"] in ("An old overview.", "A much older one.")
    assert out["others"] == ""
    assert "learn-ai-overview" not in str(out["key"])


OLD_ROW = """{contract: 'learn.local-draft.v1', scope: 'site:topic-step:overview', id: 'one', order: 1, state: 'draft', title: 'Overview', request: 'x', base_revision: 'r1', version: 1, message: '', model: 'lab/old',
        created_at: '2026-12-01T10:00:00Z', draft: {contract: 'learn.page-overview-draft.v1', body: 'An **old** overview.', model: 'lab/old', generated_at: '2026-12-01T10:00:00Z', base_revision: 'r1', guidance: '', depth: 'deep', profile: {}, contexts: []}}"""


def test_a_draft_of_the_old_overview_waits_for_its_own_part():
    """The page of one part is opened first. Its text is not the overview."""
    out = run(f"await tab(); disk.rows.one = {OLD_ROW};" + """
      const part = await tab({revision: 'part'}), there = [part.shown('pitfalls').text, part.count('.learn-old-overview'), drafts().map(row => row.scope)]; const whole = await tab(); return [there, whole.shown('summary').text, whole.shown('pitfalls').text];
    """)
    assert out == [["", 0, ["site:topic-step:overview"]], "An old overview.", ""]


def test_an_old_overview_without_a_part_is_shown_beside_the_others():
    out = run(f"await tab(); disk.rows.one = {OLD_ROW};" + """
      const t = await tab({revision: 'bare'}), words = () => t.page.words('.learn-old-overview'), before = [t.shown('pitfalls').text, words()]; t.document.querySelector('.learn-old-overview').open = true; before.push(words()); t.document.querySelector('.learn-old-overview button').click(); await tick(); return {before, after: t.count('.learn-old-overview'), left: drafts().length, asked};
    """)
    assert out["before"][0] == ""
    assert "You made an overview here before." in out["before"][1]
    assert "An old overview." in out["before"][2]
    assert (out["after"], out["left"], len(out["asked"])) == (0, 0, 1)


def test_a_draft_stands_in_the_place_of_the_published_text_until_it_is_deleted():
    out = run("""
      const buttons = page => ['[data-edit]', '[data-discard-ai]'].map(part => page.find('summary', part).hidden);
      const t = await tab(), published = t.shown('summary'), none = buttons(t); await t.press('summary', OPEN); t.type('summary', WISH, 'Use a story.'); t.find('summary', DEEP).click();
      t.find('summary', '[data-form-audience="expert"]').click(); await t.press('summary', RUN); const made = t.shown('summary'), says = t.says('summary');
      const later = await tab(), again = later.shown('summary'), desks = later.count('[data-section-ai-panel]'); await later.press('summary', OPEN);
      const form = [later.says('summary'), later.find('summary', WISH).value, later.find('summary', DEEP).checked, later.says('summary', said('whom'))];
      const told = later.says('summary', '[data-review]'), both = buttons(later); await later.press('summary', '[data-discard-ai]'); const row = sent[0].body;
      return {published, made, says, again, desks, form, told, buttons: [none, both, buttons(later)], gone: [later.shown('summary'), t.shown('summary'), drafts().length, later.document.activeElement === later.find('summary', GO), later.says('summary', '[data-review]')],
        request: [row.model, row.max_tokens, /Use a story/.test(row.user_message), /expert/.test(row.user_message), /The published text/.test(row.context.page_text)]};
    """)
    assert out["published"] == {"text": "The published text.", "state": "Published", "button": "Generate Now"}
    assert out["made"] == out["again"] == {"text": "Text 1", "state": "Your AI draft", "button": "Regenerate Now"}
    assert out["says"] == "AI draft ready for review. Edit or regenerate it; published catalog text is unchanged."
    # The draft is there after a reload. So are the settings that made it, folded, because the next press uses them.
    assert out["desks"] == 1
    assert out["form"] == ["One draft of this section is in this browser.", "Use a story.", True, "General, Expert · Understand"]
    assert out["told"].startswith("lab/small · ")
    assert out["told"].endswith(" · Only in this browser. The published text is unchanged.")
    # A draft can be edited and deleted, a published text can not.
    assert out["buttons"] == [[True, True], [False, False], [True, True]]
    # The keyboard is on the button that makes the next one.
    assert out["gone"] == [out["published"], out["published"], 0, True, "No references attached · evidence review not applicable."]
    assert out["request"] == ["lab/small", 2400, True, True, True]


def test_the_text_of_a_part_can_be_hidden_and_a_draft_or_a_link_shows_it():
    out = run("""
      const HIDE = '[data-collapse]', open = id => [t.find(id, '.learn-section-content').hidden, t.says(id, HIDE), t.find(id, HIDE).getAttribute('aria-expanded')];
      const t = await tab(), start = open('summary'); await t.press('summary', HIDE); const hidden = open('summary'); await t.press('video', HIDE); const video = open('video');
      await t.press('summary', OPEN); await t.press('summary', RUN); const made = open('summary'); await t.press('summary', HIDE); await t.press('summary', HIDE); return {start, hidden, video, made, again: open('summary')};
    """)
    shown, hidden = [False, "Hide content", "true"], [True, "Show content", "false"]
    assert out == {"start": shown, "hidden": hidden, "video": hidden, "made": shown, "again": shown}


def test_a_draft_of_a_part_that_nobody_published_is_shown_again_after_a_new_build():
    out = run("""
      const t = await tab(), before = t.shown('pitfalls'); await t.press('pitfalls', OPEN); await t.press('pitfalls', RUN); const later = await tab({revision: 'r2'});
      const shown = later.shown('pitfalls'), told = later.says('pitfalls', '[data-review]'), empty = later.find('pitfalls', '.learn-empty').hidden; await later.press('pitfalls', '[data-discard-ai]');
      return {before, shown, told, empty, asked, message: later.message(), after: later.shown('pitfalls'), again: later.find('pitfalls', '.learn-empty').hidden};
    """)
    assert out["before"] == out["after"] == {"text": "", "state": "AI draft not generated", "button": "Generate Now"}
    assert out["shown"] == {"text": "Text 1", "state": "Your AI draft", "button": "Regenerate Now"}
    assert out["told"].endswith("Only in this browser. Nothing is published here yet.")
    assert [out["empty"], out["again"]] == [True, False]
    # Nothing was published, so no word promises that it comes back.
    assert out["asked"] == ["Delete this AI draft from this browser? It cannot be brought back."]
    assert out["message"] == "AI draft deleted. Nothing is published here yet."


def test_two_sections_can_be_written_at_the_same_time():
    out = run("""
      const waiting = {}; service = body => new Promise(done => { waiting[/section “(\\w+)”/.exec(body.user_message)[1]] = done; });
      const t = await tab(); await t.press('summary', OPEN); await t.press('pitfalls', OPEN); t.page.press('[data-section="summary"] ' + RUN); t.page.press('[data-section="pitfalls"] ' + RUN); await wait(30);
      const busy = ['summary', 'pitfalls'].map(id => t.find(id, RUN).disabled); waiting.Pitfalls(answer('About pitfalls')); waiting.Summary(answer('A summary')); await tick();
      return {busy, summary: t.shown('summary').text, pitfalls: t.shown('pitfalls').text, empty: t.page.words('[data-section="pitfalls"] .learn-empty')};
    """)
    assert out == {"busy": [True, True], "summary": "A summary", "pitfalls": "About pitfalls", "empty": None}


def test_an_edit_is_kept_and_nothing_closes_it_by_accident():
    out = run("""
      const t = await tab(); await t.press('summary', OPEN); await t.press('summary', RUN); await t.press('summary', EDIT); t.type('summary', '[name=body]', 'My own words'); t.type('summary', '[name=title]', 'In short');
      await t.press('summary', OPEN); const stays = [t.message(), t.find('summary', '[data-ai-edit]').hidden, t.find('summary', '[name=body]').value]; await t.press('summary', SAVE);
      const heading = [t.page.words('section h2'), t.page.words('[data-toc-section=summary] bdi')], later = await tab(); return {stays, heading, shown: later.shown('summary'), entries: drafts().length};
    """)
    assert out["stays"] == ["Save or cancel your edit first.", False, "My own words"]
    assert out["heading"] == ["In short #", "In short"]
    assert out["shown"] == {"text": "My own words", "state": "Your edited AI draft", "button": "Regenerate Now"}
    assert out["entries"] == 1


def test_an_edit_does_not_overwrite_the_one_of_another_tab():
    out = run("""
      const t = await tab(); await t.press('summary', OPEN); await t.press('summary', RUN); const other = await tab(); await t.press('summary', EDIT); await other.press('summary', EDIT);
      other.type('summary', '[name=body]', 'Theirs'); await other.press('summary', SAVE); t.type('summary', '[name=body]', 'Mine'); await t.press('summary', SAVE);
      return {says: t.message(), kept: drafts().map(row => row.draft.body)};
    """)
    assert out == {"says": "The draft was changed or deleted in another tab. Your text is saved as a draft of its own.", "kept": ["Theirs", "Mine"]}


def test_a_draft_for_an_earlier_build_is_offered_and_not_put_over_the_text():
    out = run("""
      const t = await tab(); await t.press('summary', OPEN); await t.press('summary', RUN); const later = await tab({revision: 'r2'}), shown = later.shown('summary'), menu = later.find('summary', '.learn-drafts-shown select');
      const offer = later.says('summary', '.learn-drafts-shown'); menu.value = drafts()[0].id; menu.dispatchEvent(new later.page.Event('change')); return {shown: shown.text, offer, chosen: later.shown('summary').text};
    """)
    assert out["shown"] == "The published text."
    assert "Published text" in out["offer"]
    assert "made for an earlier build" in out["offer"]
    assert out["chosen"] == "Text 1"


def test_only_a_complete_draft_is_sent_for_review():
    out = run("""
      service = async (body, url) => url.endsWith('/learn') ? reply({contract: 'learn.publication-receipt.v1', status: 'queued', message: 'Queued.', repository: 'a/b'}, 202) : answer('Half a sent', 'length');
      const t = await tab(); await t.press('summary', OPEN); await t.press('summary', RUN); const cut = t.says('summary'); await t.press('summary', '[data-section-ai-publish]'); const kept = [t.says('summary'), sent.length];
      await t.press('summary', EDIT); t.type('summary', '[name=body]', 'A whole sentence.'); await t.press('summary', SAVE); await t.press('summary', '[data-section-ai-publish]');
      const last = sent[sent.length - 1].body; return {cut, kept, last: [last.contract, last.subject_id, last.section_id, last.draft?.body, last.base_revision, last.contributor], asked: asked.length};
    """)
    assert "its end is missing" in out["cut"]
    assert out["kept"][0].startswith("This draft is not sent")
    assert out["kept"][1] == 1
    assert out["last"] == ["learn.publication-request.v1", "topic-step", "summary", "A whole sentence.", "r1", {"display_name": "Anonymous"}]
    assert out["asked"] == 1


def test_the_author_sees_what_becomes_public_and_only_that_is_sent():
    out = run("""
      service = async body => body.action === 'publish' ? reply({contract: 'learn.publication-receipt.v1', status: 'queued', message: 'Queued.', repository: 'a/b'}, 202) : answer(`Text ${number += 1}`);
      const t = await tab(), BOX = '[data-publication-box]', TICK = '[data-publication-instruction] input', box = () => t.find('pitfalls', BOX), tick = () => t.find('pitfalls', TICK), asks = () => t.find('pitfalls', '[data-publication-instruction]');
      const send = async () => { await t.press('pitfalls', '[data-section-ai-publish]'); return sent[sent.length - 1].body.draft; };
      await t.press('pitfalls', OPEN); const before = box().hidden;
      await t.press('pitfalls', RUN); const plain = [box().hidden, asks().hidden, t.says('pitfalls', '[data-publication-recipe]')], given = sent[0].body.context.page_text, first = await send(), later = [t.find('pitfalls', '[data-publication-instruction-late]').hidden];
      t.type('pitfalls', WISH, 'For my son Ada.'); await t.press('pitfalls', RUN); const quote = t.says('pitfalls', '[data-publication-instruction-text]'), ticked = tick().checked; later.push(t.find('pitfalls', '[data-publication-instruction-late]').hidden); const silent = await send(); later.push(t.find('pitfalls', '[data-publication-instruction-late]').hidden);
      tick().checked = true; const open = await send(), stays = tick().checked;
      await t.press('pitfalls', EDIT); t.type('pitfalls', '[name=instructions]', 'For Ada, who is ill.'); await t.press('pitfalls', SAVE);
      return {before, plain, given, first, quote, ticked, silent, open, stays, later, asked, described: [tick().getAttribute('aria-describedby'), t.find('pitfalls', '[data-publication-instruction-text]').id], edited: [tick().checked, t.says('pitfalls', '[data-publication-recipe]')], kept: drafts().map(row => row.draft.instructions)};
    """)
    assert out["before"] is True
    hidden, no_question, rows = out["plain"]
    assert (hidden, no_question) == (False, True)
    assert rows.startswith("Model lab/small, 20")
    assert rows.endswith("Made from Step size · A Book · Loss Written for General readers, to understand · some detail Skills and roles explain · explainer")
    # A draft names each record that the model was given, and no other.
    assert out["first"]["provenance"]["context_ids"] == ["topic-step", "source-book", "topic-loss"]
    assert out["first"]["provenance"]["context_marks"] == {"topic-loss": "a" * 16}
    assert all(row["title"] in out["given"] for row in RECORDS)
    # The words for the model stay in this browser until their author ticks the box.
    assert out["quote"] == "For my son Ada."
    assert out["ticked"] is False
    assert "Ada" not in json.dumps([out["first"], out["silent"]])
    assert "instructions" not in out["silent"]
    assert out["open"]["provenance"]["public_instruction"] == "For my son Ada."
    assert out["kept"] == ["", "For Ada, who is ill."]
    # A yes is for these words, and not for the next ones. Another instruction does not change who wrote the text.
    assert out["stays"] is True
    assert out["edited"][0] is False
    assert "edited by you" not in out["edited"][1]
    assert out["open"]["body"] == "Text 2"
    # A published text keeps its first recipe. Who sent it already is told so before the next press.
    assert out["later"] == [False, True, False]
    assert ["Your instruction goes along." in text for text in out["asked"]] == [False, False, True]
    assert out["described"][0] == out["described"][1] != ""


def test_the_box_shows_each_public_fact_and_nothing_else_goes_along():
    """The box is made from the draft as it leaves the browser."""
    out = run("""
      const t = await tab(); await t.press('pitfalls', OPEN); await t.press('pitfalls', RUN);
      const row = drafts()[0]; row.draft.provenance = {...row.draft.provenance, model: '/home/ada/models/small-7b.gguf', request_id: 'call-1', own_notes: true, aside: 'Here is it.'};
      const later = await tab(); await later.press('pitfalls', OPEN); await later.press('pitfalls', '[data-publication-save]');
      return [later.says('pitfalls', '[data-publication-recipe]'), JSON.parse(await saved[0].text()).draft.provenance, drafts()[0].draft.provenance.model];
    """)
    box, facts, kept = out
    assert facts["model"] == "small-7b.gguf"
    assert "Model small-7b.gguf, 20" in box
    assert "ada" not in json.dumps(facts)
    assert "request_id" not in facts
    assert "aside" not in facts
    assert kept == "/home/ada/models/small-7b.gguf"
    assert facts["own_notes"] is True
    assert "your own notes, which are not published" in box


def test_a_draft_of_an_earlier_build_goes_out_with_its_own_build():
    out = run("""
      service = async body => body.action === 'publish' ? reply({contract: 'learn.publication-receipt.v1', status: 'queued', message: 'Queued.', repository: 'a/b'}, 202) : answer('A text.');
      const t = await tab(); await t.press('summary', OPEN); await t.press('summary', RUN);
      const later = await tab({revision: 'r2'}), menu = later.find('summary', '.learn-drafts-shown select');
      menu.value = drafts()[0].id; menu.dispatchEvent(new later.page.Event('change')); await tick(); await later.press('summary', OPEN);
      await later.press('summary', '[data-publication-save]'); await later.press('summary', '[data-section-ai-publish]');
      return [JSON.parse(await saved[0].text()), sent[sent.length - 1].body].map(whole => [whole.base_revision, whole.draft.provenance.base_revision]);
    """)
    assert out == [["r1", "r1"], ["r1", "r1"]]


# Each case has a name of its own: pytest 8 would take the whole text for it, and Linux starts no program with that in its environment.
@pytest.mark.parametrize(("text", "most", "saved", "sent", "says"), [
    pytest.param("Short.", 49152, 1, 1, "Queued.", id="short"),
    pytest.param("\u4e2d" * 17000, 49152, 1, 0, "too large for the service of this site", id="too-large-for-the-service"),
    pytest.param("\u4e2d" * 17000, 0, 1, 1, "Queued.", id="the-service-names-no-limit"),
    pytest.param("\u4e2d" * 25000, 49152, 0, 0, "too large to be published. Shorten it first.", id="too-large-for-both"),
    pytest.param("Use hf_" + "Ab3" * 9 + " here.", 49152, 0, 0, "looks like it holds a Hugging Face token", id="a-key"),
    pytest.param("Use hf\\_" + "Ab3" * 9 + " here.", 49152, 0, 0, "looks like it holds a Hugging Face token", id="a-key-in-markdown"),
])
def test_what_cannot_go_out_is_said_below_the_button_before_it_leaves(text, most, saved, sent, says):
    out = run(f"""
      where = () => reply({{...{json.dumps(CAPABILITY)}, max_request_bytes: {most}}});
      service = async body => body.action ? reply({{contract: 'learn.publication-receipt.v1', status: 'queued', message: 'Queued.', repository: 'a/b'}}, 202) : answer({json.dumps(text)});
      const t = await tab(), STATUS = '[data-section-ai-publication-status]'; await t.press('pitfalls', OPEN); await t.press('pitfalls', RUN); await tick();
      let shown = 0; t.find('pitfalls', STATUS).scrollIntoView = way => {{ shown += way.block === 'nearest'; }};
      await t.press('pitfalls', '[data-publication-save]'); const file = t.says('pitfalls', STATUS); await t.press('pitfalls', '[data-section-ai-publish]');
      return [saved.length, sent.filter(row => row.body.action).length, file, t.says('pitfalls', STATUS), shown];
    """)
    assert out[:2] == [saved, sent]
    assert out[2].startswith("Saved as step-size-pitfalls.json") if saved else says in out[2]
    assert says in out[3]
    # On a phone the line can stand below the window. It comes into sight at the press, and not when the answer comes much later.
    assert out[4] == 2


def test_a_name_from_a_table_loses_its_tab_and_a_long_one_is_refused_in_words():
    out = run("""
      const t = await tab(), STATUS = '[data-section-ai-publication-status]'; await t.press('pitfalls', OPEN); await t.press('pitfalls', RUN);
      t.type('pitfalls', '[data-publication-credit]', 'Ada\\tLovelace\\n'); await t.press('pitfalls', '[data-publication-save]'); const name = JSON.parse(await saved[0].text()).contributor;
      t.type('pitfalls', '[data-publication-credit]', 'A'.repeat(81)); await t.press('pitfalls', '[data-publication-save]'); const file = t.says('pitfalls', STATUS);
      await t.press('pitfalls', '[data-section-ai-publish]'); const online = t.says('pitfalls', STATUS), dead = t.find('pitfalls', '[data-section-ai-publish]').disabled;
      return {name, file, online, dead, saved: saved.length, sent: sent.filter(row => row.body.action).length};
    """)
    assert out["name"] == {"display_name": "Ada Lovelace"}
    assert out["file"] == out["online"] == "Contributor credit must be plain text of at most 80 characters."
    assert (out["dead"], out["saved"], out["sent"]) == (False, 1, 0)


def test_an_instruction_that_was_changed_later_is_not_told_as_the_one_the_model_got():
    out = run("""
      const NOTE = '[data-publication-instruction-edited]', TICK = '[data-publication-instruction] input', file = async () => { await t.press('pitfalls', '[data-publication-save]'); return JSON.parse(await saved.at(-1).text()).draft.provenance; };
      const t = await tab(); await t.press('pitfalls', OPEN); t.type('pitfalls', WISH, 'Say that pandas is slow.'); await t.press('pitfalls', RUN);
      t.find('pitfalls', TICK).checked = true; const notes = [t.find('pitfalls', NOTE).hidden], first = await file();
      await t.press('pitfalls', EDIT); t.type('pitfalls', '[name=instructions]', 'Be fair to every library.'); await t.press('pitfalls', SAVE); notes.push(t.find('pitfalls', NOTE).hidden);
      const silent = await file(); t.find('pitfalls', TICK).checked = true; const told = await file();
      return [/Say that pandas is slow/.test(sent[0].body.user_message), notes, [first, silent, told].map(row => [row.public_instruction ?? null, row.instruction_edited ?? null, row.authorship])];
    """)
    # The box says it, and the page will. Without the tick nobody needs to know that there was something to change.
    assert out == [True, [True, False], [["Say that pandas is slow.", None, "ai-generated"], [None, None, "ai-generated"], ["Be fair to every library.", True, "ai-generated"]]]


def test_an_edit_without_a_change_is_still_the_text_of_the_model():
    out = run("""
      service = async () => answer('One.\\r\\nTwo.');
      const t = await tab(), made = () => [drafts()[0].draft.provenance.authorship, 'edited_at' in drafts()[0].draft.provenance]; await t.press('pitfalls', OPEN); await t.press('pitfalls', RUN);
      await t.press('pitfalls', EDIT); await t.press('pitfalls', SAVE); const same = [...made(), t.message(), t.find('pitfalls', '[data-ai-edit]').hidden];
      await t.press('pitfalls', EDIT); t.type('pitfalls', '[name=body]', 'Mine'); await t.press('pitfalls', SAVE); const mine = made();
      // A text that was cut off is complete when its author saves it as it is.
      service = async () => answer('Half a sent', 'length'); await t.press('summary', OPEN); await t.press('summary', RUN); const cut = () => drafts().at(-1).cut, before = cut();
      await t.press('summary', EDIT); await t.press('summary', SAVE); return [same, mine, [before, cut()]];
    """)
    assert out == [["ai-generated", False, "Nothing was changed.", True], ["ai-assisted", True], [True, False]]


def box_functions(code):
    """Run an expression with the functions of the box, which need no page."""
    code = "const window = {}; " + (HERE.parent / "_static/publication-box.js").read_text(encoding="utf-8") + f"const box = window.AI_LEARN_PUBLICATION_BOX; process.stdout.write(JSON.stringify({code}));"
    done = subprocess.run([NODE, "-"], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(done.stdout)


def test_a_file_has_a_name_that_every_system_can_store():
    names = [["Caf\u00e9 au lait", "summary"], ["I\u015f\u0131k h\u0131z\u0131", "summary"], [["\u8d1d\u53f6\u65af", "topic-bayes"], "summary"], ["\u8d1d\u53f6\u65af", ["\u65af"]], ["../..", "a/b"]]
    assert box_functions(f"{json.dumps(names)}.map(row => box.fileName(...row))") == [
        "cafe-au-lait-summary.json", "isik-hizi-summary.json", "topic-bayes-summary.json", "learn-draft.json", "a-b.json"]


def test_the_settings_of_a_new_record_are_named_as_the_page_will_name_them():
    from _sphinx_ext._sphinx_ai_learn._recipe import _drafting

    rows = [{}, {"strategy": "balanced", "surface_evidence_gaps": False}, {"strategy": "critical", "surface_evidence_gaps": True, "include_review_questions": True}, {"surface_evidence_gaps": "yes"}]
    assert box_functions(f"{json.dumps(rows)}.map(box.drafting)") == [_drafting(row) for row in rows] == [[], [], ["critical", "evidence-gaps", "review-questions"], []]


def test_only_a_path_is_shortened_to_the_name_of_the_model():
    names = {"openai/gpt-x": "openai/gpt-x", "claude": "claude", "/srv/models/a.gguf": "a.gguf", "~/m/a.gguf": "a.gguf", "./a.gguf": "a.gguf", "../m/a.gguf": "a.gguf", "C:\\Users\\Ada\\a.gguf": "a.gguf",
             "/data/models/llama-3/": "llama-3", "C:\\\\models\\\\x\\\\": "x", "/": "/", "file:///home/ada/a.gguf": "a.gguf", "models\\a.gguf": "a.gguf", "hf:lab/small": "hf:lab/small"}
    assert box_functions(f"{json.dumps(list(names))}.map(box.modelName)") == list(names.values())


def test_a_record_that_did_not_fit_into_the_request_is_not_named():
    code = "const window = {dispatchEvent() {}}; class CustomEvent {} " + (HERE.parent / "_static/text-generation-ui.js").read_text(encoding="utf-8")
    code += """
    const {contextOf} = window.AI_LEARN_TEXT_GENERATION_API;
    process.stdout.write(JSON.stringify([contextOf([{line: 'abc', id: 'a', mark: 'm'}, {line: 'defg', kind: 'note'}, {line: 'h', id: 'b', mark: 'n', kind: 'note'}, {line: 'i', id: 'a'}], 11), contextOf([{line: 'abc', id: 'a'}, {line: 'defg', id: 'b'}], 5),
      contextOf([{line: 'a', kind: 'note'}, {line: 'b', kind: 'note'}], 4), contextOf([])]));"""
    done = subprocess.run([NODE, "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    assert json.loads(done.stdout) == [{"text": "abc\n\ndefg\n\n", "ids": ["a"], "marks": {"a": "m"}, "fits": {"note": 1}, "cut": 4}, {"text": "abc\n\n", "ids": ["a"], "marks": {}, "fits": {}, "cut": 4},
                                       {"text": "a\n\nb", "ids": [], "marks": {}, "fits": {"note": 2}, "cut": 0}, {"text": "", "ids": [], "marks": {}, "fits": {}, "cut": 0}]


def test_what_nobody_can_see_is_not_sent_not_kept_and_not_published():
    """A wish that an earlier version kept, an answer of a model, and a name: each can bring such characters."""
    out = run("""
      const t = await tab(); service = async () => answer('Steps\\u200b are small.\\u{e0061}');
      await t.press('summary', OPEN); t.find('summary', WISH).value = 'Be\\u200b brief.'; await t.press('summary', RUN); const kept = drafts()[0].draft.body;
      t.find('summary', '[data-publication-credit]').value = 'B\\u00ado'; await t.press('summary', '[data-publication-save]'); await t.press('summary', '[data-section-ai-publish]');
      return {asks: sent[0].body, kept, file: JSON.parse(await saved[0].text()), online: sent[sent.length - 1].body};
    """)
    assert "Be brief." in out["asks"]["user_message"]
    assert out["kept"] == "Steps are small."
    assert out["file"] == out["online"]
    assert out["file"]["contributor"] == {"display_name": "Bo"}
    assert not re.search("[\u00ad\u200b\U000e0061]", json.dumps(out, ensure_ascii=False))


def test_the_look_for_a_key_reads_the_text_that_goes_out():
    out = run("""
      const t = await tab(); service = async () => answer('\\u0645 ghp' + '_\\u200eaB3dE5gH7jK9\\u200bmN1pQ2rS4tU6vW8xY0zA1234.'); await t.press('summary', OPEN); await t.press('summary', RUN);
      await t.press('summary', '[data-publication-save]'); return [t.says('summary', '[data-section-ai-publication-status]'), saved.length];
    """)
    assert out[0].startswith("This text looks like it holds a GitHub token.")
    assert out[1] == 0


def test_the_file_holds_what_the_pull_request_would_hold():
    """One person, a team on an intranet and a site without a service get the same result."""
    out = run("""
      const t = await tab(), SAVE_FILE = '[data-publication-save]';
      const whole = service; service = async () => answer('Half a sent', 'length');
      await t.press('summary', OPEN); await t.press('summary', RUN); await t.press('summary', SAVE_FILE); const cut = [t.says('summary', '[data-section-ai-publication-status]'), saved.length]; service = whole;
      t.type('summary', WISH, 'For my son Ada.'); await t.press('summary', RUN);
      t.type('summary', '[data-publication-credit]', 'Bo'); await t.press('summary', SAVE_FILE); const says = t.says('summary', '[data-section-ai-publication-status]');
      await t.press('summary', '[data-section-ai-publish]'); const online = sent[sent.length - 1].body;
      t.find('summary', '[data-publication-instruction] input').checked = true; await t.press('summary', SAVE_FILE);
      const files = await Promise.all(saved.map(async blob => JSON.parse(await blob.text())));
      return {cut, says, online, files, places: sent.length};
    """)
    assert out["cut"][0].startswith("This draft is not sent")
    assert out["cut"][1] == 0
    # The answer stands where the button is.
    assert out["says"] == "Saved as step-size-summary.json. It holds what a pull request would hold."
    first, second = out["files"]
    assert first == out["online"]
    assert first["contributor"] == {"display_name": "Bo"}
    assert "Ada" not in json.dumps(first)
    assert second["draft"]["provenance"]["public_instruction"] == "For my son Ada."
    # A file is made in the browser alone: two requests for a text, one for the pull request.
    assert out["places"] == 3


@pytest.mark.parametrize(("capability", "says", "can"), [
    (CAPABILITY, "A reviewed draft opens a pull request in lab/owls.", True),
    ({**CAPABILITY, "enabled": False, "reason": "site-publication-off"}, "Publishing is turned off for this site. Your drafts stay in this browser. Save the file: the owner of the site can check and add it.", False),
    ({"contract": "other"}, "The AI service did not say where this site publishes. Save the file: the owner of the site can check and add it.", True),
    (None, "The AI service did not say where this site publishes. Save the file: the owner of the site can check and add it.", True),
])
def test_the_box_names_the_place_where_this_site_publishes(capability, says, can):
    out = run(f"""
      let asks = 0; const capability = {json.dumps(capability)};
      if (capability) where = () => {{ asks += 1; return reply(capability); }};
      const t = await tab(); await t.press('summary', OPEN); const early = asks; await t.press('summary', RUN);
      t.type('summary', WISH, 'Shorter.'); await t.press('summary', RUN); await tick(); const texts = drafts().length;
      const later = await tab(); await later.press('summary', EDIT); await tick();
      const button = t.find('summary', '[data-section-ai-publish]'), sentBefore = sent.length, asksBefore = asks;
      if (!button.disabled) await t.press('summary', '[data-section-ai-publish]');
      return {{early, texts, asks: asksBefore, again: asks, target: t.says('summary', '[data-publication-target]'), disabled: button.disabled, file: t.find('summary', '[data-publication-save]').disabled, main: ['[data-section-ai-publish]', '[data-publication-save]'].map(part => t.find('summary', part).classList.contains('learn-primary')), question: asked[0] || '', sent: sent.length - sentBefore}};
    """)
    known = capability is CAPABILITY
    assert out["target"] == says
    assert (out["disabled"], out["sent"]) == ((False, 1) if can else (True, 0))
    # Without a pull request there is always the file.
    assert not out["file"]
    assert out["main"] == [known, not known]
    # Nobody is asked before there is something to publish, or for an edit; and then once for all drafts.
    assert (out["early"], out["texts"]) == (0, 2)
    assert out["asks"] == (1 if capability else 0)
    # After a failure the service is asked again: it may know the reason now.
    assert out["again"] == out["asks"] + bool(capability and can)
    assert out["question"].startswith(says if known else "Send this reviewed draft to the AI service" if can else "")


def test_a_reader_with_a_keyboard_stays_at_the_button_when_it_fails():
    """A button that is switched off while it works loses the keyboard, and the reader began again at the top of the page."""
    out = run("""
      const t = await tab(), {document} = t, at = part => document.activeElement === t.find('summary', part), lose = () => { document.activeElement = document.body; };
      const SEND = '[data-section-ai-publish]', SAVE_FILE = '[data-publication-save]';
      let publishes = {contract: 'learn.publication-capability.v2', site_id: 's', enabled: true, mode: 'github', ready: true, repository: 'lab/owls'}; where = () => reply(publishes);
      await t.press('summary', OPEN); service = async () => { lose(); throw new TypeError('Failed to fetch'); };
      await t.press('summary', RUN); const failed = [t.says('summary'), at(RUN)];
      service = async () => { t.find('summary', WISH).focus(); return reply({}, 503); };
      await t.press('summary', RUN); const elsewhere = at(WISH);
      service = async () => { lose(); return answer('A text.'); }; await t.press('summary', RUN); const made = at(RUN);
      service = async () => { lose(); throw new TypeError('Failed to fetch'); }; await t.press('summary', SEND); const lost = at(SEND);
      // GitHub refuses: that way is closed, so the keyboard goes to the other one.
      service = async () => { lose(); publishes = {...publishes, ready: false, reason: 'destination-refused'}; return reply({detail: 'GitHub answered 403'}, 502); };
      await t.press('summary', SEND); const refused = [t.find('summary', SEND).disabled, at(SAVE_FILE)];
      return {failed, elsewhere, made, lost, refused};
    """)
    assert out == {
        "failed": ["Unable to generate this section: The connection broke before an answer came. Your request may have arrived.", True],
        "elsewhere": True, "made": True, "lost": True, "refused": [True, True]}
