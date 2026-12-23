"""Writing a section with AI (``section-generation.js``), run in Node on the real templates.

``_page.js`` is the page, ``BROWSER`` the disk that all tabs share, and the AI service
a function of the test. How it looks and feels is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from .test_draft_store_js import BROWSER

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

SUBJECT = {
    "id": "topic-step", "kind": "topic", "title": "Step size", "summary": "How far a model moves.", "related": [],
    "sections": [
        {"id": "summary", "title": "Summary", "body": "The published text.", "citations": [], "instructions": "Be brief."},
        {"id": "pitfalls", "title": "Pitfalls", "body": "", "citations": []},
        {"id": "video", "title": "Video", "body": "", "citations": []},
        {"id": "glossary", "title": "Glossary", "body": "Step: one move.", "citations": []},
    ],
}
CHAT = {"mode": "chat", "workflow_id": "learn.section-generation.v2", "skill": "topic-synthesis", "agent": "learning-section-agent"}
SPECS = [
    {"id": "summary", "title": "Summary", "description": "What it is.", "generation": CHAT},
    {"id": "pitfalls", "title": "Pitfalls", "description": "What goes wrong.", "generation": CHAT},
    {"id": "video", "title": "Video", "description": "A video.", "generation": {"mode": "none", "reason": "It has a studio."}},
]


#: A group of the page, in the order of its prompts: one text is written, two are names.
GROUP = [
    {"id": "simple", "title": "Simple words", "description": "The topic for everybody.", "generation": CHAT},
    {"id": "glossary", "title": "Glossary", "description": "The terms.", "generation": CHAT},
    {"id": "teach", "title": "Teach it", "description": "How to explain it.", "generation": CHAT},
]


def page(revision="r1"):
    """The part of a topic page that holds its sections, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    texts = {content["id"]: content["body"] for content in SUBJECT["sections"]}

    def section(spec, head):
        body = texts[spec["id"]]
        context = {"subject": SUBJECT, "spec": spec, "filled": bool(body), "byline": {}, "can_send": False}
        return [f"<section><{head}>{spec['title']}<a class=\"headerlink\" href=\"#x\">#</a></{head}>",
                env.get_template("learn/section-start.html").render(**context),
                f'<div class="learn-prose">{f"<p>{body}</p>" if body else ""}</div>' + ("" if body else '<p class="learn-empty">Nobody wrote it yet.</p>'),
                env.get_template("learn/section-end.html").render(**context), "</section>"]

    html = ['<nav><a data-toc-section="summary">Summary</a></nav><div class="learn-page" data-learn-page>']
    for spec in SPECS:
        html += section(spec, "h2")
    names = [{**spec, "medium": False, "off": False} for spec in GROUP if spec["id"] not in texts]
    # A link to a text that nobody has written leads to its group.
    html += ['<section class="learn-group"><span id="learn-topic-step-teach"></span><h2>Topic Prompts</h2>', env.get_template("learn/missing-start.html").render(), "<p>Not written yet.</p>",
             env.get_template("learn/missing-end.html").render(parts=names), *section(GROUP[1], "h3"), "</section>"]
    payload = {"site_id": "site", "revision": revision, "subject": SUBJECT, "sections": [*SPECS, *GROUP], "search": [], "evidence_sources": []}
    html += ['<p class="learn-message"></p>', env.get_template("learn/page-data.html").render(payload=json.dumps(payload), has_desk=True), "</div>"]
    return "".join(html)


HARNESS = r"""
const dir = process.argv[2], sent = [], asked = [], stored = {};
const scripts = ['generation-ui', 'text-generation-ui', 'draft-store', 'evidence-review', 'section-generation', 'topic', 'lens-selection'].map(name => fs.readFileSync(`${dir}/${name}.js`, 'utf8'));
let calls = 0, number = 0;
const tick = async () => { for (let quiet = 0, i = 0; quiet < 5 && i < 80; i += 1) { await wait(4); quiet = disk.open || calls ? 0 : quiet + 1; } };
const reply = (body, status = 200) => new Response(JSON.stringify(body), {status, headers: {'Content-Type': 'application/json'}});
const answer = (text, reason = 'stop') => reply({id: 'answer-1', choices: [{message: {content: text}, finish_reason: reason}]});
// The AI service. A test changes what it answers.
let service = async () => answer(`Text ${number += 1}`);
async function tab({revision = 'r1', confirm = () => true, hash = ''} = {}) {
  const page = new Page(pages[revision]), {document} = page, heard = {};
  const localStorage = {getItem: k => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: k => { delete stored[k]; }};
  const window = {
    AI_ASSISTANT_MODEL_API: {getState: () => ({active: {id: 'lab/small', model: 'lab/small', label: 'Small'}}), listModels: () => [], onChange() {}},
    AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: () => 'https://ai.example/v1/chat/completions'},
    addEventListener(type, f) { (heard[type] ||= []).push(f); }, removeEventListener() {}, dispatchEvent() {},
    confirm: text => { asked.push(text); return confirm(text); }, setTimeout, clearTimeout, location: {href: 'https://site.example/topic.html', hash},
  };
  const ctx = {window, document, localStorage, navigator: {}, console, crypto: globalThis.crypto, location: window.location, Event: page.Event, CustomEvent: page.CustomEvent, HTMLImageElement: class {},
    URL, Blob, Response, AbortController, DOMException, TextDecoder, TypeError, Date: Clock, BroadcastChannel, setTimeout, clearTimeout,
    indexedDB: {open: () => { const r = later(() => { r.result = database(); if (!disk.rows) r.onupgradeneeded(); return r.result; }); return r; }},
    fetch: async (url, init) => { const body = JSON.parse(init.body); sent.push({url: String(url), body}); calls += 1; try { return await service(body, String(url)); } finally { calls -= 1; } }};
  ctx.globalThis = ctx; vm.createContext(ctx); for (const code of scripts) vm.runInContext(code, ctx);
  await tick();
  // The browser goes to the address itself and takes the focus away; then the page is loaded.
  document.activeElement = document.body;
  for (const act of heard.load || []) act();
  const inside = (id, part) => `[data-section="${id}"] ${part}`;
  return {
    page, document,
    press: async (id, part) => { const more = inside(id, '.learn-more'); if (part === OPEN && document.querySelector(more)?.open === false) page.press(`${more} > summary`); page.press(inside(id, part)); await tick(); },
    find: (id, part) => document.querySelector(inside(id, part)), count: selector => document.querySelectorAll(selector).length,
    shown: id => ({text: page.words(inside(id, '.learn-prose')), state: page.words(inside(id, '[data-state-label]')), button: document.querySelector(inside(id, '[data-generate]')).textContent}),
    says: (id, part = '[data-section-ai-status]') => page.words(inside(id, part)), message: () => page.words('.learn-message'),
    type: (id, part, value) => { document.querySelector(inside(id, part)).value = value; },
    // The group of the prompts: the texts that stand there, the names of what is missing, and where the keyboard is.
    group: () => ({texts: document.querySelectorAll('.learn-group h3').map(node => node.textContent.replace('#', '')), names: document.querySelectorAll('[data-write]').map(node => node.textContent)}),
    name: async id => { page.press(`[data-missing-parts] [data-part="${id}"] button`); await tick(); }, focus: () => `${document.activeElement.tagName} ${document.activeElement.textContent}`,
  };
}
const drafts = () => Object.values(disk.rows || {}).sort((a, b) => a.order - b.order);
const RUN = '[data-section-ai-run]', OPEN = '[data-generate]', EDIT = '[data-edit]', SAVE = '[data-ai-edit] [type=submit]';
"""


def run(story):
    pages = json.dumps({"r1": page(), "r2": page("r2")})
    code = (BROWSER + (HERE / "_page.js").read_text(encoding="utf-8") + f"const pages = {pages};" + HARNESS + "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_page_has_one_desk_and_a_section_gets_its_own_when_it_is_opened():
    out = run("""
      const t = await tab(), desks = () => t.count('[data-section-ai-panel]'), before = desks(); await t.press('summary', OPEN); const first = [desks(), t.says('summary', 'h4'), t.document.activeElement === t.find('summary', '[data-section-ai-instructions]')];
      await t.press('pitfalls', OPEN); await t.press('pitfalls', '[data-section-ai-close]'); await t.press('pitfalls', OPEN);
      const ids = t.document.querySelectorAll('[id]').map(node => node.id), twice = ids.filter((id, i) => ids.indexOf(id) !== i);
      const missing = t.document.querySelectorAll('[aria-controls]').map(node => node.getAttribute('aria-controls')).filter(id => !ids.includes(id));
      return {before, first, after: desks(), twice, missing, hints: ['summary', 'pitfalls'].map(id => t.find(id, '[data-section-ai-instructions]').value),
        model: t.says('summary', '[data-generation-authority-label]'), lens: t.says('summary', '[data-ai-lens-profile-count]'), video: t.count('[data-section="video"] [data-generate]')};
    """)
    assert out == {"before": 0, "first": [1, "Generate Summary", True], "after": 2, "twice": [], "missing": [], "hints": ["Be brief.", ""],
                   "model": "Small", "lens": "4 selections", "video": 0}


def test_a_draft_stands_in_the_place_of_the_published_text_until_it_is_deleted():
    out = run("""
      const t = await tab(), published = t.shown('summary'); await t.press('summary', OPEN); t.type('summary', '[data-section-ai-instructions]', 'Use a story.'); t.type('summary', '[data-section-ai-depth]', 'deep');
      t.find('summary', '[data-section-ai-audience="expert"]').click(); await t.press('summary', RUN); const made = t.shown('summary'), says = t.says('summary');
      const later = await tab(), again = later.shown('summary'), desks = later.count('[data-section-ai-panel]'); await later.press('summary', OPEN);
      const form = [later.says('summary'), later.find('summary', '[data-section-ai-instructions]').value, later.find('summary', '[data-section-ai-depth]').value, later.says('summary', '[data-ai-lens-profile-count]')];
      const more = later.find('summary', '.learn-more'); more.open = false; await later.press('summary', '[data-discard-ai]'); const row = sent[0].body;
      return {published, made, says, again, desks, form, gone: [later.shown('summary'), t.shown('summary'), drafts().length, later.document.activeElement === later.find('summary', OPEN), more.open],
        request: [row.model, row.max_tokens, /Use a story/.test(row.user_message), /expert/.test(row.user_message), /The published text/.test(row.context.page_text)]};
    """)
    assert out["published"] == {"text": "The published text.", "state": None, "button": "Write a new version"}
    assert out["made"] == out["again"] == {"text": "Text 1", "state": "Your AI draft", "button": "Write a new version"}
    assert out["says"] == "AI draft ready for review. Edit or regenerate it; published catalog text is unchanged."
    # The draft is there after a reload; its desk only when the reader wants it, with the settings that made the draft.
    assert out["desks"] == 0
    assert out["form"] == ["One draft of this section is in this browser.", "Use a story.", "deep", "5 selections"]
    # The keyboard is on the button that opens the desk, and the menu that holds it is open.
    assert out["gone"] == [out["published"], out["published"], 0, True, True]
    assert out["request"] == ["lab/small", 2400, True, True, True]


def test_a_part_that_nobody_has_written_is_a_name_until_a_reader_writes_it():
    out = run("""
      const t = await tab(), first = t.group(); await t.name('simple'); const opened = [t.group(), t.focus(), t.says('simple', 'h4'), t.find('simple', '.learn-empty').textContent];
      await t.press('simple', '[data-section-ai-close]'); const closed = [t.group(), t.focus()]; await t.name('teach'); const last = t.group().texts; await t.press('teach', '[data-section-ai-close]');
      await t.name('simple'); await t.press('simple', RUN); const made = [t.group(), t.shown('simple')];
      // It is there after a reload, also after a new build of the site. Its name leads to it and opens no form.
      const later = await tab({revision: 'r2'}), again = [later.group(), later.shown('simple')]; await later.name('simple'); const leads = [later.focus(), later.count('[data-section-ai-panel]')];
      await later.press('simple', '[data-discard-ai]'); return {first, opened, closed, last, made, again, leads, gone: [later.group(), later.focus(), later.message(), asked[0], drafts().length]};
    """)
    names, draft = ["Simple words", "Teach it"], ["Simple words · your draft", "Teach it"]
    assert out["first"] == {"texts": ["Glossary"], "names": names}
    # It stands where its text will stand, in the order of the prompts, and says what it will be.
    assert out["opened"] == [{"texts": ["Simple words", "Glossary"], "names": names}, "H3 Simple words", "Generate Simple words", "The topic for everybody."]
    assert out["closed"] == [out["first"], "BUTTON Simple words"]
    assert out["last"] == ["Glossary", "Teach it"]
    assert out["made"] == out["again"] == [{"texts": ["Simple words", "Glossary"], "names": draft}, {"text": "Text 1", "state": "Your AI draft", "button": "Write a new version"}]
    assert out["leads"] == ["H3 Simple words", 0]
    assert out["gone"] == [out["first"], "BUTTON Simple words", "AI draft deleted.", "Delete this AI draft from this browser? It cannot be brought back.", 0]


def test_a_link_to_a_missing_part_leads_to_its_name():
    out = run("""
      const t = await tab({hash: '#learn-topic-step-teach'}), plain = await tab(), gone = await tab({hash: '#%E0%A4%A'});
      return [t.focus(), plain.document.activeElement.tagName, gone.document.activeElement.tagName];
    """)
    assert out == ["BUTTON Teach it", "BODY", "BODY"]


def test_a_missing_part_stands_while_the_reader_has_any_draft_of_it():
    out = run("""
      const t = await tab(); await t.name('simple'); await t.press('simple', RUN); const other = await tab(); t.type('simple', '[data-section-ai-instructions]', 'Another way.'); await t.press('simple', RUN); await t.press('simple', '[data-section-ai-close]');
      const two = t.group().names[0]; await t.press('simple', '[data-discard-ai]'); const one = [t.group(), t.shown('simple').text, t.focus(), t.says('simple', '.learn-drafts-shown')];
      const menu = t.find('simple', '.learn-drafts-shown select'); menu.value = drafts()[0].id; menu.dispatchEvent(new t.page.Event('change')); const shown = [t.shown('simple').text, t.message()];
      await other.press('simple', '[data-discard-ai]'); return {two, one, shown, none: [t.group(), other.group(), drafts().length]};
    """)
    assert out["two"] == "Simple words · your draft"
    assert out["one"][0] == {"texts": ["Simple words", "Glossary"], "names": ["Simple words · your draft", "Teach it"]}
    assert out["one"][1:3] == ["", "BUTTON Generate Now"]
    assert out["one"][3].startswith("Text shown Nothing published yet Draft 1")
    assert out["shown"] == ["Text 1", "Your draft is shown. Nothing is published here yet."]
    # The other tab deleted the last one: the part is a name in both.
    assert out["none"] == [{"texts": ["Glossary"], "names": ["Simple words", "Teach it"]}] * 2 + [0]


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
      const heading = [t.page.words('section h2'), t.page.words('[data-toc-section=summary]')], later = await tab(); return {stays, heading, shown: later.shown('summary'), entries: drafts().length};
    """)
    assert out["stays"] == ["Save or cancel your edit first.", False, "My own words"]
    assert out["heading"] == ["In short #", "In short"]
    assert out["shown"] == {"text": "My own words", "state": "Your edited AI draft", "button": "Write a new version"}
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
      await t.press('summary', EDIT); t.type('summary', '[name=body]', 'A whole sentence.'); await t.press('summary', SAVE); await t.press('summary', OPEN); await t.press('summary', '[data-section-ai-publish]');
      const last = sent[sent.length - 1].body; return {cut, kept, last: [last.contract, last.subject_id, last.section_id, last.draft?.body, last.base_revision, last.contributor], asked: asked.length};
    """)
    assert "its end is missing" in out["cut"]
    assert out["kept"][0].startswith("This draft is not sent")
    assert out["kept"][1] == 1
    assert out["last"] == ["learn.publication-request.v1", "topic-step", "summary", "A whole sentence.", "r1", {"display_name": "Anonymous"}]
    assert out["asked"] == 1
