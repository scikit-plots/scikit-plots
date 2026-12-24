"""A press on a question of *Continue Learning* (``answer.js``), run in Node on the real templates.

The model is a function of the test. How the answer looks is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import subprocess

import pytest

from .test_section_generation_js import BROWSER, CHAT, HERE, NODE, jinja2

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

SOURCES = [{"id": "source-one", "title": "The guide", "url": "https://docs.example/guide", "summary": "What the guide covers.", "sections": []},
           {"id": "source-two", "title": "The trap", "url": "javascript:alert(1)", "summary": "", "sections": []}]
SUBJECT = {"id": "topic-step", "kind": "topic", "title": "Step size", "summary": "How far each step goes.",
           "sections": [{"id": "summary", "title": "Summary", "body": "The page text."}, {"id": "continue-learning", "title": "Continue Learning", "body": "- One?\n- Two?"}]}
REPLY = "# A short title\n\n## Why\nIt is **so** [1] and [2] and [9].\n\n- first\n- <b>second</b>\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n| broken |\n|---|\n| x | y |"


def page():
    """A topic with two questions and a sentence that is none."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    spec = {"id": "continue-learning", "title": "Continue Learning", "description": "", "generation": CHAT}
    context = {"subject": SUBJECT, "spec": spec, "filled": True, "byline": {}, "studio": {}, "source_creation_href": "#"}
    payload = {"site_id": "site", "revision": "r1", "subject": SUBJECT, "sections": [spec], "records": [], "evidence_sources": SOURCES}
    return "".join(['<div class="learn-page" data-learn-page><section id="next"><h2>Continue Learning</h2>', env.get_template("learn/section-start.html").render(**context),
                    '<div class="learn-section-content" id="content-topic-step-continue-learning"><div class="learn-prose"><p>Read on.</p><ul><li><p>One?</p></li><li><p>Two?</p></li></ul></div></div>',
                    env.get_template("learn/section-end.html").render(**context), "</section>", env.get_template("learn/page-data.html").render(payload=json.dumps(payload), has_desk=True), "</div>"])


HARNESS = r"""
const dir = process.argv[2], sent = [], stored = {}, asked = [];
const scripts = ['generation-ui', 'text-generation-ui', 'draft-store', 'answer'].map(name => fs.readFileSync(`${dir}/${name}.js`, 'utf8'));
let calls = 0;
const tick = async () => { for (let quiet = 0, i = 0; quiet < 5 && i < 80; i += 1) { await wait(4); quiet = disk.open || calls ? 0 : quiet + 1; } };
const reply = (body, status = 200) => new Response(JSON.stringify(body), {status, headers: {'Content-Type': 'application/json'}});
const answer = (text, reason = 'stop') => reply({choices: [{message: {content: text}, finish_reason: reason}]});
let service = async () => answer(REPLY);
async function tab({hash = '', endpoint = 'https://ai.example/v1/chat/completions'} = {}) {
  const page = new Page(html), {document} = page, heard = {}, files = [], copied = [];
  const tell = type => (heard[type] || []).forEach(listener => listener({}));
  const location = {base: 'https://site.example/topic.html', at: hash, get hash() { return this.at; }, set hash(value) { this.at = value; tell('hashchange'); }, get href() { return this.base + this.at; }};
  const localStorage = {getItem: k => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: k => { delete stored[k]; }};
  document.title = 'Step size'; document.getElementById ||= id => document.querySelector(`#${id}`);
  const window = {
    AI_ASSISTANT_MODEL_API: {getState: () => ({active: {id: 'lab/small', model: 'lab/small', label: 'Small'}}), listModels: () => [], onChange() {}},
    AI_ASSISTANT_ENDPOINT_API: {resolveEndpoint: () => endpoint},
    addEventListener(type, f) { (heard[type] ||= []).push(f); }, removeEventListener() {}, dispatchEvent() {}, scrollTo() {},
    confirm: text => { asked.push(text); return true; }, setTimeout, clearTimeout, location,
  };
  class Link extends URL { static createObjectURL(file) { files.push(file); return 'blob:1'; } static revokeObjectURL() {} }
  const ctx = {window, document, localStorage, navigator: {clipboard: {writeText: async text => { copied.push(text); }}}, console, crypto: globalThis.crypto, location, Event: page.Event, CustomEvent: page.CustomEvent,
    URL: Link, Blob, Response, AbortController, DOMException, TextDecoder, TypeError, Date: Clock, BroadcastChannel, setTimeout, clearTimeout,
    indexedDB: {open: () => { const r = later(() => { r.result = database(); if (!disk.rows) r.onupgradeneeded(); return r.result; }); return r; }},
    fetch: async (url, init) => { const body = JSON.parse(init.body); sent.push(body); calls += 1; try {
      return await Promise.race([service(body), new Promise((_, no) => init.signal?.addEventListener('abort', () => no(new DOMException('x', 'AbortError'))))]); } finally { calls -= 1; } }};
  ctx.globalThis = ctx; vm.createContext(ctx); for (const code of scripts) vm.runInContext(code, ctx);
  await tick();
  const all = selector => document.querySelectorAll(selector);
  const named = name => all('.learn-answer button').find(node => node.textContent === name);
  return {
    page, document, location, files, copied, all,
    buttons: () => all('.learn-answer button').map(node => node.textContent), names: selector => all(selector).map(node => node.textContent),
    press: async name => { named(name).click(); await tick(); },
    question: async (number, keys = {}) => {
      const link = all('.learn-question')[number], event = Object.assign(new page.Event('click', {bubbles: true}), keys);
      link.dispatchEvent(event); if (!keys.ctrlKey) location.hash = link.getAttribute('href'); await tick();
    },
    ask: async (words, form = '.learn-answer .learn-answer-ask', at = -1) => {
      const node = all(form).slice(at)[0]; node.querySelector('textarea').value = words; node.dispatchEvent(new page.Event('submit', {bubbles: true})); await tick();
    },
    open: () => !document.querySelector('.learn-answer').hidden, says: () => page.words('.learn-answer-says'), turns: () => all('.learn-answer-turn').length,
  };
}
const kept = () => Object.values(disk.rows || {});
"""


def run(story):
    code = (BROWSER + (HERE / "_page.js").read_text(encoding="utf-8") + f"const html = {json.dumps(page())}, REPLY = {json.dumps(REPLY)};" + HARNESS +
            "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_press_on_a_question_writes_its_answer_from_this_page():
    out = run("""
      const t = await tab(), before = [t.names('.learn-question'), t.open(), sent.length]; await t.question(1); const [row] = sent;
      return {before, address: t.location.hash, sent: sent.length, open: t.open(), title: [t.names('.learn-answer-title'), t.document.title], says: t.says(),
        reads: [/The page text/, /What the guide covers/, /Continue Learning/].map(rule => rule.test(row.context.page_text)), asks: /Two\\?/.test(row.user_message), kept: kept().map(item => [item.request, item.model])};
    """)
    assert out == {"before": [["One?", "Two?"], False, 0], "address": "#ask=Two%3F", "sent": 1, "open": True, "title": [["A short title"], "A short title — Step size"],
                   "says": "The answer is ready. It is kept on this device.", "reads": [True, True, False], "asks": True, "kept": [["Two?", "lab/small"]]}


def test_an_answer_is_text_and_leads_only_to_sources_of_the_page():
    out = run("""
      const t = await tab(); await t.question(0); const turn = t.all('.learn-answer-turn')[0], names = tag => turn.querySelectorAll(tag).map(node => node.textContent);
      return {links: turn.querySelectorAll('a').map(node => [node.textContent, node.getAttribute('href')]), marks: names('.learn-answer-source'), strong: names('strong'), items: names('li'), bold: names('b'), cells: names('td'), pre: names('pre')};
    """)
    assert out == {"links": [["[1]", "https://docs.example/guide"]], "marks": ["[1]", "[2]"], "strong": ["so"], "items": ["first", "<b>second</b>"], "bold": [],
                   "cells": ["1", "2"], "pre": ["| broken |\n|---|\n| x | y |"]}


def test_code_in_an_answer_stays_code():
    out = run("""
      service = async () => answer('# T\\n\\nRun:\\n\\n```python\\n# a comment\\nx = 1 | 2\\n```\\n\\n## Then\\nDone.'); const t = await tab(); await t.question(0);
      return [t.names('.learn-answer-turn pre'), t.names('.learn-answer-turn h2'), t.names('.learn-answer-turn p').slice(1)];
    """)
    assert out == [["# a comment\nx = 1 | 2"], ["Then"], ["Run:", "Done."]]


def test_only_a_press_on_the_page_asks_a_model():
    out = run("""
      const shared = await tab({hash: '#ask=Two%3F'}), opened = [shared.open(), shared.buttons(), sent.length]; await shared.press('Write the answer'); const written = sent.length;
      const again = await tab({hash: '#ask=Two%3F'}), reloaded = [again.turns(), sent.length]; const t = await tab(); await t.question(0, {ctrlKey: true}); const other = [t.open(), sent.length]; t.location.hash = '#ask=One%3F'; await tick(); other.push(t.open(), sent.length);
      await t.question(1); return {opened, written, reloaded, other, known: [t.turns(), sent.length]};
    """)
    assert out == {"opened": [True, ["Ask", "Write the answer", "Copy question"], 0], "written": 1, "reloaded": [1, 1], "other": [False, 1, True, 1], "known": [1, 1]}


def test_the_next_question_knows_the_answer_before_it():
    out = run("""
      const t = await tab(); await t.question(0); service = async () => answer('No title here.'); await t.ask('And   then?');
      const last = sent[1].user_message, again = await tab({hash: '#ask=One%3F'});
      return {knows: /Question: One\\?/.test(last) && /It is/.test(last), titles: t.names('.learn-answer-title'), rows: kept().length, again: again.turns(), empty: (await t.ask('  '), [sent.length, t.says()])};
    """)
    assert out == {"knows": True, "titles": ["A short title", "And then?"], "rows": 1, "again": 2, "empty": [2, "Write a question first."]}


def test_a_failure_keeps_the_question_and_what_was_answered():
    out = run("""
      const t = await tab(); service = async () => reply({detail: 'All models are busy.'}, 503); await t.question(0); const failed = [t.names('.learn-answer-problem p'), t.buttons(), kept().length];
      service = async () => answer(REPLY); await t.press('Try again'); const then = [t.turns(), t.names('.learn-answer-problem').length];
      service = () => new Promise(() => {}); t.all('.learn-answer .learn-answer-ask').slice(-1)[0].querySelector('textarea').value = 'More?'; t.all('.learn-answer .learn-answer-ask').slice(-1)[0].dispatchEvent(new t.page.Event('submit', {bubbles: true})); await wait(20);
      const working = t.buttons(); await t.press('Stop');
      return {failed, then, working, stopped: [t.turns(), t.names('.learn-answer-problem p')], copy: (await t.press('Copy question'), t.copied)};
    """)
    assert out == {"failed": [["All models are busy."], ["Ask", "Try again", "Choose a model", "Copy question"], 0], "then": [1, 0], "working": ["Ask", "Stop"],
                   "stopped": [1, ["Stopped. Nothing was kept of it."]], "copy": ["More?\n\nAbout this page: https://site.example/topic.html"]}


def test_a_cut_answer_says_that_its_end_is_missing():
    out = run("service = async () => answer(REPLY, 'length'); const t = await tab(); await t.question(0); return [t.names('.learn-answer-problem'), kept()[0].cut];")
    assert out == [["The end of this answer is missing: the model reached its length limit."], True]


def test_a_site_without_a_service_offers_the_question_to_copy():
    out = run("const t = await tab({endpoint: ''}); const own = t.all('.learn-section-content .learn-answer-ask')[0].hidden; await t.question(0); return {own, buttons: t.buttons(), says: t.names('.learn-answer-working p')[0], sent: sent.length};")
    assert out == {"own": True, "buttons": ["Ask", "Copy question"], "says": "This site has no AI service, so nobody answers here. Copy the question and ask it where you like.", "sent": 0}


def test_versions_bookmark_file_and_delete():
    out = run("""
      const t = await tab(); await t.question(0); service = async () => answer('# Another\\n\\ntext'); await t.press('Write again'); const versions = [kept().length, t.names('.learn-answer-title'), t.all('.learn-answer-version option').length];
      await t.press('Bookmark'); const marks = Object.entries(stored).filter(([k]) => k.includes(':answer:')).map(([k, v]) => [k, JSON.parse(v)]); await t.press('Markdown'); const file = await t.files[0].text();
      await t.press('Bookmarked'); const none = Object.keys(stored).filter(k => k.includes(':answer:')).length; await t.press('Delete…'); const one = [t.names('.learn-answer-title'), kept().length]; await t.press('Delete…');
      return {versions, marks, file, none, one, last: [t.turns(), t.buttons().includes('Write the answer'), kept().length], asked: asked.length};
    """)
    assert out["versions"] == [2, ["Another"], 2]
    assert out["marks"] == [["learn-user:v1:site:answer:topic-step:One?", {"title": "One?", "about": "Step size", "href": "https://site.example/topic.html#ask=One%3F"}]]
    assert out["file"].startswith("# Another\n\n> One?\n\ntext\n\n*Written by AI (small) from this page and 2 other records. Nobody has checked it.*")
    assert "1. The guide <https://docs.example/guide>\n2. The trap\n" in out["file"]
    assert (out["none"], out["one"], out["last"], out["asked"]) == (0, [["A short title"], 1], [0, True, 0], 2)


def test_the_way_back_shows_the_page_again():
    out = run("""
      const t = await tab(); await t.question(1); const back = t.all('.learn-answer-back')[0].getAttribute('href'); t.location.hash = back; await tick();
      return {back, open: t.open(), title: t.document.title, there: t.document.activeElement.textContent, own: (await t.ask('Mine?', '.learn-section-content .learn-answer-ask', 0), [t.open(), t.location.hash, sent.length])};
    """)
    assert out == {"back": "#next", "open": False, "title": "Step size", "there": "Two?", "own": [True, "#ask=Mine%3F", 2]}


def test_a_damaged_address_or_entry_does_not_stop_the_page():
    out = run("""
      const wrong = await tab({hash: '#ask=%E0%A4%A'}), t = await tab(); await t.question(0); kept()[0].draft.turns = [{question: 1}];
      const later = await tab({hash: '#ask=One%3F'}); return [wrong.open(), later.open(), later.turns(), later.buttons().includes('Write the answer')];
    """)
    assert out == [False, True, 0, True]
