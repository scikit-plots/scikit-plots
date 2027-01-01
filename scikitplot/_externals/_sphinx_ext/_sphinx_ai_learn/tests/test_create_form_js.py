"""The form with which a reader creates something (``create-form.js``), run in Node on the real templates.

``_page.js`` is the page, with the real picker of a topic (``generation-context.js``). The script of a kind
is a function of the test here, because the form sends nothing itself. What each kind makes of the answers is
tested in ``test_media_generation_js.py``, ``test_section_generation_js.py`` and, letter by letter, in
``tools/maint_tools/docs_stack_ui_data/cases/learn-requests.json``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from .._form import GROUPS, KINDS, WISHES, form_kind, section_form

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

TOPICS = [{"id": "t1", "title": "Apples", "summary": "Red and green."}, {"id": "t2", "title": "דבורים"}]
SOURCES = [{"id": "s1", "title": "A Book", "summary": "On paper."}]


def page(kind):
    """The form of one kind, or of a section, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    if kind == "section":
        return env.get_template("learn/section-desk.html").render(form=section_form()).replace("<template data-section-desk>", "").replace("</template>", "").replace(" hidden", "")
    links = [{"name": words["name"], "kinds": [{"key": key, "name": row["name"], "href": f"../{row['page']}.html"} for key, row in KINDS.items() if row["group"] == group]} for group, words in GROUPS.items()]
    return f'<div class="learn-generation-shell">{env.get_template("learn/create-form.html").render(form=form_kind(kind), form_kinds=links, topics=TOPICS, sources=SOURCES, runtime="")}</div>'


HARNESS = r"""
const fs = require('node:fs'), vm = require('node:vm'), dir = process.argv[2], stored = {}, tabs = {}, NAME = 'learn-form:v1:site';
const wait = ms => new Promise(done => setTimeout(done, ms));
let refuses = false;
// A test can stop the clock: a computer stores more than once in one millisecond.
let clock = 0;
class Clock extends Date { constructor(...given) { super(...(given.length ? given : [clock || Date.now()])); } static now() { return clock || Date.now(); } }
/* A page of one kind. `tab`: where. `how`: how the browser came to it. `link`: what the address asks for. `from`: the page with the link. */
async function open(kind, {tab = 'A', how = 'navigate', link = '', from = 'https://site.example/explore.html', saved = null, missing = () => '', away = () => '', wide = true} = {}) {
  const page = new Page(pages[kind]), {document} = page, heard = {}, one = selector => document.querySelector(selector), all = selector => document.querySelectorAll(selector), said = [];
  const localStorage = {getItem: k => stored[k] ?? null, setItem: (k, v) => { if (refuses === 'throws') throw new Error('full'); if (!refuses) stored[k] = String(v); }, removeItem: k => { delete stored[k]; }};
  const session = tabs[tab] ??= {}, sessionStorage = {getItem: k => session[k] ?? null, setItem: (k, v) => { if (refuses === 'throws') throw new Error('refused'); if (!refuses) session[k] = String(v); }};
  const window = {addEventListener(n, f) { (heard[n] ||= []).push(f); }, removeEventListener() {}, location: {href: 'https://site.example/new.html', origin: 'https://site.example'}, matchMedia: () => ({matches: wide, addEventListener(_, f) { heard.width = f; }}), MutationObserver: page.MutationObserver};
  const ctx = {Date: Clock, window, document, localStorage, sessionStorage, console, URL, URLSearchParams, Event: page.Event, CustomEvent: page.CustomEvent, MutationObserver: page.MutationObserver, performance: {getEntriesByType: () => [{type: how}]}, setTimeout, clearTimeout};
  document.referrer = from; ctx.globalThis = ctx; vm.createContext(ctx); for (const name of ['readable', 'generation-ui', 'generation-context', 'create-form']) vm.runInContext(fs.readFileSync(`${dir}/${name}.js`, 'utf8'), ctx);
  const root = one('.learn-generation-shell'), context = window.AI_LEARN_CONTEXT_API.get(root);
  let before = saved;
  const sheet = window.AI_LEARN_FORM.bind(root, {site: 'site', context, missing: () => missing(sheet), away, before: () => before, forgetBefore: () => { before = null; }});
  sheet.start(() => context.applyQuery(new URLSearchParams(link)));
  const me = {page, document, window, sheet, context, one, all, heard, kept: () => JSON.parse(stored[NAME] ?? 'null'), old: () => before,
    // The forms that are kept, and the one of this tab. What was left is offered in a line.
    rows: () => me.kept()?.forms ?? [], mine: () => me.rows().find(row => row.id === session[NAME]) ?? null, left: () => one('[data-form-left]').hidden ? null : one('[data-form-left-said]').textContent, reopen: () => page.press('[data-form-open]'),
    read: () => sheet.read(), wish: () => one('[data-form-wish]').value, line: name => one(`[data-form-line="${name}"] [data-form-said]`).textContent, says: () => one('[data-generation-status-message]').textContent,
    type(selector, value) { const node = one(selector); node.value = value; node.dispatchEvent(new page.Event('input', {bubbles: true})); },
    ask: value => me.type('[data-form-wish]', value),
    // A reader opens the line first.
    press(selector) { const node = one(selector); for (let at = node.closest('details'); at; at = at.parentElement.closest('details')) at.open = true; page.press(selector); },
    set: (name, value) => me.press(`[data-form-setting="${name}"]${value === undefined ? '' : `[value="${value}"]`}`),
    topic: id => { me.press('[data-generation-context-tab="topic"]'); me.press(`[data-generation-context-record][value="${id}"]`); },
    leave: () => (heard.pagehide || []).forEach(act => act({})), elsewhere: (key = NAME) => heard.storage.forEach(act => act({key})), from_memory: () => heard.pageshow.forEach(act => act({persisted: true})), undo: () => !one('[data-form-undo]').hidden};
  return me;
}
"""


def run(story):
    pages = json.dumps({kind: page(kind) for kind in (*KINDS, "section")})
    code = ((HERE / "_page.js").read_text(encoding="utf-8") + f"const pages = {pages};" + HARNESS + "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out ?? null)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("kind", KINDS)
def test_a_new_form_gives_the_answers_of_its_row_and_stores_nothing(kind):
    out = run(f"const p = await open({json.dumps(kind)}); p.leave(); return {{read: p.read(), kept: p.kept(), undo: p.undo()}};")
    row = form_kind(kind)
    assert {name: out["read"][name] for name in ("title", "wish", "standard", "set", "whom")} == {
        "title": "", "wish": "", "standard": bool(row["standard"]),
        "set": {**{choice["key"]: choice["first"] for choice in row["choices"]}, **{tick["key"]: tick["on"] for tick in row["ticks"]}},
        "whom": {"audiences": ["general"], "purposes": ["understand"], "skills": ["explain"], "roles": ["explainer"]}}
    assert (out["kept"], out["undo"]) == (None, False)


def test_a_wish_goes_with_the_reader_from_one_form_to_the_next():
    """The settings stay with their kind. What the reader wants, for whom, and about what, is the same for all."""
    out = run("""
      const v = await open('video'); v.ask('With a story.'); v.press('[data-form-audience="expert"]'); v.set('length', 'short'); v.set('captions'); v.topic('t1'); await wait(300);
      const d = await open('document'), first = d.read(); d.set('format', 'rst'); d.set('include_glossary'); d.press('[data-form-standard]'); await wait(300);
      const t = await open('topic'), entry = t.read(); const again = await open('video'), back = again.read(), other = (await open('document')).read();
      return {first, entry, back, other, sets: Object.keys(again.kept().set)};
    """)
    for name in ("first", "entry", "back", "other"):
        assert (out[name]["wish"], out[name]["whom"]["audiences"], out[name]["about"]["topic_ids"]) == ("With a story.", ["general", "expert"], ["t1"]), name
    assert (out["first"]["set"]["format"], out["other"]["set"]["format"], out["other"]["set"]["include_glossary"], out["other"]["standard"]) == ("markdown", "rst", True, False)
    assert (out["back"]["set"]["length"], out["back"]["set"]["captions"]) == ("short", False)
    assert sorted(out["sets"]) == ["document", "video"]


def test_a_medium_takes_the_last_thing_of_an_entry_and_the_others_wait():
    out = run("""
      const t = await open('topic'); t.topic('t1'); t.press('[data-generation-context-tab="source"]'); t.press('[value="s1"]'); t.topic('t2'); await wait(300);
      const v = await open('video'), one = v.context.chosen(); t.press('[data-generation-context-tab="source"]'); for (let i = 0; i < 2; i += 1) t.press('[value="s1"]'); await wait(300); const source = (await open('audio')).context.chosen(); v.set('length', 'short'); await wait(300); const still = (await open('topic')).context.chosen();
      const w = await open('whiteboard'); w.press('[data-generation-context-tab="prompt"]'); w.type('[data-generation-context-prompt]', 'My notes'); await wait(300);
      const a = await open('audio'), last = a.context.chosen(), kept = (await open('topic')).context.chosen(); return {one, source, still, last, kept};
    """)
    # The entry keeps what it was about, whatever a medium is about meanwhile.
    assert out == {"one": ["דבורים"], "source": ["A Book"], "still": ["Apples", "דבורים", "A Book"], "last": ["My notes"], "kept": ["Apples", "דבורים", "A Book"]}


def test_an_entry_that_is_about_nothing_yet_begins_with_what_a_medium_was_about():
    assert run("""
      const v = await open('video'); v.press('[data-generation-context-tab="url"]'); v.type('[data-generation-context-url]', 'https://example.org/a'); await wait(300);
      const s = await open('source'); return [s.read().about.url, s.read().about.policy];
    """) == ["https://example.org/a", "composable"]


def test_every_tab_has_a_form_of_its_own():
    """Two people of one house, or one with two plans: no tab takes the words of another one away."""
    out = run("""
      const a = await open('video'), b = await open('document', {tab: 'B'}); a.ask('A long wish.'); a.topic('t1'); await wait(300); b.ask('Another wish.'); b.set('format', 'rst'); await wait(300); a.set('length', 'short'); await wait(300);
      const seen = []; for (const [kind, tab] of [['audio', 'A'], ['topic', 'B'], ['document', 'A']]) { const p = await open(kind, {tab, how: 'reload'}); seen.push([p.wish(), p.context.chosen(), p.read().set.format ?? null]); } return seen;
    """)
    # The settings of a kind are the last ones of all tabs.
    assert out == [["A long wish.", ["Apples"], None], ["Another wish.", [], None], ["A long wish.", ["Apples"], "rst"]]


def test_two_pages_of_one_tab_do_not_take_each_others_words_away():
    """The browser may hold an earlier page in its memory. A page stores what was changed in it, not what it only shows."""
    out = run("""
      const a = await open('video'); a.ask('First.'); await wait(300); const b = await open('document'); b.ask('Second.'); await wait(300); a.topic('t1'); const old = a.wish(); await wait(300);
      const kept = [a.rows().length, a.mine().wish, a.mine().about.media.topic_ids, a.wish()]; b.from_memory(); return {old, kept, back: [b.wish(), b.context.chosen()]};
    """)
    assert out == {"old": "First.", "kept": [1, "Second.", ["t1"], "Second."], "back": ["Second.", ["Apples"]]}


@pytest.mark.parametrize("clock", ["0", "Date.now()", "Date.UTC(2020, 0, 1)"], ids=["runs", "stands-still", "was-set-back"])
def test_the_same_form_in_two_tabs_shows_the_same(clock):
    """A browser that duplicates a tab copies what it knows, so both have the same form. What one changes is there in the other one."""
    out = run(f"const later = () => {{ clock = {clock}; }};" + """
      const a = await open('video'); a.ask('One'); await wait(300); later(); tabs.B = {...tabs.A}; const b = await open('audio', {tab: 'B'}), first = b.wish(); a.ask('One and more'); await wait(300); b.elsewhere('another-entry'); const other = b.wish(); b.elsewhere(); const second = b.wish();
      // Somebody types in one window while the other one has just stored something: both stay.
      b.ask('Two'); a.topic('t1'); a.leave(); b.elsewhere(); a.elsewhere(); const both = [b.wish(), b.context.chosen(), a.wish(), a.context.chosen(), a.rows().length];
      // Nothing changed for this form: the last message stays.
      a.sheet.say('It is ready.', 'success'); a.elsewhere(); return {first, other, second, both, says: a.says()};
    """)
    assert out == {"first": "One", "other": "One", "second": "One and more", "both": ["Two", ["Apples"], "Two", ["Apples"], 1], "says": "It is ready."}


def test_a_form_that_was_emptied_by_hand_takes_no_room():
    assert run("const p = await open('video'), all = []; for (const wish of ['x', '']) { p.ask(wish); p.set('length', 'short'); await wait(300); all.push(p.rows().length); } return all;") == [1, 0]


def test_a_page_that_heard_nothing_stores_only_what_was_changed_in_it():
    """The word of another tab may come late. Nothing of it is written over with what this page still shows."""
    out = run("""
      const a = await open('document'); a.ask('One'); await wait(300); tabs.B = {...tabs.A}; const b = await open('document', {tab: 'B'}); a.press('[data-form-audience="expert"]'); a.set('format', 'rst'); a.press('[data-form-standard]'); await wait(300); b.ask('Two'); await wait(300);
      const {wish, whom, set, standard} = b.read(), c = await open('audio', {tab: 'B'}); c.set('pacing', 'deliberate'); await wait(300); a.elsewhere(); return {b: [wish, whom.audiences, set.format, standard], a: a.wish(), sets: Object.keys(a.mine().set).sort(), format: a.read().set.format};
    """)
    assert out == {"b": ["Two", ["general", "expert"], "rst", False], "a": "Two", "sets": ["audio", "document"], "format": "rst"}


def test_a_form_keeps_the_settings_that_it_showed_while_somebody_wrote():
    """The settings that were chosen last are for the next form. They change nothing in one that was begun before."""
    out = run("""
      const a = await open('video'); a.ask('Mine'); await wait(300); const d = await open('document'); d.ask('Mine still'); await wait(300); const b = await open('document', {tab: 'B'}); b.set('format', 'rst'); await wait(300);
      return [(await open('document', {how: 'reload'})).read().set.format, (await open('document', {tab: 'C'})).read().set.format];
    """)
    assert out == ["markdown", "rst"]


def test_a_page_from_the_memory_of_the_browser_has_the_form_that_the_tab_has_now():
    out = run("""
      const a = await open('video'); a.ask('Mine'); await wait(300); const b = await open('document'); b.press('[data-form-clear]'); a.from_memory(); const cleared = a.wish(); b.press('[data-form-undo]'); a.from_memory(); const back = a.wish();
      a.sheet.say('It is ready.', 'success'); a.from_memory(); return {cleared, back, says: a.says()};
    """)
    assert out == {"cleared": "", "back": "Mine", "says": "It is ready."}


@pytest.mark.parametrize("act", ["a.reopen()", "a.sheet.take({wish: 'Of a result'}, 'Filled in.')"])
def test_words_that_another_tab_threw_out_are_kept_when_they_make_room(act):
    """They still stand on this page, so whoever sees them go away expects to find them again."""
    out = run(f"""
      const a = await open('video'); a.ask('Mine'); await wait(300); const b = await open('document', {{tab: 'B'}}); b.press('[data-form-delete]'); b.ask('Newer'); b.press('[data-form-audience="student"]'); await wait(300); a.elsewhere(); const seen = [a.wish(), a.left(), a.rows().length];
      {act}; return {{seen, now: a.wish(), kept: a.rows().map(row => row.wish).sort(), habits: a.kept().whom.audiences}};
    """)
    now = "Newer" if "reopen" in act else "Of a result"
    assert out == {"seen": ["Mine", "You wrote something here today.", 1], "now": now, "kept": sorted({"Mine", "Newer", now}), "habits": ["general", "student"]}


def test_what_was_left_is_offered_and_never_put_in_by_itself():
    """The wish for one subject is not the wish for the next one, and a request costs money."""
    out = run("""
      const a = await open('video'); a.ask('Only what an owl eats.'); a.topic('t1'); a.press('[data-form-audience="expert"]'); a.set('length', 'short'); await wait(300);
      const b = await open('video', {tab: 'B'}), first = [b.wish(), b.context.chosen(), b.left(), b.says(), b.undo()], habits = [b.line('whom'), b.line('settings')]; b.leave(); const look = b.rows().length;
      b.reopen(); const opened = [b.wish(), b.context.chosen(), b.left(), b.says(), b.document.activeElement === b.one('[data-form-line="about"] > summary')], same = b.rows().length; return {first, habits, look, opened, same, again: (await open('document', {tab: 'B'})).wish()};
    """)
    assert out["first"] == ["", [], "You wrote something here today.", "Ready: one request. Press “Generate video”. Nothing is published.", False]
    # For whom and how are habits of the reader. They stand in the lines.
    assert out["habits"] == ["General, Expert · Understand", "1 to 2 min · Explanation"]
    assert out["look"] == out["same"] == 1
    # The button is gone. The keyboard is on the next line, where a phone shows no keys of its own over what came back.
    assert out["opened"] == ["Only what an owl eats.", ["Apples"], None, "This is what you left here.", True]
    assert out["again"] == "Only what an owl eats."


def test_what_was_opened_is_not_read_again_and_a_result_brings_nothing_of_the_form_along():
    out = run("""
      const a = await open('video'); a.ask('Mine'); a.topic('t1'); await wait(300); const b = await open('video', {tab: 'B'}); b.reopen(); b.elsewhere(); const says = b.says(); b.sheet.take({wish: 'Of a result'}, 'Filled in.'); return [says, b.wish(), b.context.chosen()];
    """)
    assert out == ["This is what you left here.", "Of a result", []]


def test_several_forms_that_were_left_come_one_after_the_other():
    out = run("""
      for (const [tab, wish] of [['A', 'Oldest.'], ['B', 'Older.'], ['C', 'Newest.']]) { const p = await open('video', {tab}); p.ask(wish); await wait(300); }
      const d = await open('audio', {tab: 'D'}), seen = []; for (let i = 0; i < 4; i += 1) { d.reopen(); seen.push(d.wish()); } d.ask('Mine now.'); await wait(300); return {seen, order: d.rows().map(row => row.wish), line: d.left()};
    """)
    assert out == {"seen": ["Newest.", "Older.", "Oldest.", "Newest."], "order": ["Mine now.", "Older.", "Oldest."], "line": "You wrote something here today."}


def test_the_oldest_forms_go_when_there_is_no_room_and_the_page_says_so_before():
    out = run("""
      const notes = []; let first;
      for (let i = 1; i <= 21; i += 1) { const p = await open('video', {tab: String(i)}); first ||= p; const before = p.one('[data-form-kept]').textContent; p.ask(`Wish ${i}`); p.leave(); if ([1, 20, 21].includes(i)) notes.push(before, p.one('[data-form-kept]').textContent); }
      first.elsewhere(); const lost = [first.wish(), first.one('[data-form-kept]').textContent]; const kept = first.rows().map(row => row.wish);
      first.ask('Wish 1, again'); first.leave(); return {notes, kept, lost, after: [first.rows()[0].wish, first.rows().length]};
    """)
    calm, tight = "Kept in this browser until you clear it.", "Kept in this browser. There is room for 20 forms at most: a new one can push the oldest one out."
    # The page says it before the first letter of the form that is one too many.
    assert out["notes"] == [calm, calm, calm, tight, tight, "Kept in this browser. There was no room for all forms, so the oldest one is gone."]
    assert out["kept"] == [f"Wish {number}" for number in range(21, 1, -1)]
    # The page whose form went still has the words, and does not say that they are kept.
    assert out["lost"] == ["Wish 1", "Not kept any more: another page deleted it, or needed the room. It is kept again as soon as you change something."]
    assert out["after"] == ["Wish 1, again", 20]


def test_a_form_that_only_a_link_filled_in_never_takes_the_place_of_words():
    out = run("""
      const a = await open('topic'); a.ask('Wish zero'); a.leave();
      for (let i = 0; i < 9; i += 1) { const p = await open('document', {link: `mode=topic&id=t${i % 2 + 1}`}); p.leave(); }
      const z = await open('document'); return {wishes: z.rows().map(row => row.wish).filter(Boolean), all: z.rows().length, note: z.one('[data-form-kept]').textContent};
    """)
    assert out == {"wishes": ["Wish zero"], "all": 6, "note": "Kept in this browser until you clear it."}


def test_a_form_without_words_goes_first_when_the_browser_is_full():
    """It is newer than the one with words, and there is room for all but one."""
    out = run("""
      const old = await open('topic', {tab: 'A'}); old.ask('Old words'); old.leave(); const bare = await open('document', {tab: 'B', link: 'mode=topic&id=t1'}); bare.leave();
      const p = await open('document', {tab: 'C'}); p.ask('x'.repeat(1000)); p.leave(); const room = 1.5 * 1024 * 1024 - stored[NAME].length;
      p.ask('x'.repeat(1000 + room + 50)); p.leave(); return p.rows().map(row => row.wish.slice(0, 9));
    """)
    assert out == ["x" * 9, "Old words"]


def test_very_long_forms_go_one_by_one_when_the_browser_is_full():
    out = run("""
      for (const tab of 'ABCDEFG') { const p = await open('document', {tab}); p.ask(tab + '\u0001'.repeat(50000)); p.leave(); } const p = await open('document', {tab: 'H'}); return [p.rows().map(row => row.wish[0]).join(''), p.one('[data-form-kept]').textContent];
    """)
    assert out[0] == "GFEDC"  # five of them have room


@pytest.mark.parametrize(("at", "said"), [("new Date().toISOString()", "today"), ("'gone'", "before"), ("undefined", "before"), ("new Date(new Date().getFullYear(), new Date().getMonth() < 6 ? 11 : 0, 28, 12).toISOString()", "on (January|December) 28"),
                                          ("new Date(new Date().getFullYear() - 2, 11, 28, 12).toISOString()", r"on December 28, 20\d\d")])
def test_the_line_says_when_it_was(at, said):
    out = run(f"const at = {at}; stored[NAME] = JSON.stringify({{forms: [{{id: 'a', at, wish: 'W'}}]}}); return (await open('video')).left();")
    assert re.fullmatch(rf"You wrote something here {said}\.", out)


def test_the_form_is_kept_a_moment_after_the_last_letter_and_at_once_when_the_reader_leaves():
    out = run("""
      const p = await open('video'), wish = () => p.mine()?.wish ?? null; p.ask('A'); await wait(200); const early = p.kept(); p.ask('AB'); await wait(200); const typing = p.kept(); await wait(60); const kept = wish();
      p.ask('ABC'); p.leave(); const left = wish(); p.ask('ABCD'); p.document.visibilityState = 'hidden'; p.document.dispatchEvent(new p.page.Event('visibilitychange')); return {early, typing, kept, left, hidden: wish()};
    """)
    assert out == {"early": None, "typing": None, "kept": "AB", "left": "ABC", "hidden": "ABCD"}


@pytest.mark.parametrize("how", ["throws", "says nothing"])
def test_a_browser_that_keeps_nothing_is_named_and_no_word_is_lost_when_it_keeps_again(how):
    out = run(f"const how = {json.dumps(how)};" + """
      const p = await open('video'), first = p.one('[data-form-kept]').textContent; p.ask('First'); await wait(300); refuses = how; p.ask('Mine'); await wait(300); const refused = p.one('[data-form-kept]').textContent;
      refuses = false; p.set('length', 'short'); await wait(300); return {first, refused, later: p.one('[data-form-kept]').textContent, wish: p.mine().wish, forms: p.rows().length};
    """)
    kept = "Kept in this browser until you clear it."
    assert out == {"first": kept, "refused": "This browser does not keep the form. Stay on this page until you are done.", "later": kept, "wish": "Mine", "forms": 1}


def test_a_page_from_the_memory_of_the_browser_keeps_its_words_when_only_the_tab_forgets():
    assert run("const p = await open('video'); p.ask('Mine'); await wait(300); delete tabs.A[NAME]; p.from_memory(); return p.wish();") == "Mine"


def test_a_page_that_comes_back_from_the_memory_of_the_browser_keeps_its_words_without_a_store():
    assert run("refuses = 'throws'; const p = await open('video'); p.ask('Mine'); await wait(300); p.from_memory(); return p.wish();") == "Mine"


def test_clear_empties_the_whole_form_and_undo_brings_it_back():
    out = run("""
      const p = await open('document'), fresh = p.read(), at = () => p.document.activeElement === p.one('[data-form-wish]'); p.type('[data-form-title]', 'Mine'); p.ask('Be brief.'); p.set('format', 'rst'); p.press('[data-form-standard]'); p.press('[data-form-audience="expert"]'); p.topic('t1'); const full = p.read();
      p.press('[data-form-clear]'); const empty = p.read(), says = p.says(), keyboard = at(), stored = p.rows().length, line = p.left(), next = (await open('document', {tab: 'B'})).read();
      p.press('[data-form-undo]'); const there = [at(), p.undo(), p.left(), p.rows().length], {whom, set, standard} = (await open('document', {tab: 'C'})).read(); return {fresh, full, empty, says, keyboard, stored, line, next, habits: {whom, set, standard}, back: p.read(), again: p.says(), there, later: (await open('document')).read()};
    """)
    # The next form is as new too: the settings are not chosen any more. After "Undo" they are.
    assert out["empty"] == out["next"] == out["fresh"]
    assert out["habits"] == {name: out["full"][name] for name in ("whom", "set", "standard")} != {name: out["fresh"][name] for name in ("whom", "set", "standard")}
    assert out["back"] == out["later"] == out["full"] != out["empty"]
    assert (out["says"], out["keyboard"], out["stored"], out["line"], out["again"]) == ("The form is empty again. Press Undo to get it back.", True, 0, None, "Everything is back.")
    # The button is gone, so the keyboard goes on in the form.
    assert out["there"] == [True, False, None, 1]


def test_the_second_press_of_a_double_click_clears_nothing_and_leaves_the_keyboard_where_it_was():
    """The first press can move the line: *Copy request* ends a question, and *Clear* slides under the mouse."""
    out = run("""
      const p = await open('document'); p.ask('Be brief.'); const clear = p.one('[data-form-clear]');
      const send = (type, detail) => { const event = Object.assign(new p.page.Event(type, {bubbles: true, cancelable: true}), {detail}); clear.dispatchEvent(event); return [p.wish(), event.defaultPrevented]; };
      return [send('mousedown', 2), send('click', 2), send('mousedown', 1), send('click', 1)];
    """)
    assert out == [["Be brief.", True], ["Be brief.", False], ["Be brief.", False], ["", False]]


def test_clear_empties_the_form_of_this_tab_and_nothing_that_the_reader_does_not_see():
    out = run("""
      const v = await open('video', {tab: 'B'}); v.press('[data-generation-context-tab="prompt"]'); v.type('[data-generation-context-prompt]', 'Of another tab'); await wait(300);
      const t = await open('topic'); t.ask('Mine'); t.topic('t1'); t.press('[data-form-clear]'); const left = /"(?:Mine|t1)"/.test(stored[NAME]), offered = [t.wish(), t.context.chosen(), t.left()];
      t.ask('After that'); await wait(300); t.press('[data-form-undo]'); const kept = t.rows().map(row => row.wish || row.about.media.prompt), back = [t.wish(), t.context.chosen(), t.undo()]; t.reopen(); return {left, offered, kept, back, next: t.wish()};
    """)
    # Whole values are looked for: the identifier of a form is made by chance and can have "t1" in it.
    # What was typed after "Clear" is not lost either.
    assert out == {"left": False, "offered": ["", [], "You wrote something here today."], "kept": ["Mine", "After that", "Of another tab"], "back": ["Mine", ["Apples"], False], "next": "After that"}


def test_what_was_left_can_be_deleted_and_undo_brings_it_back():
    """Without that, a line about old words would stand above the form until somebody opens and clears them."""
    out = run("""
      for (const [tab, wish] of [['A', 'Older.'], ['B', 'Newer.']]) { const p = await open('video', {tab}); p.ask(wish); await wait(300); }
      const p = await open('topic', {tab: 'C'}), at = selector => p.document.activeElement === p.one(selector), wishes = () => p.rows().map(row => row.wish); p.ask('Mine'); await wait(300);
      p.press('[data-form-delete]'); const first = [wishes(), p.left(), p.says(), p.wish()]; p.press('[data-form-delete]'); const second = [wishes(), p.left(), at('[data-form-line="about"] > summary')];
      p.press('[data-form-undo]'); const one = [wishes(), p.left(), p.says(), p.undo(), at('[data-form-open]')]; p.press('[data-form-undo]'); return {first, second, one, all: [wishes(), p.undo(), p.wish()]};
    """)
    line = "You wrote something here today."
    assert out == {"first": [["Mine", "Older."], line, "Deleted. Press Undo to get it back.", "Mine"], "second": [["Mine"], None, True],
                   "one": [["Mine", "Older."], line, "It is back.", True, True], "all": [["Mine", "Newer.", "Older."], False, "Mine"]}


@pytest.mark.parametrize(("press", "wishes"), [("open", ["Newer.", "Older."]), ("delete", ["Older."])])
def test_the_second_press_of_a_double_click_is_not_about_the_next_form(press, wishes):
    out = run(f"""
      for (const [tab, wish] of [['A', 'Older.'], ['B', 'Newer.']]) {{ const p = await open('video', {{tab}}); p.ask(wish); await wait(300); }}
      const p = await open('topic', {{tab: 'C'}}); for (const detail of [1, 2]) p.one('[data-form-{press}]').dispatchEvent(Object.assign(new p.page.Event('click', {{bubbles: true}}), {{detail}})); return [p.wish(), p.rows().map(row => row.wish)];
    """)
    assert out == ["Newer." if press == "open" else "", wishes]


def test_clear_can_be_pressed_twice_and_every_step_comes_back():
    out = run("""
      const p = await open('video'), says = []; p.press('[data-form-clear]'); says.push(p.says(), p.undo(), p.kept()); p.ask('Ten minutes of work'); p.press('[data-form-clear]'); p.press('[data-form-clear]'); says.push(p.says()); p.ask('N'); p.press('[data-form-clear]');
      p.press('[data-form-undo]'); const one = [p.wish(), p.undo()]; p.press('[data-form-undo]'); return {says, one, two: [p.wish(), p.undo(), p.left()], later: (await open('video', {how: 'reload'})).wish()};
    """)
    assert out == {"says": ["The form is empty already.", False, None, "The form is empty. Press Undo to get it back."], "one": ["N", True], "two": ["Ten minutes of work", False, "You wrote something here today."], "later": "Ten minutes of work"}


def test_clear_on_a_medium_takes_the_things_of_the_entry_too():
    """It is one form. What waits for the next entry does not stand on the page of a medium."""
    out = run("""
      const t = await open('topic'); t.topic('t1'); await wait(300); const v = await open('video'); v.press('[data-generation-context-none] input'); await wait(300); const before = [v.context.chosen(), v.rows().length]; v.press('[data-form-clear]'); return [before, v.says(), v.rows().length, (await open('topic')).context.chosen()];
    """)
    assert out == [[[], 1], "The form is empty again. Press Undo to get it back.", 0, []]


def test_undo_takes_no_word_away_that_was_typed_meanwhile():
    out = run("""
      const a = await open('video'); a.ask('Mine'); await wait(300); tabs.B = {...tabs.A}; const b = await open('audio', {tab: 'B'}); a.press('[data-form-clear]'); b.elsewhere(); const there = b.wish();
      // The other tab went on with the same form: both stay. And a letter that was typed right before the press is not lost.
      b.ask('Mine, and more'); await wait(300); a.ask('After'); a.press('[data-form-undo]'); const now = [a.wish(), a.says(), a.left()]; b.elsewhere(); a.ask('Mine again'); await wait(300); b.elsewhere(); return {there, now, other: b.wish(), kept: a.rows().map(row => row.wish)};
    """)
    assert out == {"there": "Mine", "now": ["Mine", "Everything is back.", "You wrote something here today."], "other": "Mine, and more", "kept": ["Mine again", "After", "Mine, and more"]}


def test_a_tab_whose_form_was_deleted_elsewhere_has_it_again_after_undo():
    assert run("""
      const a = await open('video'); a.ask('Mine'); await wait(300); const b = await open('topic', {tab: 'B'}); b.press('[data-form-delete]'); const gone = (await open('video', {how: 'reload'})).wish(); b.press('[data-form-undo]'); return [gone, (await open('video', {how: 'reload'})).wish()];
    """) == ["", "Mine"]


def test_what_comes_back_is_offered_although_this_tab_has_used_its_place():
    assert run("""
      const b = await open('video', {tab: 'B'}); b.ask('Mine'); await wait(300); const a = await open('topic'); a.press('[data-form-delete]'); b.ask('Mine still'); await wait(300); a.elsewhere(); a.reopen(); const opened = a.wish(); a.ask('');
      a.press('[data-form-undo]'); const now = [a.wish(), a.left()]; a.reopen(); return [opened, ...now, a.wish()];
    """) == ["Mine still", "", "You wrote something here today.", "Mine"]


def test_undo_brings_back_what_another_tab_went_on_with_as_a_form_of_its_own():
    out = run("""
      const a = await open('topic'); a.type('[data-form-title]', 'My title'); a.ask('Mine'); await wait(300); const b = await open('video', {tab: 'B'}); b.press('[data-form-delete]'); a.elsewhere(); a.ask('Mine, and more'); await wait(300);
      b.press('[data-form-undo]'); return a.rows().map(row => [row.title, row.wish]);
    """)
    assert out == [["My title", "Mine"], ["My title", "Mine, and more"]]


def test_undo_of_a_form_that_had_only_settings_offers_what_was_typed_meanwhile():
    out = run("""
      const p = await open('video'); p.set('length', 'short'); p.press('[data-form-clear]'); const cleared = p.read().set.length; p.ask('Later'); await wait(300); p.press('[data-form-undo]'); return [cleared, p.read().set.length, p.wish(), p.left()];
    """)
    assert out == ["standard", "short", "", "You wrote something here today."]


def test_a_message_of_what_is_being_made_is_not_written_over_by_the_form():
    assert run("""
      const p = await open('video'); p.ask('Mine'); p.sheet.say('Making it…', 'working'); p.press('[data-form-clear]'); const cleared = p.says(); p.press('[data-form-undo]'); return [cleared, p.says(), p.wish()];
    """) == ["Making it…", "Making it…", "Mine"]


@pytest.mark.parametrize("kept", ["{", "[]", "null", "7", '"text"', "{}", '{"forms": 7, "whom": "all", "set": 9}', '{"forms": [1, null, {}, "x", {"wish": "without a name"}, {"id": 3, "wish": "x"}]}',
                                  '{"forms": [{"id": "a", "at": 5, "wish": 7, "title": [], "whom": "all", "about": 5, "set": 9}]}',
                                  '{"whom": {"audiences": "expert", "purposes": [3], "skills": null}, "set": {"video": [1], "x": 1}, "forms": [{"id": "a", "about": {"media": [], "last": "media"}}]}',
                                  '{"set": {"video": {"length": "forever", "captions": "yes", "standard": 1, "gone": 4}}, "forms": [{"id": "a", "about": {"media": {"active": "x", "topic_ids": "t1", "url": 4}, "last": "media"}}]}'])
def test_a_damaged_entry_gives_an_empty_form(kept):
    out = run(f"const fresh = (await open('video')).read(); stored[NAME] = {json.dumps(kept)}; tabs.A[NAME] = 'a'; const p = await open('video'), now = p.read(); p.ask('Mine'); await wait(300); return {{fresh, now, wish: p.mine().wish}};")
    assert out["now"] == out["fresh"]
    assert out["wish"] == "Mine"


def test_a_choice_that_is_not_offered_any_more_is_left_out():
    assert run("""
      stored[NAME] = JSON.stringify({forms: [{id: 'a', wish: 'W', whom: {audiences: ['gone', 'expert'], purposes: ['gone'], skills: ['structure', 'gaps'], roles: []}, set: {video: {length: 'forever', style: 'lecture'}}, about: {media: {active: 'topic', topic_ids: ['gone']}, last: 'media'}}]}); tabs.A = {[NAME]: 'a'};
      const p = await open('video'), {whom, set, about} = p.read(); return [whom, set.length, set.style, about.active];
    """) == [{"audiences": ["expert"], "purposes": ["understand"], "skills": ["gaps"], "roles": []}, "standard", "lecture", ""]


def test_the_lines_say_what_is_chosen_and_only_what_was_changed_besides():
    out = run("""
      const p = await open('video'), lines = () => ['about', 'whom', 'settings', 'model'].map(p.line), verb = () => p.one('[data-form-line="about"] [data-form-verb]').textContent, first = [...lines(), verb()];
      p.topic('t1'); p.press('[data-form-audience="expert"]'); p.press('[data-form-skill="gaps"]'); p.set('aspect_ratio', '9:16'); p.set('captions'); const changed = [...lines(), verb()];
      p.set('aspect_ratio', '16:9'); p.set('captions'); p.set('style', 'comparison'); p.one('[data-generation-authority-label]').textContent = 'Another model'; await wait(5);
      const e = await open('topic'); e.topic('t1'); e.topic('t2'); const many = e.line('about'); return {first, changed, later: lines().slice(2), many, entry: e.line('settings')};
    """)
    assert out["first"] == ["Choose, or only write what you want", "General · Understand", "3 to 5 min · Explanation", "No model yet", "Choose"]
    assert out["changed"] == ["Apples", "General, Expert · Understand · Explain, Say what is not known", "3 to 5 min · Explanation · Tall 9:16 · no subtitles", "No model yet", "Change"]
    assert out["later"] == ["3 to 5 min · Comparison", "Another model"]
    assert (out["many"], out["entry"]) == ("Apples and 1 more", "Some detail")


def test_a_group_that_needs_a_choice_keeps_its_last_one_and_says_so():
    out = run("""
      const p = await open('audio'), note = () => p.one('[data-form-line="whom"] [data-form-note]').textContent; p.press('[data-form-audience="general"]'); const kept = [p.read().whom.audiences, note()];
      p.press('[data-form-audience="expert"]'); p.press('[data-form-audience="general"]'); const now = [p.read().whom.audiences, note()]; return [kept, now];
    """)
    assert out == [[["general"], "One of them stays chosen. Choose another one first."], [["expert"], ""]]


def test_no_task_and_no_role_are_said_and_only_a_medium_has_them():
    """The request of an entry always names one, so there the last tick stays. What a line says is what is sent."""
    out = run("""
      const said = []; for (const kind of ['audio', 'topic']) { const p = await open(kind); for (const at of ['skill="explain"', 'role="explainer"']) { p.press(`[data-form-${at}]`); said.push(p.line('whom')); } said.push([p.read().whom.skills, p.read().whom.roles]); } return said;
    """)
    assert out == ["General · Understand · no task", "General · Understand · no task · no role", [[], []], "General · Understand", "General · Understand", [["explain"], ["explainer"]]]


@pytest.mark.parametrize(("before", "after"), [
    ("", "{}"), ("Short", "Short. {}"), ("Short.", "Short. {}"), ("Why?", "Why? {}"), ("In parts:", "In parts: {}"), ("Two lines\\n", "Two lines. {}"), ("  ", "{}"),
])
def test_a_ready_sentence_is_added_and_taken_away_again(before, after):
    """The next press takes away this sentence and nothing else, wherever the reader wrote meanwhile."""
    name, sentence = WISHES[0]
    out = run(f"""
      const p = await open('video'), add = '[data-form-add="{sentence}"]', on = () => p.one(add).getAttribute('aria-pressed'); p.ask('{before}'); const first = on(); p.press(add); const added = [p.wish(), on()];
      p.ask(p.wish() + ' And more.'); p.press(add); return {{first, added, taken: [p.wish(), on()]}};
    """)
    assert (out["first"], out["added"]) == ("false", [after.format(sentence), "true"])
    assert out["taken"] == [f"{after.format('').strip()} And more.".strip(), "false"]


@pytest.mark.parametrize("words", ["for a in b:\\n    print(a)", "Two  spaces and\\n\\n  a list", "(as below)", "\u201cquoted\u201d", "\u65e5\u672c\u8a9e\u3067\u3002"])
def test_a_ready_sentence_leaves_the_words_of_the_reader_as_they_are(words):
    out = run(f"""
      const p = await open('video'), [first, second] = p.all('[data-form-add]').map(node => `[data-form-add="${{node.dataset.formAdd}}"]`); p.ask('{words}'); const typed = p.wish();
      p.press(first); p.press(second); p.press(first); p.press(second); return [typed, p.wish()];
    """)
    assert out[1].rstrip(".") == out[0].rstrip(".")


def test_every_ready_sentence_can_stand_beside_every_other_one():
    out = run("const p = await open('video'), adds = p.all('[data-form-add]').map(node => node.dataset.formAdd); for (const add of adds) p.press(`[data-form-add=\"${add}\"]`); const all = p.wish(); for (const add of adds) p.press(`[data-form-add=\"${add}\"]`); return [all, p.wish()];")
    assert out == [" ".join(text for _, text in WISHES), ""]


def test_a_phone_shows_the_rest_of_the_ready_sentences_at_a_press():
    out = run("""
      const p = await open('video'), late = p.all('[data-form-late]'), box = p.one('[data-form-more]').parentElement; const before = box.hasAttribute('data-form-all'); p.press('[data-form-more]');
      return [p.one('[data-form-more]').textContent, late.length, before, box.hasAttribute('data-form-all'), p.document.activeElement === late[0]];
    """)
    assert out == [f"Show {len(WISHES) - 3} more", len(WISHES) - 3, False, True, True]


def test_a_text_that_is_too_long_is_named_before_the_press_and_never_cut():
    out = run("""
      const p = await open('video'), room = () => { const node = p.one('[data-form-room]'); return [node.hidden, node.textContent]; }, said = [];
      for (const length of [3200, 3201, 4000, 4001, 5500]) { p.ask('x'.repeat(length)); said.push(room()); } const over = p.sheet.over(); p.ask('x'); p.type('[data-generation-context-prompt]', 'y'.repeat(6001));
      return {said, over: [over.by, over.field === p.one('[data-form-wish]')], text: [p.sheet.over().by, p.sheet.over().field === p.one('[data-generation-context-prompt]')], whole: p.read().about.prompt.length};
    """)
    assert out["said"] == [[True, ""], [False, "3,201 of 4,000 characters"], [False, "4,000 of 4,000 characters"], [False, "1 character too many. Nothing is cut."], [False, "1,500 characters too many. Nothing is cut."]]
    assert (out["over"], out["text"], out["whole"]) == ([1500, True], [1, True], 6001)


def test_spaces_at_the_ends_are_not_counted_because_they_are_not_sent():
    out = run("const p = await open('video'); p.ask(`  ${'x'.repeat(4000)}\\n \\n`); return [p.sheet.over(), p.one('[data-form-room]').textContent];")
    assert out == [None, "4,000 of 4,000 characters"]


def test_a_text_that_is_larger_than_any_form_is_not_kept_and_the_reader_is_told():
    assert run("const p = await open('video'); p.ask('ab'); await wait(300); p.ask('\\u0001'.repeat(300000)); await wait(300); return [p.mine().wish, p.one('[data-form-kept]').textContent.slice(0, 40)];") == ["ab", "This browser does not keep the form. Sta"]


def test_what_a_press_would_do_is_said_all_the_time():
    out = run("""
      let gap = 'Something is missing.', off = ''; const p = await open('audio', {missing: () => gap, away: () => off}), said = [p.says()], line = p.one('[data-studio-status-line]'); gap = ''; p.ask('x'); said.push(p.says());
      off = 'No voice here.'; p.one('[data-studio-status]').dispatchEvent(new p.page.Event('ai-learn-studio-status', {bubbles: true})); said.push(p.says(), line.hidden); gap = 'Missing again.'; p.ask(''); said.push(p.says(), line.hidden);
      off = 'No AI here.'; gap = 'No AI here. Copy it.'; p.ask('z'); said.push(p.says(), line.hidden); gap = ''; off = '';
      // What is being made is not interrupted, and the message of the last press stays until the reader changes something.
      p.sheet.say('Making it…', 'working'); p.ask('y'); said.push(p.says()); p.sheet.say('It is ready.', 'success'); p.one('[data-studio-status]').dispatchEvent(new p.page.Event('ai-learn-studio-status', {bubbles: true})); said.push(p.says()); return said;
    """)
    assert out == ["Something is missing.", "Ready: one request. Press “Generate audio”. Nothing is published.", "No voice here. You can copy the request.", True, "Missing again.", False, "No AI here. Copy it.", True, "Making it…", "It is ready."]


def test_the_same_sentence_is_said_once():
    """A screen reader says it again whenever it is written again, and the reader is typing."""
    out = run("""
      const p = await open('audio'), said = []; new p.page.MutationObserver(() => said.push(p.says())).observe(p.one('[data-generation-status-message]'), {childList: true});
      for (const words of ['a', 'ab', 'abc', '', 'a']) { p.ask(words); await wait(1); } return said;
    """)
    assert out == []
    out = run("""
      let gap = 'Missing.'; const p = await open('audio', {missing: () => gap}), said = []; new p.page.MutationObserver(() => said.push(p.says())).observe(p.one('[data-generation-status-message]'), {childList: true});
      p.ask('a'); await wait(1); gap = ''; p.ask('ab'); await wait(1); p.ask('abc'); await wait(1); return said;
    """)
    assert out == ["Ready: one request. Press “Generate audio”. Nothing is published."]


def test_a_link_begins_a_form_of_its_own():
    """*Create a video* on the page of the next topic: the wish for the last one does not go along, and is one press away."""
    out = run("""
      const link = 'mode=topic&id=t1', a = await open('video', {link}), fresh = [a.says(), a.left(), a.context.chosen(), a.rows().length]; a.topic('t2'); a.ask('Only this one.'); a.press('[data-form-audience="expert"]'); await wait(300);
      const seen = {}; for (const how of ['reload', 'back_forward']) { const p = await open('video', {link, how}); seen[how] = [p.context.chosen(), p.wish(), p.left()]; }
      const b = await open('video', {link}), next = [b.says(), b.left(), b.context.chosen(), b.wish(), b.line('whom')]; b.reopen(); return {fresh, seen, next, back: [b.context.chosen(), b.wish(), b.rows().length], gone: (await open('video', {link: 'mode=topic&id=gone'})).wish()};
    """)
    assert out["fresh"] == ["Filled in from the page you came from.", None, ["Apples"], 1]
    # The address of a page that is loaded again still has the link. The form is as it was.
    assert out["seen"] == {how: [["דבורים"], "Only this one.", None] for how in ("reload", "back_forward")}
    assert out["next"] == ["Filled in from the page you came from.", "You wrote something here today.", ["Apples"], "", "General, Expert · Understand"]
    assert out["back"] == [["דבורים"], "Only this one.", 2]
    # A link to a record that is not there brings nothing, and so changes nothing.
    assert out["gone"] == "Only this one."


def test_a_link_to_what_the_form_is_about_already_changes_nothing():
    out = run("""
      const link = 'mode=topic&id=t1', a = await open('video', {link}); a.ask('With a story.'); await wait(300); const b = await open('video', {link}); return [b.wish(), b.context.chosen(), b.rows().length, b.left(), b.says()];
    """)
    assert out == ["With a story.", ["Apples"], 1, None, "Ready: one request. Press “Generate video”. Nothing is published."]


@pytest.mark.parametrize("kind", ["whiteboard", "video", "audio", "document"])
def test_a_medium_can_begin_from_a_source_although_its_page_has_no_media(kind):
    out = run(f"const p = await open('{kind}', {{link: 'mode=source&id=s1'}}); return [p.context.chosen(), p.line('about'), p.says()];")
    assert out[0] == ["A Book"]
    assert "A Book" in out[1]
    assert out[2] == "Filled in from the page you came from."


@pytest.mark.parametrize("how", ["navigate", "prerender", None, "reload"])
def test_a_link_works_in_every_browser(how):
    """One loads the page before the press, one does not say how the reader came, and one that keeps nothing has only the address after a reload."""
    how = json.dumps(how)
    assert run(f"refuses = 'throws'; const p = await open('video', {{link: 'mode=topic&id=t1', how: {how}}}); return [p.context.chosen(), p.says()];") == [["Apples"], "Filled in from the page you came from."]


@pytest.mark.parametrize(("where", "link", "says", "state"), [
    ("https://site.example/explore.html", {"wish": "How do owls see?"}, "Filled in from the page you came from.", "idle"),
    ("https://other.example/", {"wish": "How do owls see?"}, "These words came with a link from another site. Read them before you send them.", "warning"),
    # A letter, a bookmark, or a site that does not say where the reader was.
    ("", {"wish": "How do owls see?"}, "These words came with a link. Read them before you send them.", "warning"),
    ("https://site.example.evil.example/", {"url": "https://example.org/owl"}, "These words came with a link from another site. Read them before you send them.", "warning"),
    ("https://other.example/", {"topic_ids": ["t1"]}, "Filled in from the link that you opened.", "idle"),
])
def test_the_page_says_whose_words_stand_in_the_form(where, link, says, state):
    """Anybody can write a link to a form. Its words are somebody else's, and the reader is the one who sends them."""
    about = {name: value for name, value in link.items() if name != "wish"}
    out = run(f"""
      const a = await open('topic', {{from: {json.dumps(where)}}});
      a.sheet.start(() => {{ const now = {json.dumps(link)}; if (now.wish) a.one('[data-form-wish]').value = now.wish; a.context.restore?.({{...a.context.snapshot(), ...{json.dumps(about)}}}); return true; }});
      return [a.says(), a.one('[data-generation-status-message]').dataset.state];
    """)
    assert out == [says, state]


def test_a_field_keeps_only_what_its_reader_can_see_and_says_what_it_took_out():
    out = run("""
      const p = await open('topic'), wish = p.one('[data-form-wish]'), line = () => { const node = p.one('.learn-field-note'); return node && !node.hidden ? [node.textContent, node.getAttribute('role')] : null; }, seen = [], others = []; wish.addEventListener('input', () => others.push(wish.value));
      wish.focus(); wish.setSelectionRange = (from, to) => { wish.selectionStart = from; wish.selectionEnd = to; };
      p.ask('Owls'); seen.push(line()); wish.selectionStart = 6; others.length = 0; p.ask('Ow\\u200b\\u{e0061}ls at night'); seen.push([wish.value, wish.selectionStart, line()], others.join());
      await wait(300); seen.push(p.mine().wish); p.ask('Owls at night.'); seen.push(line()); p.ask('Owls\\u00ad'); seen.push(line()[0]);
      // Half a word of an input method is left alone until it is whole.
      wish.value = 'O\\u200bw'; wish.dispatchEvent(Object.assign(new p.page.Event('input', {bubbles: true}), {isComposing: true})); seen.push(wish.value); wish.dispatchEvent(new p.page.Event('compositionend', {bubbles: true})); seen.push(wish.value);
      // What a language needs stays, and a tick is no text.
      p.ask('\\u0645\\u06cc\\u200c\\u062e'); seen.push([wish.value.length, line()]); p.press('[data-form-audience="expert"]'); seen.push(p.one('[data-form-audience="expert"]').checked);
      p.ask('Owls\\u00ad'); const there = line() !== null; p.press('[data-form-clear]'); seen.push([there, line()]); return seen;
    """)
    assert out == [None, ["Owls at night", 3, ["2 characters that nobody can see were taken out.", "status"]],
                   # Every other script that listens gets the clean words.
                   "Owls at night", "Owls at night", None, "1 character that nobody can see was taken out.",
                   "O\u200bw", "Ow", [4, None], True, [True, None]]


def test_a_pasted_text_is_read_before_it_is_in_the_field_and_is_an_input_of_the_reader():
    """Only so can the browser take it back with Ctrl+Z (``learn.form-paste-and-undo``)."""
    out = run("""
      const p = await open('topic'), wish = p.one('[data-form-wish]'), did = [], line = () => { const node = p.one('.learn-field-note'); return node && !node.hidden ? node.textContent[0] : ''; }; let can = true;
      const put = words => { wish.value = wish.value.slice(0, wish.selectionStart) + words + wish.value.slice(wish.selectionEnd); wish.selectionStart = wish.selectionEnd = wish.selectionStart + words.length; };
      p.document.execCommand = (how, _, words) => { did.push([how, words]); if (!can) return false; put(words); wish.dispatchEvent(new p.page.Event('input', {bubbles: true})); return true; }; wish.setRangeText = put; wish.setSelectionRange = (from, to) => { wish.selectionStart = from; wish.selectionEnd = to; };
      const give = (data, from, to, more = {}) => { wish.selectionStart = from; wish.selectionEnd = to; did.length = 0; const event = Object.assign(new p.page.Event('beforeinput', {bubbles: true, cancelable: true}), {data, inputType: 'insertFromPaste', ...more}); wish.dispatchEvent(event); return [event.defaultPrevented, did.slice(), wish.value, line()]; };
      p.ask('Mine'); const seen = [give('Owls', 0, 4), give('Ow\\u00adls', 0, 4)]; wish.dispatchEvent(new p.page.Event('compositionend', {bubbles: true})); seen.push(line()); await wait(1); wish.dispatchEvent(new p.page.Event('compositionend', {bubbles: true})); seen.push(line()); seen.push(give('\\u200b', 4, 4), give('\\u200b', 0, 4)); await wait(1); p.ask('\\u0645\\u06cc'); seen.push(give('\\u200c', 2, 2, {inputType: 'insertText'}), give('a\\u00ad', 2, 2, {isComposing: true}), give('a\\u00ad', 2, 2, {inputType: 'insertFromDrop'}));
      can = false; p.ask('Mine'); seen.push(give('Ow\\u00adls', 0, 4)); return seen;
    """)
    assert out == [
        [False, [], "Mine", ""],
        [True, [["insertText", "Owls"]], "Owls", "1"],
        # An input method ends right after its text, and the line stays. Later its end is news.
        "1", "",
        # Nothing is left to put in: the field says why nothing came.
        [True, [], "Owls", "1"],
        [True, [["delete", ""]], "", "1"],
        # A joiner needs the letter before it. Half a word and a dropped text are left to the browser.
        [False, [], "\u0645\u06cc", ""], [False, [], "\u0645\u06cc", ""], [False, [], "\u0645\u06cc", ""],
        # A browser that cannot do it still gets the text.
        [True, [["insertText", "Owls"]], "Owls", "1"],
    ]


def test_the_words_of_a_link_stay_until_the_reader_does_something():
    """The answer of the service comes a moment later. It must not wipe away what just happened."""
    out = run("""
      const p = await open('video', {link: 'mode=topic&id=t1'}); p.one('[data-studio-status]').dispatchEvent(new p.page.Event('ai-learn-studio-status', {bubbles: true})); const said = p.says(); p.ask('x'); return [said, p.says()];
    """)
    assert out == ["Filled in from the page you came from.", "Ready: one request. Press “Generate video”. Nothing is published."]


SAVED = """{at: '2026-12-20T09:00:00.000Z', title: 'Old title', wish: 'Old wish', whom: {audiences: ['expert']}, about: {active: 'topic', topic_ids: ['t1'], source_ids: []}, set: {depth: 'deep'}}"""


def test_a_form_that_an_earlier_version_saved_is_offered_too():
    out = run(f"const saved = {SAVED};" + """
      const t = await open('topic', {saved}), first = [t.wish(), t.left().replace(/, 2026/, ''), t.kept()]; t.reopen(); const opened = [t.read().title, t.wish(), t.context.chosen(), t.line('whom'), t.line('settings'), t.left(), t.old()];
      return {first, opened, later: (await open('topic')).read().title};
    """)
    assert out["first"] == ["", "You saved a form here on December 20.", None]
    # From now on it is a form like every other one.
    assert out["opened"] == ["Old title", "Old wish", ["Apples"], "Expert · Understand", "Much detail", None, None]
    assert out["later"] == "Old title"


def test_a_form_that_an_earlier_version_saved_stays_where_it_is_as_long_as_there_is_no_room():
    assert run(f"const t = await open('topic', {{saved: {SAVED}}}); refuses = 'throws'; t.reopen(); return [t.wish(), t.old() !== null];") == ["Old wish", True]


def test_a_form_that_an_earlier_version_saved_is_not_lost_when_another_one_is_begun_or_cleared():
    out = run(f"const saved = {SAVED};" + """
      const t = await open('topic', {saved}); t.ask('New wish'); await wait(300); const line = () => t.left()?.slice(0, 21), first = [line(), t.old() !== null]; t.press('[data-form-clear]'); const cleared = [line(), t.old() !== null, t.rows().length]; t.press('[data-form-undo]');
      t.press('[data-form-delete]'); const deleted = [t.left(), t.old(), t.wish()]; t.press('[data-form-undo]'); const back = [t.wish(), line(), t.old(), t.rows().map(row => row.wish)]; t.reopen(); return {first, cleared, deleted, back, last: [t.wish(), t.read().title]};
    """)
    assert out == {"first": ["You saved a form here", True], "cleared": ["You saved a form here", True, 0], "deleted": [None, None, "New wish"],
                   "back": ["New wish", "You wrote something h", None, ["New wish", "Old wish"]], "last": ["Old wish", "Old title"]}


def test_the_settings_of_an_earlier_result_take_nothing_away():
    out = run("""
      const p = await open('video'); p.ask('Mine'); p.set('length', 'short'); p.sheet.take({wish: 'Of the result', set: {length: 'deep'}, whom: {audiences: ['expert']}, about: {active: 'topic', topic_ids: ['t2']}}, 'It is there again.'); const now = [p.wish(), p.read().set.length, p.context.chosen(), p.says(), p.left()];
      p.reopen(); return {now, back: [p.wish(), p.read().set.length, p.line('whom'), p.context.chosen()]};
    """)
    assert out == {"now": ["Of the result", "deep", ["דבורים"], "It is there again.", "You wrote something here today."], "back": ["Mine", "short", "General · Understand", []]}


def test_a_field_is_brought_into_sight_with_its_tab_and_its_line():
    out = run("""
      const p = await open('video'), at = selector => p.document.activeElement === p.one(selector), url = '[data-generation-context-url]'; p.topic('t1'); p.all('details').forEach(node => { node.open = false; });
      p.sheet.show(url); const address = [at(url), p.one('[data-form-line="about"]').open]; p.sheet.show('[data-form-role="skeptic"]'); const role = [at('[data-form-role="skeptic"]'), p.one('.learn-form-more').open]; p.sheet.show('[data-gone]'); return {address, role, chosen: p.context.chosen()};
    """)
    # A look at another tab chooses nothing.
    assert out == {"address": [True, True], "role": [True, True], "chosen": ["Apples"]}


def test_a_line_that_a_press_opens_comes_into_sight():
    """How far it is moved is up to the browser (``learn.form-line-in-sight``). Here: when, and only then."""
    out = run("""
      const told = []; for (const wide of [true, false]) {
        const p = await open('video', {wide}); for (const node of p.all('details')) node.scrollIntoView = how => told.push([node.dataset.formLine ?? 'more', how.block, how.behavior]);
        await wait(5); p.page.press('[data-form-line="whom"] > summary'); told.push('now'); await wait(5); p.page.press('.learn-form-more > summary'); await wait(5); p.page.press('[data-form-line="whom"] > summary'); p.sheet.show('[data-generation-context-url]'); await wait(5);
      } return told;
    """)
    # Nothing moves as the page opens, when a line is closed, or when a script opens it: then the keyboard brings its field into sight.
    # The page of the test answers every question about its window with `wide`, also whether the reader wants little motion.
    assert out == ["now", ["whom", "nearest", "auto"], ["more", "nearest", "auto"], "now", ["whom", "nearest", "smooth"], ["more", "nearest", "smooth"]]


def test_enter_in_a_field_sends_nothing():
    """A browser sends a form at Enter in a field of one line, and also on a tick and on a choice. Only the button may do that."""
    out = run("""
      const p = await open('document'), key = (selector, name, more = {}) => { const event = Object.assign(new p.page.Event('keydown', {bubbles: true}), {key: name, ...more}); p.one(selector).dispatchEvent(event); return event.defaultPrevented; };
      return [key('[data-form-title]', 'Enter'), key('[data-generation-context-url]', 'Enter'), key('[data-form-title]', 'a'), key('[data-form-wish]', 'Enter'), key('[data-generation-submit]', 'Enter')];
    """)
    assert out == [True, True, False, False, False]


def test_enter_on_a_tick_or_a_choice_does_what_a_press_does():
    out = run("""
      const p = await open('video'), enter = (selector, more = {}) => { const event = Object.assign(new p.page.Event('keydown', {bubbles: true}), {key: 'Enter', ...more}); p.one(selector).dispatchEvent(event); return event.defaultPrevented; };
      const captions = '[data-form-setting="captions"]', short = '[data-form-setting="length"][value="short"]', seen = [enter(captions), p.read().set.captions, enter(short), p.read().set.length];
      // A key that is held down is one press.
      return [...seen, enter(captions, {repeat: true}), p.read().set.captions];
    """)
    assert out == [True, False, True, "short", True, False]


def test_the_other_kinds_are_in_sight_on_a_wide_screen_and_one_line_on_a_phone():
    assert run("const wide = await open('video'), phone = await open('video', {wide: false}); return [wide, phone].map(p => p.one('[data-form-line=\"kinds\"]').open);") == [True, False]


def test_the_settings_of_a_section_are_read_and_written_and_not_kept_here():
    """The form of a section keeps nothing itself: its script stores the settings with the draft."""
    out = run("""
      const page = new Page(pages.section), window = {}, ctx = vm.createContext({window, document: page.document, console}); vm.runInContext(fs.readFileSync(`${dir}/create-form.js`, 'utf8'), ctx);
      const root = page.document.querySelector('[data-section-ai-settings]'), sheet = window.AI_LEARN_FORM.answers(root), first = sheet.read(); sheet.write({wish: 'Short.', set: {depth: 'deep'}, whom: {audiences: ['expert']}});
      const now = sheet.read(); sheet.write(sheet.first); return {first, now, back: sheet.read(), stored: Object.keys(stored)};
    """)
    assert out["first"] == out["back"] == {"title": "", "wish": "", "standard": False, "set": {"depth": "balanced"}, "about": {},
                                           "whom": {"audiences": ["general"], "purposes": ["understand"], "skills": ["explain"], "roles": ["explainer"]}}
    assert (out["now"]["wish"], out["now"]["set"], out["now"]["whom"]["audiences"]) == ("Short.", {"depth": "deep"}, ["expert"])
    assert out["stored"] == []


def test_a_text_that_waits_in_a_medium_is_there_after_a_way_over_an_entry():
    """Only the last choice comes along. What waits in a field of the medium stays there."""
    out = run("""
      const text = '[data-generation-context-prompt]', d = await open('document'); d.type(text, 'A long text of mine.'); d.topic('t1'); d.leave();
      const t = await open('topic'); t.topic('t2'); t.leave();
      const back = await open('document'), seen = [back.one(text).value, back.context.chosen()]; back.press('[data-generation-context-tab="source"]'); back.press('[data-generation-context-record][value="s1"]'); back.leave();
      const again = await open('document'); return {seen, then: [again.one(text).value, again.context.chosen()], forms: again.rows().length};
    """)
    assert out == {"seen": ["A long text of mine.", ["דבורים"]], "then": ["A long text of mine.", ["A Book"]], "forms": 1}


def test_words_for_one_field_from_two_forms_stay_both():
    """The text of an entry comes into the field where a text of the medium waits. That one is a form of its own then, once."""
    out = run("""
      const text = '[data-generation-context-prompt]', d = await open('document'); d.type(text, 'Of the document.'); d.leave();
      const t = await open('topic'); t.type(text, 'Of the topic.'); t.leave();
      const back = await open('document'), seen = [back.one(text).value, back.left(), back.rows().length]; back.leave(); const twice = (await open('document')).rows().length;
      back.reopen(); return {seen, twice, spare: back.one(text).value, entry: (t.rows().find(row => row.about.entry)).about.entry.prompt};
    """)
    assert out == {"seen": ["Of the topic.", "You wrote something here today.", 2], "twice": 2, "spare": "Of the document.", "entry": "Of the topic."}


def test_a_medium_says_that_it_takes_one_of_many_things():
    out = run("""
      const only = p => !p.one('[data-form-only]').hidden, t = await open('topic'); t.topic('t1'); t.leave(); const one = only(await open('video')); t.topic('t2'); t.leave();
      const v = await open('video'), many = [only(v), v.context.chosen()]; v.topic('t1'); v.leave(); return {one, many, chosen: only(v), later: only(await open('video')), entry: (await open('topic')).context.chosen()};
    """)
    assert out == {"one": False, "many": [True, ["דבורים"]], "chosen": False, "later": False, "entry": ["Apples", "דבורים"]}
