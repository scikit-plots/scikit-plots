"""Making a topic, a source, an open problem, a skill or a topic prompt (``record-generation.js``), run in Node on the real templates.

The page, the disk and the AI service are those of ``test_media_generation_js.py``. The requests are held letter by letter in
``tools/maint_tools/docs_stack_ui_data/cases/learn-requests.json``, and sending a draft is tested in ``test_studio_status_js.py``.
"""

from __future__ import annotations

import json
import re
import subprocess

import pytest

from .._form import KINDS, form_kind
from .test_draft_store_js import BROWSER
from .test_media_generation_js import HARNESS, HERE, NODE, SOURCES, TOPICS, jinja2

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

ENTRIES = [kind for kind, row in KINDS.items() if row["group"] == "entry"]
#: An answer of the model that every kind takes.
WRITER = """
const written = {title: 'About owls', summary: 'They hunt at night.', description: 'What it does.', instruction: 'Ask first.', domains: ['Birds!'], sections: [{id: 'summary', title: 'Summary', body: 'They fly.'}]};
service = async () => reply({choices: [{message: {content: JSON.stringify(written)}, finish_reason: 'stop'}]});
"""


#: What the site of these tests chose in ``ai_learn_look_further``.
SEARCHES = [{"name": "Films", "url": "https://films.example/?q={title}"}, {"name": "Birds", "url": "https://birds.example/{title}"}]


#: The other parts of a topic: what a site has as prompts and skills. The registry writes the real ones (``_pages._writable_parts``).
PARTS = [{"id": "knowledge-gaps" if title == "Gaps" else f"part-{number}", "title": title, "description": f"About {title}.", "generation": {"mode": "chat", "workflow_id": "learn.section-generation.v2", "skill": f"topic-prompt:part-{number}", "agent": "learning-section-agent", "instruction": f"Write {title}."}}
         for number, title in enumerate(("For beginners", "Glossary", "Gaps", "Uses", "Limits", "Numbers", "Next", "Myths"), 1)]


def page(kind, topics=TOPICS):
    """The page of one kind, written by the real templates."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    rows = [{"kind": group, "mark": "0" * 16, **row} for group, records in (("topic", topics), ("source", SOURCES)) for row in records]
    payload = {"site_id": "site", "revision": "r1", "topics": rows[:len(topics)], "sources": rows[len(topics):], "others": [{"id": "q1", "title": "Why do owls hoot?"}] if kind == "source" else [],
               "parts": PARTS if kind == "topic" else []}
    return env.get_template("learn/record-generation.html").render(
        form=form_kind(kind), site_id="site", revision="r1", runtime="https://ai.example", topics=topics, sources=SOURCES, payload=json.dumps(payload),
        searches=SEARCHES, searches_json=json.dumps(SEARCHES), learn_explore={"records": "_static/learn-records.js?v=1", "new": {"source": "sources/new.html"}})


def run(story, setup=WRITER, topics=TOPICS):
    pages = json.dumps({kind: page(kind, topics) for kind in ENTRIES})
    harness = HARNESS.replace("'draft-store', 'media-generation'", "'text', 'text-generation-ui', 'draft-store', 'publication-box', 'section-request', 'entry-draft', 'draft-parts', 'explore', 'look-further', 'record-generation'")
    code = (BROWSER + (HERE / "_page.js").read_text(encoding="utf-8") + f"const pages = {pages};" + harness + setup + "\n(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


EMPTY = "Write what you want, or choose what it is about."
ADDRESS = "This address does not work here. Use a public one that begins with https, without a password and without a part after #."


@pytest.mark.parametrize(
    ("kind", "change", "text", "focus"),
    [
        *((kind, "", EMPTY, "[data-form-wish]") for kind in ENTRIES if kind != "source"),
        ("topic", "p.about('address', 'https://example.org/a')", "The AI does not open the address. Write what you want, or choose something more.", "[data-form-wish]"),
        ("topic", "p.set('wish', 'x'); p.about('address', 'http://example.org/a')", ADDRESS, "[data-generation-context-url]"),
        ("source", "", "A source needs its address. Enter it.", "[data-generation-context-url]"),
        ("source", "p.about('address', 'https://user:key@example.org/')", ADDRESS, "[data-generation-context-url]"),
        ("source", "p.about('address', 'https://example.org/a')", "The AI does not open the address. Enter the text of the source, or your notes.", "[data-generation-context-prompt]"),
        ("skill", "p.set('wish', 'x'.repeat(6001))", "This is 1 character too long. Shorten what you wrote.", "[data-form-wish]"),
        ("problem", "p.about('text', 'x'.repeat(13500))", "This is 1,500 characters too long. Shorten what you wrote.", "[data-generation-context-prompt]"),
    ],
)
def test_what_is_missing_is_said_before_the_press_and_after_it(kind, change, text, focus):
    """The keyboard goes to the field that has to change, and the line around it opens."""
    out = run(f"const p = await open('{kind}', {{about: []}}); {change}; const before = p.says(); await p.press(); return [before, p.says(), log.length, entries().length, p.at({json.dumps(focus)})];")
    assert out == [text, f"Nothing was sent. {text}", 0, 0, True]


def test_without_a_service_or_a_model_the_reason_is_named_and_the_request_can_be_copied():
    out = run("""
      const p = await open('topic', {model: ''}), model = p.says(); await p.press(); const first = [model, p.at('[data-generation-authority-open]')];
      const q = await open('topic', {model: '', chat: ''}), none = q.says(); await q.press(); const second = [none, q.at('[data-generation-copy-request]')];
      q.page.press('[data-generation-copy-request]'); await tick(); return {first, second, says: q.says(), copied: JSON.parse(copied[0]).contract, sent: log.length};
    """)
    assert out["first"] == ["No model is chosen. Choose a model.", True]
    assert out["second"] == ["This site has no AI service. Copy the request, and use it with any AI.", True]
    assert (out["says"], out["copied"], out["sent"]) == ("The request is copied. Nothing was sent. Paste it into any AI.", "scikitplot-chat-v1", 0)


def test_more_things_than_a_request_can_take_are_named_and_never_left_out_silently():
    """The line above the button says what the AI gets. Twenty things go along, and 32,000 characters."""
    rows = [{"id": f"m{n}", "title": f"Topic number {n}", "summary": "word " * 200} for n in range(30)]
    out = run("""
      const p = await open('topic', {about: []}), pick = n => p.about('topic', `m${n}`), said = [p.says()]; for (let n = 0; n < 20; n += 1) pick(n); said.push(p.says()); pick(20); said.push(p.says()); pick(21); said.push(p.says()); await p.press(); said.push(p.says(), p.at('[data-generation-context-tab="topic"]'));
      p.page.press('[data-generation-copy-request]'); await tick(); said.push(p.says()); pick(20); pick(21); p.about('text', 'x'.repeat(12000)); said.push(p.says()); return {said, sent: log.length, copied: copied.length};
    """, topics=rows)
    ready = "Ready: one request. Press “Generate draft”. Nothing is published."
    assert out["said"][:3] == [EMPTY, ready, "The AI takes 20 topics and sources at once. Take 1 of them away."]
    assert out["said"][3:7] == ["The AI takes 20 topics and sources at once. Take 2 of them away.", "Nothing was sent. The AI takes 20 topics and sources at once. Take 2 of them away.", True, "Nothing was copied. The AI takes 20 topics and sources at once. Take 2 of them away."]
    assert re.fullmatch(r"This is [1-9][\d,]* characters too long for one request\. Shorten your text, or take a topic or a source away\.", out["said"][7])
    assert (out["sent"], out["copied"]) == (0, 0)


@pytest.mark.parametrize("kind", ["topic", "problem", "source", "topic-prompt"])
def test_a_form_says_which_pages_will_show_the_new_entry(kind):
    """Only a topic and an open problem get such a link. Words, and a web address, are no page of this site."""
    out = run(f"const kind = {kind!r};" + """
      const p = await open(kind, {about: []}), line = p.one('[data-form-linked]'), says = () => line && !line.hidden ? line.textContent : null, seen = [says()];
      p.about('topic', 't1'); seen.push(says()); p.about('topic', 't2'); seen.push(says()); p.about('source', 's1'); seen.push(says()); for (const row of [['topic', 't1'], ['topic', 't2'], ['source', 's1']]) p.about(...row); seen.push(says());
      if (kind !== 'source') { p.about('text', 'Mine.'); seen.push(says()); } return {seen, later: await (async () => { const q = await open(kind, {about: [], tab: 'B', search: '?mode=topic&id=t1'}); const node = q.one('[data-form-linked]'); const said = node && !node.hidden ? node.textContent : null; q.close(); const r = await open(kind, {about: [], tab: 'B', again: 'reload'}); const back = r.one('[data-form-linked]'); return [said, back && !back.hidden ? back.textContent : null]; })()};
    """)
    if kind in {"source", "topic-prompt"}:
        assert set(out["seen"]) == {None}
        assert out["later"] == [None, None]
        return
    one = "When it is published, it is linked with “Step size”, and that page shows it."
    assert out["seen"] == [None, one, "When it is published, it is linked with “Step size” and “Adım büyüklüğü”, and those pages show it.",
                           "When it is published, it is linked with the 3 records that you chose, and their pages show it.", None, None]
    # A reader who comes from the page of a topic reads it at once, and after a reload again.
    assert out["later"] == [one, one]


def test_a_title_that_was_typed_stays():
    """The field says that an empty one gets a title. So one that is there is not replaced, and a draft of a topic that exists becomes a version of it."""
    out = run("const p = await open('topic'); p.set('title', '  Barn owl '); await p.press(); p.set('title', ''); await p.press(); return entries().map(row => [row.title, row.draft.title]);")
    assert out == [["Barn owl", "Barn owl"], ["About owls", "About owls"]]


@pytest.mark.parametrize("kind", ENTRIES)
def test_a_draft_keeps_how_it_was_made(kind):
    """The settings go into the draft, so that a review can tell them, and what the reader pasted is named and not shown."""
    out = run(f"""
      const p = await open('{kind}', {{about: ['topic', 't1']}}); p.about('address', 'https://example.org/a'); p.about('text', 'My notes.'); p.set('wish', 'Be brief.'); p.set('depth', 'deep'); p.set('strategy', 'critical'); p.set('include_review_questions', false);
      p.one('[data-form-role="skeptic"]').click(); await p.press(); const [row] = entries(); return {{says: p.says(), draft: row.draft, model: row.model, posts: log.filter(entry => entry.method === 'POST').length}};
    """)
    made = out["draft"]["provenance"]
    # The answer has the fields of every kind, so some have no place in this one.
    assert out["says"] == "AI draft ready for review. Nothing was written to the published catalog. The model also wrote something that is not in the draft. It stands below it. It is saved in this browser."
    assert (out["draft"]["title"], out["model"], out["posts"]) == ("About owls", "lab/small", 1)
    assert made["profile"] == {"audiences": ["general"], "purposes": ["understand"], "skills": ["explain"], "roles": ["explainer", "skeptic"], "depth": "deep"}
    assert made["advanced"] == {"strategy": "critical", "surface_evidence_gaps": True, "include_review_questions": False}
    assert (made["instructions"], made["own_notes"], made["context_ids"]) == ("Be brief.", True, ["t1"])
    # A part that is written later needs them, so they stay beside the draft in this browser. They never leave it.
    assert out["draft"].pop("local") == {"notes": "My notes.", "url": "https://example.org/a"}
    assert "My notes." not in json.dumps(out["draft"])


def test_a_question_that_found_nothing_comes_along_into_a_field_that_the_reader_sees():
    """*Explore a topic* gives it behind the #, which no server gets. An address goes only into the form of a source."""
    out = run("""
      const hash = '#idea=How+do+owls+see%3F&address=https%3A%2F%2Fexample.org%2Fowl', t = await open('topic', {about: [], hash}); t.close(); const s = await open('source', {about: [], hash});
      const long = await open('topic', {about: [], hash: '#idea=' + 'x'.repeat(5000)}); return [[s.get('wish'), s.get('address'), s.says()], [t.get('wish'), t.get('address')], long.get('wish').length, log.length];
    """)
    assert out == [["How do owls see?", "https://example.org/owl", "Filled in from the page you came from."], ["How do owls see?", ""], 600, 0]


def test_a_source_that_is_added_as_evidence_says_where_it_belongs():
    out = run("""
      const p = await open('source', {about: ['address', 'https://example.org/a'], search: '?subject=t1&section=summary'}); p.about('text', 'Its text.'); await p.press(); const gone = await open('source', {about: [], search: '?subject=t9&section=summary'});
      return {to: entries()[0].draft.suggested_attachment, asked: /This source may belong to: Step size · section summary/.test(log[0].body.context.page_text), url: entries()[0].draft.url, gone: gone.says()};
    """)
    assert out == {"to": {"subject_id": "t1", "section_id": "summary", "review_required": True}, "asked": True, "url": "https://example.org/a", "gone": out["gone"]}


def test_where_a_source_belongs_is_what_the_form_says_and_nothing_else():
    """*Add evidence* brings it, the form shows it with a tick, and the request and the draft name just that."""
    out = run("""
      const LINK = '?subject=t1&section=summary', row = p => (p.one('[data-context-part]').hidden ? '' : p.one('[data-context-part-said]').textContent), all = [];
      const make = async p => { p.about('address', 'https://example.org/' + log.length); p.about('text', 'Its text ' + log.length); const before = log.length; await p.press();
        const draft = entries().find(entry => entry.draft.url.endsWith(`/${before}`)).draft; all.push([row(p), p.line('about'), /This source may belong to: [^.]*/.exec(log[before].body.context.page_text)?.[0] ?? '', draft.suggested_attachment?.section_id ?? '']); };
      await make(await open('source', {about: [], search: LINK}));
      // Cleared: another source follows.
      const b = await open('source', {about: [], search: LINK}); b.page.press('[data-form-clear]'); await make(b);
      // The reader takes the topic away, or the tick.
      const c = await open('source', {about: [], search: LINK}); c.about('topic', 't1'); await make(c);
      const d = await open('source', {about: [], search: LINK}); d.one('[data-context-part] input').click(); await make(d);
      return all;
    """)
    said = "This source may belong to: Step size · section summary"
    assert out[0][2:] == [said, "summary"]
    assert "Step size · section summary" in out[0][0]
    assert out[0][1] == "Step size · section summary"
    assert [row[2:] for row in out[1:]] == [["", ""]] * 3
    assert "section" not in "".join(row[1] for row in out[1:])


def test_a_source_keeps_where_it_belongs_on_the_way_over_another_form():
    out = run("""
      const p = await open('source', {about: [], search: '?subject=t1&section=summary'}); p.close(); const t = await open('topic', {about: []}); t.set('wish', 'x'); t.about('topic', 't2'); t.close(); const back = await open('source', {about: []});
      const u = await open('topic', {about: []}); u.about('topic', 't1'); u.close(); return [back.line('about'), (await open('source', {about: []})).line('about')];
    """)
    # Whoever takes the topic away on the way takes its part away, too.
    assert out[0].startswith("Step size · section summary")
    assert "section" not in out[1]


def test_a_source_can_be_evidence_for_a_question():
    """An open problem is in no list of the form, so the tick is all that says it."""
    out = run("""
      const p = await open('source', {about: [], search: '?subject=q1&section=background'}); p.about('address', 'https://example.org/a'); p.about('text', 'Its text.'); await p.press();
      const gone = await open('source', {about: [], search: '?subject=nobody&section=background'}), odd = await open('source', {about: [], search: '?subject=q1&section=%3Cb%3E'});
      return [p.line('about'), /This source may belong to: [^.]*/.exec(log[0].body.context.page_text)[0], entries()[0].draft.suggested_attachment, odd.line('about'), gone.line('about')];
    """)
    assert out[:3] == ["Why do owls hoot? · section background", "This source may belong to: Why do owls hoot? · section background", {"subject_id": "q1", "section_id": "background", "review_required": True}]
    assert "<b>" not in out[3]
    # A record that this site does not have changes nothing.
    assert out[4] == out[0]


def test_a_form_of_an_earlier_version_is_offered():
    out = run("""
      const NAME = 'learn-record-studio:v3:site:topic'; store_[NAME] = JSON.stringify({saved_at: '2024-12-20T12:00:00.000Z', state: {title: 'Owls', brief: 'In short.', profile: {audiences: ['expert'], purposes: ['teach'], skills: [], roles: ['gone'], depth: 'concise'},
        advanced: {strategy: 'critical', surface_evidence_gaps: false, include_review_questions: true}, context: {active: 'prompt', topic_ids: ['t1', 't2'], source_ids: ['s1'], url: '', prompt: 'My notes'}}});
      const p = await open('topic', {about: []}), line = p.page.words('[data-form-left]'); p.page.press('[data-form-open]'); const read = ['title', 'wish', 'depth', 'strategy', 'surface_evidence_gaps', 'include_review_questions', 'text'].map(p.get); return [line, read, p.line('whom'), p.context.chosen()];
    """)
    assert out == ["You saved a form here on December 20, 2024. Open Delete", ["Owls", "In short.", "concise", "critical", False, True, "My notes"], "Expert · Teach", ["Step size", "Adım büyüklüğü", "A paper", "My notes"]]


ANSWER = "const answer = (content, finish = 'stop') => { service = async () => reply({choices: [{message: {content}, finish_reason: finish}]}); };"
READY = "AI draft ready for review. Nothing was written to the published catalog. It is saved in this browser."


@pytest.mark.parametrize("kind", ENTRIES)
def test_an_answer_in_plain_words_is_a_draft(kind):
    """The service that a new site starts with answers in words. So the first press on *Generate draft* always failed."""
    out = run(ANSWER + f"""
      const p = await open('{kind}', {{about: ['address', 'https://example.org/a']}}); p.about('text', 'Notes.'); p.set('wish', 'Owls'); answer('# Owls\\n\\nThey **hunt** at night.\\n\\n- <img src=x>'); await p.press();
      const says = p.says(), shown = p.one('[data-record-result-preview]'); p.page.press('[data-record-copy-result]'); await tick();
      return {{says, title: p.page.words('[data-record-result-title]'), shown: p.page.words('[data-record-result-preview]'), bold: shown.querySelectorAll('strong').length, img: shown.querySelectorAll('img').length, copied: copied[0], kept: entries().length, asked: log.at(-1).body.user_message}};
    """)
    assert (out["says"], out["title"], out["bold"], out["img"], out["kept"]) == (READY, "Owls", int(kind not in ("topic-prompt", "skill")), 0, 1)
    assert "They hunt at night." in out["shown"]
    assert "{" not in out["shown"]
    # The sentence that says what a skill is for is a line of a list, so it has no marks.
    assert out["copied"].replace("**", "").startswith("# Owls\n\n" + ("## What it is for\n\n" if out["bold"] == 0 else "") + "They hunt at night.")
    assert "JSON only" not in out["asked"]


def test_an_answer_without_words_leaves_the_form_as_it_was():
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Mine'); answer('  '); await p.press(); return [p.says(), p.get('wish'), entries().length, p.busy()];")
    assert out == ["Unable to generate draft: The AI runtime returned no text.", "Mine", 0, False]


EDIT = """
  const fields = () => p.page.document.querySelectorAll('[data-record-edit-part]'), form = p.one('[data-record-edit]'), shown = () => p.page.words('[data-record-result-preview]');
  const write = async (title, ...values) => { p.page.press('[data-record-edit-open]'); if (title !== null) form.elements.title.value = title; values.forEach((value, n) => { fields()[n].value = value; }); form.requestSubmit(); await tick(); };
"""


def test_an_answer_without_its_end_is_kept_and_cannot_be_sent_before_somebody_completed_it():
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      answer('# Owls\\n\\nThey hunt at', 'length'); await p.press(); const says = [p.says()];
      p.page.press('[data-publication-save]'); await tick(); says.push(p.page.words('[data-publication-box] [role=status]'));
      await write(null, 'They hunt at night.'); says.push(p.says(), shown()); p.page.press('[data-publication-save]'); await tick(); return {says, rows: entries().map(row => [row.cut, row.draft.summary, row.draft.provenance.authorship]), saved: p.page.words('[data-publication-box] [role=status]')};
    """)
    assert out["says"][0].startswith("The answer stopped at the length limit. Its end is missing. Complete it with Edit, or choose “Much detail”")
    assert out["says"][1].startswith("This draft is not sent. Its end is missing.")
    assert out["says"][2:] == ["Your changes are saved in this browser.", "They hunt at night."]
    assert out["rows"] == [[False, "They hunt at night.", "ai-assisted"]]
    assert out["saved"].startswith("Saved as ")


def test_a_draft_is_changed_in_plain_fields():
    out = run(ANSWER + "const p = await open('skill'); p.set('wish', 'x');" + EDIT + """
      answer('# Check\\n\\nChecks a claim.\\n\\n1. Read it.'); await p.press(); const says = [], first = p.page.words('[data-record-result-badge]');
      await write(null); says.push(p.says()); await write('Check it', 'Checks one claim.', ''); says.push(p.says(), form.hidden);
      fields()[1].value = '1. Read it.\\n2. Ask.'; form.requestSubmit(); await tick(); says.push(p.says(), form.hidden);
      const [row] = entries(); return {says, first, last: p.page.words('[data-record-result-badge]'), draft: [row.draft.title, row.draft.description, row.draft.instruction, row.title], count: entries().length};
    """)
    assert out["says"] == ["Nothing was changed.", "“Instruction” is empty. Write it first.", False, "Your changes are saved in this browser.", True]
    assert (out["first"], out["last"], out["count"]) == ("AI draft", "AI draft, changed by you", 1)
    assert out["draft"] == ["Check it", "Checks one claim.", "1. Read it.\n2. Ask.", "Check it"]


def test_an_open_edit_is_never_lost():
    """Its words are saved nowhere. So nothing replaces it but its own buttons."""
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      answer('# Owls\\n\\nThey hunt.'); await p.press(); p.page.press('[data-record-edit-open]'); fields()[0].value = 'Mine'; const says = [], before = log.length;
      const list = p.one('[data-generation-library-grid]'), named = text => list.querySelectorAll('button').find(node => node.textContent === text);
      for (const act of [() => p.press(), () => named('Open').click(), () => named('Delete…').click()]) { await act(); await tick(); says.push([p.says(), fields()[0].value, form.hidden]); }
      const away = p.one('[data-record-result-actions]').hidden;
      p.page.press('[data-publication-save]'); await tick(); says.push(p.page.words('[data-publication-box] [role=status]'));
      const sent = log.length - before; p.page.press('[data-record-edit-cancel]'); await tick(); return {says, sent, away, back: !p.one('[data-record-result-actions]').hidden, shown: shown(), hidden: form.hidden, count: entries().length};
    """)
    assert out["says"] == [["Save or cancel your edit first.", "Mine", False]] * 3 + ["Save or cancel your edit first."]
    assert (out["away"], out["back"]) == (True, True)
    assert (out["sent"], out["shown"], out["hidden"], out["count"]) == (0, "They hunt.", True, 1)


@pytest.mark.parametrize("deleted", [True, False])
def test_an_edit_whose_draft_changed_in_another_tab_becomes_a_draft_of_its_own(deleted):
    act = "other.page.press('[data-record-discard]');" if deleted else "other.page.press('[data-record-edit-open]'); other.one('[data-record-edit-part]').value = 'Theirs.'; other.one('[data-record-edit]').requestSubmit();"
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      answer('# Owls\\n\\nThey hunt.'); await p.press(); p.page.press('[data-record-edit-open]'); fields()[0].value = 'Mine.';
      const other = await open('topic', {tab: 'B'}); """ + act + """ await tick(); const left = entries().length, open_ = !form.hidden;
      form.requestSubmit(); await tick(); return {left, open_, says: p.says(), rows: entries().map(row => row.draft.sections[0].body).sort(), shown: shown()};
    """)
    assert (out["left"], out["open_"], out["rows"], out["shown"]) == (0 if deleted else 1, True, ["Mine."] if deleted else ["Mine.", "Theirs."], "Mine.")
    assert out["says"].startswith("The draft was changed or deleted in another tab")


def test_an_answer_that_is_too_long_is_kept_and_cannot_be_sent():
    """It was asked for and perhaps paid for. So the reader sees it, and shortens it."""
    out = run(ANSWER + "const p = await open('skill'); p.set('wish', 'x');" + EDIT + """
      answer('# Check\\n\\nChecks a claim.\\n\\n' + 'x'.repeat(16799)); await p.press(); const says = [p.says()], kept = entries()[0].draft.instruction.length, seen = shown().length > 16799;
      p.page.press('[data-publication-save]'); await tick(); says.push(p.page.words('[data-publication-box] [role=status]'));
      await write(null, 'Checks a claim.', 'x'.repeat(16500)); says.push(p.says(), fields()[1].value.length, form.hidden);
      fields()[1].value = 'Read it.'; form.requestSubmit(); await tick(); p.page.press('[data-publication-save]'); await tick(); says.push(p.page.words('[data-publication-box] [role=status]').slice(0, 9)); return {says, kept, seen, limits: fields().map(field => field.getAttribute('maxlength'))};
    """)
    long = "“Instruction” is 799 characters too long. Change it with Edit."
    assert out["says"][:2] == [f"The draft is here, but it cannot be sent yet. {long} It is saved in this browser.", f"This draft is not sent. {long}"]
    # Nothing that somebody pastes is cut: the page says by how much it is too long.
    assert out["says"][2:] == ["“Instruction” is 500 characters too long.", 16500, False, "Saved as "]
    assert (out["kept"], out["seen"], out["limits"]) == (16799, True, [None, None])


def test_what_came_with_an_answer_is_said_at_once():
    """That it is not sent is tested with the box that sends (``test_section_generation_js.py``)."""
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      const box = p.one('[data-record-aside]'), all = [], look = async (wish, text) => { answer(text); p.set('wish', wish); await p.press(); all.push([p.says(), p.page.words('[data-record-result-title]'), shown(), box.hidden ? '' : p.one('[data-record-aside-text]').textContent]); };
      await look('a', '<think>They want owls.</think>\\n# Owls\\n\\nThey hunt.'); await look('b', 'Here is the overview:\\n\\n# Owls\\n\\nThey hunt.'); await look('c', '# Owls\\n\\nThey hear.');
      await look('d', 'A plan:\\n- text</think>\\n\\n# Owls'); await look('e', '```markdown\\n# Owls\\n\\nThey are blind.\\n```\\nThat is wrong:\\n```\\nThey see.\\n```'); return all;
    """)
    ready, kept = "AI draft ready for review. Nothing was written to the published catalog.", "It is saved in this browser."
    note = "It has a note that asks you to look."
    assert out == [
        [f"{ready} The model also wrote something that is not in the draft. It stands below it. {kept}", "Owls", "They hunt.", "They want owls."],
        [f"{ready} {note} {kept}", "Owls", "The first or last words can be a greeting of the model. Do they belong to the text? It is right Here is the overview: They hunt.", ""],
        [f"{ready} {kept}", "Owls", "They hear.", ""],
        [f"{ready} {note} {kept}", "A plan", "There is a mark such as </think>, which models set around their notes. Do the words beside it belong to the text? It is right A plan: text</think> Owls", ""],
        [f"{ready} {note} {kept}", "Owls", "It is not sure where the blocks of code begin and end. Do text and code stand in the right place? It is right They are blind. That is wrong: They see.", ""],
    ]


def test_a_cancelled_edit_of_a_deleted_draft_says_so():
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      answer('# Owls\\n\\nThey hunt.'); await p.press(); p.page.press('[data-record-edit-open]'); const other = await open('topic', {tab: 'B'}); other.page.press('[data-record-discard]'); await tick();
      p.page.press('[data-record-edit-cancel]'); await tick(); return [p.says(), p.one('[data-record-result]').hidden, p.at('[data-generation-library-filter]')];
    """)
    assert out == ["This draft was deleted in another tab.", True, True]


def test_the_browser_asks_before_an_edit_is_lost():
    """Only words that are saved nowhere are worth a question."""
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      const asks = () => { let stopped = false; (p.heard.beforeunload || []).forEach(act => act({preventDefault() { stopped = true; }})); return stopped; };
      answer('# Owls\\n\\nThey hunt.'); await p.press(); const all = [asks()]; p.page.press('[data-record-edit-open]'); all.push(asks()); fields()[0].value = 'Mine.'; all.push(asks());
      fields()[0].value = 'They hunt.'; form.elements.title.value = 'Barn owls'; all.push(asks()); form.requestSubmit(); await tick(); all.push(asks());
      p.page.press('[data-record-edit-open]'); fields()[0].value = 'Mine.'; p.page.press('[data-record-edit-cancel]'); all.push(asks()); return all;
    """)
    assert out == [False, False, True, True, False, False]


def test_after_a_cancelled_edit_the_text_of_the_other_tab_is_shown():
    out = run(ANSWER + "const p = await open('topic'); p.set('wish', 'Owls');" + EDIT + """
      answer('# Owls\\n\\nThey hunt.'); await p.press(); p.page.press('[data-record-edit-open]'); const other = await open('topic', {tab: 'B'});
      other.page.press('[data-record-edit-open]'); other.one('[data-record-edit-part]').value = 'Theirs.'; other.one('[data-record-edit]').requestSubmit(); await tick();
      p.page.press('[data-record-edit-cancel]'); await tick(); const seen = shown(); await write(null, 'Mine.'); return [seen, shown(), entries().length];
    """)
    assert out == ["Theirs.", "Mine.", 1]


def test_another_version_is_one_press_and_the_first_one_stays():
    out = run(ANSWER + """const p = await open('topic'); p.set('wish', 'Owls'); answer('# Owls\\n\\nThey hunt.'); await p.press(); answer('# Owls\\n\\nThey hear.'); p.page.press('[data-record-another]'); await tick();
      const both = entries().length; p.set('wish', ''); p.about('topic', 't1'); p.page.press('[data-record-another]'); await tick(); const refused = p.says(); p.set('wish', 'Owls'); p.about('topic', 't1'); await p.press();
      return {both, refused, says: p.says(), count: entries().length, posts: log.filter(row => row.method === 'POST').length};""")
    assert (out["both"], out["count"], out["posts"]) == (2, 2, 2)
    assert out["refused"].startswith("Nothing was sent.")
    # The wish for another version ended with that press.
    assert out["says"].startswith("You already made this with the same settings, on ")


def test_the_question_stands_in_the_place_of_the_button_until_the_form_says_something_else():
    """One sentence says it, and only the buttons that lead on are in sight. Nothing is sent before one of them is pressed."""
    out = run(ANSWER + """const p = await open('topic'), main = p.one('[data-generation-submit]'), box = p.document.querySelector('.learn-drafts-again'), posts = () => log.filter(row => row.method === 'POST').length;
      const seen = () => [main.hidden, box.hidden, posts()], labels = () => box.querySelectorAll('button').map(node => node.textContent); p.set('wish', 'Owls'); answer('# Owls\\n\\nThey hunt.'); await p.press();
      const before = seen(); await p.press(); const asked = seen(), at = p.document.activeElement.textContent, says = p.says(), place = box.nextElementSibling === main;
      p.set('wish', 'Owls at night'); const changed = [seen(), p.says(), p.document.activeElement === main]; p.set('wish', 'Owls'); await p.press(); p.heard['ai-assistant-model-api-ready'].forEach(act => act()); const other = [seen(), p.says()]; await p.press(); const looks = box.querySelectorAll('button').map(node => node.className); box.querySelectorAll('button')[0].click(); await tick(); const shown = [seen(), p.says(), p.document.activeElement === p.one('[data-record-result-title]')];
      await p.press(); box.querySelectorAll('button')[1].click(); await tick(); return {before, asked, at, says, place, looks, labels: labels(), changed, other, shown, last: [seen(), entries().length]};""")
    assert (out["before"], out["asked"], out["at"], out["place"]) == ([False, True, 1], [True, False, 1], "Show it", True)
    assert (out["labels"], out["looks"]) == (["Show it", "Make another version"], ["learn-form-main", ""])
    assert out["says"].startswith("You already made this with the same settings, on ")
    assert out["says"].endswith(". Nothing was sent.")
    ready = "Ready: one request. Press “Generate draft”. Nothing is published."
    # Another wish and another model both make another text. The keyboard was in the question, and goes to the button.
    assert (out["changed"], out["other"]) == ([[False, True, 1], ready, True], [[False, True, 1], ready])
    assert out["shown"] == [[False, True, 1], "Nothing was sent.", True]
    assert out["last"] == [[False, True, 2], 2]


def test_a_double_click_and_another_tab_in_the_form_of_an_entry():
    """The second click of a double click sends nothing, and the question ends with the draft that it is about."""
    out = run(ANSWER + """const p = await open('topic'), box = p.document.querySelector('.learn-drafts-again'), posts = () => log.filter(row => row.method === 'POST').length; p.set('wish', 'Owls'); answer('# Owls\\n\\nThey hunt.'); await p.press(); await p.press();
      await tap(p, box.querySelectorAll('button')[1], 2); const twice = [box.hidden, posts()]; await elsewhere(entries()[0], null); return {twice, gone: [box.hidden, p.says(), posts()]};""")
    assert out == {"twice": [False, 1], "gone": [True, "Ready: one request. Press “Generate draft”. Nothing is published.", 1]}


#: The service tells in public whether its owner paused what costs money, and refuses a request while it lasts.
PAUSE = ANSWER + r"""
  let paused = true, posts = 0; const catalog = {contract: 'scikitplot-generation-catalog-v1', modalities: [{modality: 'text', state: 'live', backends: [{id: 'lab/small', execution: 'live'}, {id: 'stub/qa', execution: 'test'}]}]};
  service = async r => { if (r.method === 'GET') return reply({capabilities: {generation_catalog: catalog, spend_guard: {access: {state: paused ? 'standby' : 'active'}}}});
    posts += 1; return paused ? reply({detail: 'Real models are paused by the site owner (standby).'}, 503) : reply({choices: [{message: {content: '# Owls\\n\\nThey hunt.'}, finish_reason: 'stop'}]}); };
  const heard = [], start = async (...given) => { const p = await open(...given); p.window.dispatchEvent = event => heard.push(event.type); p.set('wish', 'Owls'); return p; };
"""


def test_a_pause_that_the_page_knows_of_is_asked_about_again_and_nothing_is_sent():
    out = run(PAUSE + """const p = await start('topic'); await p.window.AI_LEARN_GENERATION_UI.discoverCapabilities(`${AI}/v1/chat/completions`);
      await p.press(); const held = [p.says(), posts, heard.length, entries().length]; paused = false; await p.press(); return {held, later: [posts, heard, entries().length]};""")
    assert out["held"] == ["The owner of this site has paused the AI models for now. Nothing was sent. You can copy the request.", 0, 0, 0]
    # It is over: the draft is made with the same press, and the page hears of it.
    assert out["later"] == [1, ["ai-learn-service-changed"], 1]


def test_a_pause_that_the_page_did_not_know_of_is_told_after_the_refusal():
    out = run(PAUSE + "const p = await start('topic'); await p.press(); return [p.says(), posts, heard, entries().length];")
    assert out == ["The owner of this site has paused the AI models for now. You can copy the request.", 1, ["ai-learn-service-changed"], 0]


def test_a_press_does_not_wait_for_an_answer_about_a_pause_that_nobody_knows_of():
    """The first question of the page to the service can stay open for twelve seconds."""
    out = run(PAUSE + """paused = false; const usual = service; service = async r => r.method === 'GET' ? new Promise(() => {}) : usual(r); const p = await start('topic'); p.window.AI_LEARN_GENERATION_UI.discoverCapabilities(`${AI}/v1/chat/completions`).catch(() => {});
      await p.press(); return [posts, entries().length];""")
    assert out == [1, 1]


def test_cancel_works_at_once_while_the_page_asks_about_the_pause():
    out = run(PAUSE + """const p = await start('topic'), usual = service; await p.window.AI_LEARN_GENERATION_UI.discoverCapabilities(`${AI}/v1/chat/completions`);
      service = async r => r.method === 'GET' ? new Promise(() => {}) : usual(r); await p.press(); const asks = [p.says(), p.one('[data-record-cancel]').closest('[hidden]') === null]; p.one('[data-record-cancel]').click(); await tick(); return {asks, then: p.says(), posts};""")
    assert out["asks"][1] is True
    assert out["asks"][0].startswith("Generating")
    assert out["then"].startswith("Generation cancelled.")
    assert out["posts"] == 0


def test_a_part_tells_the_pause_as_news_and_not_as_a_fault():
    out = run(PAUSE + """paused = false; const p = await start('topic'); await p.press(); paused = true; const line = p.document.querySelectorAll('[data-draft-part]').find(node => node.querySelector('strong').textContent === 'Glossary');
      line.querySelectorAll('button').find(node => node.textContent === 'Generate Now').click(); await tick(); return [p.says(), p.one('[data-generation-status-message]').dataset.state];""")
    assert out == ["“Glossary” was not written. The owner of this site has paused the AI models for now.", "warning"]


def test_which_model_a_pause_holds_back():
    """Only what costs the site money. Of a model that the service does not list, such as one with a key of the reader, nothing is known."""
    out = run(PAUSE + """const p = await start('topic'), body = {capabilities: {generation_catalog: {...catalog, text_choice: {providers: [{id: 'demo'}]}}, spend_guard: {access: {state: 'standby'}}}};
      return ['lab/small', 'stub/qa', 'x@demo', 'x@elsewhere', 'other', ''].filter(name => p.window.AI_LEARN_GENERATION_UI.pauses(body, name));""")
    assert out == ["lab/small", "x@demo"]


def test_a_test_model_works_while_the_others_are_paused():
    out = run(PAUSE.replace("return paused ?", "return paused && r.body.model !== 'stub/qa' ?") + """const p = await start('topic', {model: 'stub/qa'}); await p.window.AI_LEARN_GENERATION_UI.discoverCapabilities(`${AI}/v1/chat/completions`);
      await p.press(); return [posts, log.filter(row => row.method === 'GET').length, entries().length];""")
    assert out == [1, 1, 1]


#: The list of records arrives as a script. ``records`` is what it holds, null when it does not come.
LOOK = ANSWER + r"""
  let records = [], read = 0; const row = (id, title, more = {}) => ({id, kind: 'topic', title, href: `learn/${id}.html`, page: 1, ...more});
  const opened = async kind => {
    const p = await open(kind); p.document.baseURI = 'https://site.example/new.html'; p.document.documentElement = {lang: 'en'};
    p.document.head = {append(script) { read += 1; setTimeout(() => { if (records) p.window.AI_LEARN_RECORDS = {rows: records, small: ['the', 'of', 'at']}; script.onload(); }, 1); }}; return p;
  };
  const make = async (p, wish, title) => { p.set('wish', wish); answer(`# ${title}\n\nThey hunt.`); await p.press(); await tick(); };
  const look = p => ({hidden: p.one('[data-look-further]').hidden, here: p.page.words('[data-look-here]'), links: p.one('[data-look-further]').querySelectorAll('a').map(node => [node.textContent, node.href || node.getAttribute('href'), node.target || '', node.rel || ''])});
"""


def test_below_a_draft_stand_the_records_about_it_and_the_searches_of_the_site():
    out = run(LOOK + r"""
      const p = await opened('topic'), before = p.one('[data-look-further]').hidden; records = [row('a', 'Barn owls', {summary: 'Owls and owls.'}), row('b', 'Gradient descent'), row('c', 'Owls at night', {kind: 'problem'}), row('d', 'Owls', {href: 'javascript:x'}), row('e', 'ÖWLS', {kind: 'source', parts: [['Text', 'word '.repeat(4000)]]})];
      await make(p, 'x', 'Owls'); const first = look(p); await make(p, 'y', 'Tensors & graphs, kernels, moons and owls'); const second = look(p);
      p.page.press('[data-record-edit-open]'); p.one('[data-record-edit]').elements.title.value = 'Descent'; p.one('[data-record-edit]').requestSubmit(); await tick(); const edited = look(p);
      p.page.press('[data-record-discard]'); await tick(); return {before, first, second, edited, after: p.one('[data-look-further]').hidden, read, sent: log.filter(entry => /films|birds/.test(entry.url)).length};
    """)
    films, birds = "https://films.example/?q=", "https://birds.example/"
    safe = ["_blank", "noopener noreferrer"]
    assert out["before"] is True
    assert (out["first"]["hidden"], out["first"]["here"]) == (False, "ÖWLS (the same title) · Barn owls · Owls at night")
    assert out["first"]["links"] == [
        ["ÖWLS", "https://site.example/learn/e.html", "", ""], ["Barn owls", "https://site.example/learn/a.html", "", ""], ["Owls at night", "https://site.example/learn/c.html", "", ""],
        ["Films ↗", films + "Owls", *safe], ["Birds ↗", birds + "Owls", *safe], ["Add it as a source", "sources/new.html", "", ""]]
    assert (out["second"]["here"], out["second"]["links"][0][1]) == ("nothing about this yet.", films + "Tensors%20%26%20graphs%2C%20kernels%2C%20moons%20and%20owls")
    # A changed title changes the links.
    assert (out["edited"]["here"], out["edited"]["links"][1][1]) == ("Gradient descent", films + "Descent")
    # The records are read once, and no search page hears of a title before a press.
    assert (out["read"], out["sent"], out["after"]) == (1, 0, True)


def test_records_that_do_not_arrive_are_no_empty_list():
    out = run(LOOK + "records = null; const p = await opened('topic'); await make(p, 'x', 'Owls'); return look(p);")
    assert out["here"] == "the records could not be read. Load the page again to try it once more."
    assert len(out["links"]) == 3


@pytest.mark.parametrize(("kind", "has", "adds"), [("topic", True, True), ("problem", True, True), ("source", True, False), ("skill", False, False), ("topic-prompt", False, False)])
def test_a_skill_is_not_searched_elsewhere_and_a_source_does_not_lead_to_itself(kind, has, adds):
    made = page(kind)
    assert ("data-look-further" in made, "Add it as a source" in made) == (has, adds)
