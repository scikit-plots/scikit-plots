"""The other parts below the draft of a new entry (``draft-parts.js``), run in Node on the real templates.

The page, the disk and the AI service are those of ``test_record_generation_js.py``. What the site makes of a sent draft is
tested in ``test__recipe.py``.
"""

from __future__ import annotations

import json
import re

import pytest

from .._publication import LIST_SECTIONS
from .._publication_request_cli import _written_alone
from .._registry import SUMMARY_SECTION
from .test_media_generation_js import HERE, NODE
from .test_record_generation_js import run

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

#: A model that writes an overview, and then each part: its name says which one it was asked for. ``slow`` holds an answer back.
MODEL = """
const say = (content, finish_reason = 'stop') => reply({choices: [{message: {content}, finish_reason}]}), asks = [], slow = {}; let answers = {};
service = async ({body}) => {
  const part = /Create the AI Learn section “([^”]+)”/.exec(body.user_message)?.[1] || ''; asks.push({part, wish: body.user_message, page: body.context.page_text, about: body.context.page_descriptor, tokens: body.max_tokens});
  if (slow[part]) await slow[part];
  const next = answers[part];
  return next instanceof Response ? next : typeof next === 'function' ? next() : say(next ?? (part ? `Text of ${part}.` : '# Owls\\n\\nThey hunt at night.'));
};
const until = async done => { for (let i = 0; i < 400 && !done(); i += 1) await wait(10); };
const start = async (options = {}) => { const p = await open('topic', options); p.set('wish', 'About owls.'); await p.press(); return helped(p); };
const helped = p => {
  const line = name => p.document.querySelectorAll('[data-draft-part]').find(node => node.querySelector('strong').textContent === name);
  const act = (name, label) => line(name).querySelectorAll('button').find(node => node.textContent === label);
  return Object.assign(p, {line, act, do: async (name, label) => { act(name, label).click(); await tick(); },
    state: name => line(name).querySelector('.learn-draft-part-state').textContent, looks: name => line(name).dataset.look !== undefined,
    names: () => p.document.querySelectorAll('[data-draft-part]').filter(node => !node.hidden).map(node => node.querySelector('strong').textContent),
    labels: name => line(name).querySelectorAll('button').map(node => node.textContent), reads: name => line(name).querySelector('.learn-prose')?.textContent.trim(),
    foot: () => p.one('[data-draft-parts-said]').textContent, send: () => p.one('[data-record-publish]').textContent, row: name => entries().at(-1).draft.sections.find(row => row.title === name),
    change: async (name, value) => { act(name, 'Edit').click(); const field = line(name).querySelector('textarea'); field.value = value; line(name).querySelector('form').requestSubmit(); await tick(); }});
};
"""


def story(text, model=MODEL):
    return run(text, model)


def test_the_first_moment_is_only_the_overview():
    out = story("""
      const p = await start(), first = p.names(), more = p.one('[data-draft-parts-more]'), said = [p.foot(), p.send(), more.textContent, p.state('Glossary'), p.labels('Glossary')];
      more.click(); return {first, said, all: p.names().length, hidden: more.hidden, focus: p.document.activeElement === p.act('Next', 'Generate Now'), posts: asks.length, by: p.one('[data-record-result-by]').textContent};
    """)
    assert out["first"] == ["For beginners", "Glossary", "Gaps", "Uses", "Limits", "Numbers"]
    assert out["said"] == ["You can send the overview alone. What is missing can be written later, on the page itself.", "Send for review: the overview", "Show 2 more", "Not written yet", ["Generate Now"]]
    assert (out["all"], out["hidden"], out["focus"], out["posts"]) == (8, True, True, 1)
    assert out["by"] == "Written by lab/small · for general readers, to understand · some detail"


def test_one_press_writes_one_part_with_the_settings_of_the_draft():
    out = story("""
      const p = await open('topic', {about: ['topic', 't1']}); p.about('text', 'My notes.'); p.set('wish', 'Be brief.'); p.set('depth', 'deep'); await p.press(); helped(p);
      p.set('depth', 'concise'); p.set('wish', 'Something else.');
      p.act('Glossary', 'Generate Now').focus(); await p.do('Glossary', 'Generate Now');
      return {asks, row: p.row('Glossary'), says: p.says(), state: p.state('Glossary'), reads: p.reads('Glossary'), foot: p.foot(), send: p.send(), focus: p.document.activeElement === p.act('Glossary', 'Close'), kept: entries().length};
    """)
    overview, part = out["asks"]
    assert overview["part"] == ""
    assert (part["part"], part["tokens"], part["about"]) == ("Glossary", 2400, "AI Learn topic section draft · Owls · Glossary")
    assert "Write Glossary." in part["wish"]
    assert "Additional reader guidance:\nBe brief." in part["wish"]
    for words in ("Record title: Owls", "They hunt at night.", "User prompt/notes:\nMy notes.", "- topic: Step size"):
        assert words in part["page"]
    made = out["row"]["provenance"]
    assert (made["authorship"], made["model"], made["skill"], made["own_notes"], made["context_ids"], made["profile"]["depth"]) == ("ai-generated", "lab/small", "topic-prompt:part-2", True, ["t1"], "deep")
    assert (out["state"], out["reads"], out["kept"], out["focus"]) == ("Written", "Text of Glossary.", 1, True)
    assert out["says"].startswith("“Glossary” is written. Read it before you send it.")
    assert (out["foot"], out["send"]) == ("The overview and 1 written part go along. What is missing can be written later, on the page itself.", "Send for review: overview and 1 part")


def test_two_parts_at_once_and_each_fails_alone():
    out = story("""
      const p = await start(); let go; slow.Glossary = new Promise(done => { go = done; }); answers = {Gaps: () => reply({error: {message: 'Busy.'}}, 400)};
      p.act('Glossary', 'Generate Now').click(); await wait(5); p.act('Uses', 'Generate Now').click(); p.act('Gaps', 'Generate Now').click(); await until(() => p.state('Uses') === 'Written' && p.looks('Gaps'));
      const during = [p.state('Glossary'), p.labels('Glossary'), p.state('Uses'), p.looks('Gaps'), p.labels('Gaps')];
      go(); await tick(); const after = [p.state('Glossary'), p.state('Uses'), p.send()];
      answers = {}; await p.do('Gaps', 'Try again');
      return {during, after, last: [p.state('Gaps'), p.looks('Gaps'), p.send()], order: entries()[0].draft.sections.map(row => row.id)};
    """)
    assert out["during"] == ["Is being written…", ["Stop"], "Written", True, ["Try again"]]
    assert out["after"] == ["Written", "Written", "Send for review: overview and 2 parts"]
    assert out["last"] == ["Written", False, "Send for review: overview and 3 parts"]
    # The order of the page, not the one of the answers.
    assert out["order"] == ["summary", "part-2", "knowledge-gaps", "part-4"]


def test_stop_ends_one_part_and_changes_nothing_else():
    out = story("""
      const p = await start(); slow.Glossary = new Promise(() => {}); p.act('Glossary', 'Generate Now').click(); await wait(20); p.act('Glossary', 'Stop').click(); await wait(20);
      return [p.state('Glossary'), p.labels('Glossary'), p.says(), entries()[0].draft.sections.length];
    """)
    assert out == ["Not written yet", ["Generate Now"], "“Glossary” was stopped. Nothing else changed.", 1]


def test_a_part_without_its_end_waits_for_its_reader():
    out = story("""
      const p = await start(); answers = {Glossary: () => say('Owl: a bi', 'length')}; await p.do('Glossary', 'Generate Now');
      const cut = [p.state('Glossary'), p.looks('Glossary'), p.foot(), p.send()]; await p.change('Glossary', 'Owl: a bird.');
      return {cut, then: [p.state('Glossary'), p.looks('Glossary'), p.send()], row: p.row('Glossary')};
    """)
    assert out["cut"] == ["Its end is missing. It does not go along until you complete it.", True, "You can send the overview alone. “Glossary” does not go along. What is missing can be written later, on the page itself.", "Send for review: the overview"]
    assert out["then"] == ["Written, and changed by you", False, "Send for review: overview and 1 part"]
    assert (out["row"]["body"], out["row"]["provenance"]["authorship"]) == ("Owl: a bird.", "ai-assisted")


def test_an_overview_without_its_end_stays_so_when_a_part_is_written():
    out = story("""
      answers = {'': () => say('# Owls\\n\\nThey hunt at', 'length')}; const p = await start(), button = p.act('Glossary', 'Generate Now'); button.click(); button.click(); await tick();
      p.one('[data-publication-save]').click(); return [entries()[0].cut, p.state('Glossary'), asks.map(row => row.part), p.one('[data-publication-box] [role=status]').textContent];
    """)
    # Two quick presses are one request.
    assert out[:3] == [True, "Written", ["", "Glossary"]]
    assert out[3].startswith("This draft is not sent. Its end is missing.")


def test_a_part_is_taken_out_and_comes_back():
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); await p.do('Glossary', 'Take out');
      const gone = [p.state('Glossary'), p.labels('Glossary'), p.send(), p.document.activeElement === p.act('Glossary', 'Undo')]; await p.do('Glossary', 'Undo');
      return {gone, back: [p.state('Glossary'), p.send(), p.document.activeElement === p.act('Glossary', 'Read')]};
    """)
    assert out == {"gone": ["Taken out", ["Undo"], "Send for review: the overview", True], "back": ["Written", "Send for review: overview and 1 part", True]}


def test_another_version_keeps_the_earlier_text():
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); await p.change('Glossary', 'My own words.'); answers = {Glossary: 'Second.'};
      await p.do('Glossary', 'Make another version'); const seen = [[p.reads('Glossary'), p.state('Glossary')]];
      for (let i = 0; i < 2; i += 1) { await p.do('Glossary', 'Use the earlier text'); seen.push([p.reads('Glossary'), p.state('Glossary')]); }
      answers = {Glossary: () => reply({error: {message: 'Busy.'}}, 400)}; await p.do('Glossary', 'Make another version');
      return {seen, failed: [p.reads('Glossary'), p.state('Glossary'), p.looks('Glossary')]};
    """)
    mine, second = ["My own words.", "Written, and changed by you"], ["Second.", "Written"]
    assert out["seen"] == [second, mine, second]
    assert (out["failed"][0], out["failed"][2]) == ("Second.", True)
    assert out["failed"][1].startswith("Written. A new version was not written: ")


def test_a_changed_overview_asks_whether_a_part_still_fits():
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); const before = p.state('Glossary');
      p.one('[data-record-edit-open]').click(); const form = p.one('[data-record-edit]'); form.querySelector('textarea').value = 'They hunt by day.'; form.requestSubmit(); await tick();
      const after = [p.state('Glossary'), p.labels('Glossary'), p.send()]; await p.do('Glossary', 'Yes, it still fits');
      return {before, after, last: p.state('Glossary'), bodies: entries()[0].draft.sections.map(row => row.body)};
    """)
    assert (out["before"], out["last"]) == ("Written", "Written")
    assert out["after"][0] == "Written. The overview changed since."
    assert "Yes, it still fits" in out["after"][1]
    assert (out["after"][2], out["bodies"]) == ("Send for review: overview and 1 part", ["They hunt by day.", "Text of Glossary."])


def test_an_answer_that_comes_during_an_edit_loses_no_word():
    """The overview is edited, and one part, while another part is on its way."""
    out = story("""
      const p = await start(); await p.do('Uses', 'Generate Now'); let go; slow.Glossary = new Promise(done => { go = done; }); p.act('Glossary', 'Generate Now').click(); await wait(5);
      p.one('[data-record-edit-open]').click(); const form = p.one('[data-record-edit]'); form.querySelector('textarea').value = 'They hunt by day.'; go(); await tick();
      const open = !form.hidden && form.querySelector('textarea').value; form.requestSubmit(); await tick(); const first = [open, entries().length, entries()[0].draft.sections.map(row => row.body)];
      slow.Gaps = new Promise(done => { go = done; }); p.act('Gaps', 'Generate Now').click(); await wait(5);
      p.act('Uses', 'Edit').click(); const field = p.line('Uses').querySelector('textarea'); field.value = 'For the garden.'; const line = p.line('Uses'); go(); await tick();
      // A line that is drawn anew takes the keyboard away from its field.
      const still = p.line('Uses') === line && line.querySelector('textarea') === field && field.value; p.act('Glossary', 'Close').click(); const says = p.says();
      p.line('Uses').querySelector('form').requestSubmit(); await tick();
      return {first, still, says, last: entries()[0].draft.sections.map(row => row.body), kept: entries().length};
    """)
    assert out["first"] == ["They hunt by day.", 1, ["They hunt by day.", "Text of Glossary.", "Text of Uses."]]
    assert (out["still"], out["says"]) == ("For the garden.", "Save or cancel your edit first.")
    assert (out["last"], out["kept"]) == (["They hunt by day.", "Text of Glossary.", "Text of Gaps.", "For the garden."], 1)


def test_an_answer_belongs_to_the_draft_that_it_was_asked_for():
    out = story("""
      const p = await start(); let go; slow.Glossary = new Promise(done => { go = done; }); p.act('Glossary', 'Generate Now').click(); await wait(5);
      answers = {'': '# Larks\\n\\nThey sing.'}; p.set('wish', 'About larks.'); await p.press(); const shown = [p.one('[data-record-result-title]').textContent, p.state('Glossary')];
      go(); await tick(); return {shown, now: p.state('Glossary'), rows: entries().map(row => [row.title, row.draft.sections.length])};
    """)
    assert out == {"shown": ["Larks", "Not written yet"], "now": "Not written yet", "rows": [["Owls", 2], ["Larks", 1]]}


def test_an_open_edit_stays_when_another_tab_deletes_its_draft():
    """The typed words are saved nowhere. Whoever closes the edit learns that the draft is gone."""
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); const q = helped(await open('topic', {about: [], tab: 'B'})); await tick();
      p.act('Glossary', 'Edit').click(); const field = p.line('Glossary').querySelector('textarea'); field.value = 'My own words.';
      q.page.press('[data-record-discard]'); await tick(); const still = [entries().length, p.line('Glossary').querySelector('textarea') === field, field.value];
      p.line('Glossary').querySelector('form').requestSubmit(); await tick(); const saved = [p.says(), p.line('Glossary').querySelector('textarea') === field];
      p.act('Glossary', 'Cancel').click(); return {still, saved, last: [p.says(), p.one('[data-record-result]').hidden]};
    """)
    assert out["still"] == [0, True, "My own words."]
    assert out["saved"] == ["This draft was deleted in another tab. Copy your text before you leave the page.", True]
    assert out["last"] == ["This draft was deleted in another tab.", True]


@pytest.mark.parametrize("button", ["Show it", "Make another version"])
@pytest.mark.parametrize("part", [True, False])
def test_the_question_about_the_same_settings_closes_no_edit(part, button):
    out = story(f"const part = {str(part).lower()}, name = {button!r};" + """
      const p = await start(); answers = {'': '# Bats\\n\\nThey fly.'}; p.set('wish', 'About bats.'); await p.press(); await p.do('Glossary', 'Generate Now'); p.set('wish', 'About owls.'); await p.press();
      const box = p.document.querySelector('.learn-drafts-again'), n = asks.length, asked = [box.hidden, p.one('[data-record-result-title]').textContent]; let field;
      if (part) { p.act('Glossary', 'Edit').click(); field = p.line('Glossary').querySelector('textarea'); } else { p.one('[data-record-edit-open]').click(); field = p.one('[data-record-edit]').querySelector('textarea'); }
      field.value = 'My own words.'; const press = () => box.querySelectorAll('button').find(node => node.textContent === name).click(); press(); await tick();
      const still = [p.says(), box.hidden, field.value, p.one('[data-record-result-title]').textContent, asks.length - n, part ? p.line('Glossary').contains(field) : !p.one('[data-record-edit]').hidden];
      if (part) p.act('Glossary', 'Cancel').click(); else p.one('[data-record-edit-cancel]').click(); await p.press(); press(); await tick(); return {asked, still, last: [box.hidden, asks.length - n], title: p.one('[data-record-result-title]').textContent};
    """)
    assert out["asked"] == [False, "Bats"]
    # The line says why, so the question is gone. The main button is back, and asks it again.
    assert out["still"] == ["Save or cancel your edit first.", True, "My own words.", "Bats", 0, True]
    assert out["last"] == [True, 0 if button == "Show it" else 1]
    assert out["title"] == ("Owls" if button == "Show it" else "Bats")


def test_what_another_tab_changed_is_shown_after_the_edit():
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); const q = helped(await open('topic', {about: [], tab: 'B'})); await tick();
      p.act('Glossary', 'Edit').click(); q.one('[data-record-edit-open]').click(); const form = q.one('[data-record-edit]'); form.querySelector('textarea').value = 'They hunt by day.'; form.requestSubmit(); await tick();
      const during = p.one('[data-record-result-preview]').textContent; p.act('Glossary', 'Cancel').click(); return [during.includes('by day'), p.one('[data-record-result-preview]').textContent.includes('by day'), p.document.activeElement === p.act('Glossary', 'Edit')];
    """)
    assert out == [False, True, True]


def test_no_edit_begins_while_the_next_draft_is_on_its_way():
    """The new draft takes the place of the one that is shown, and the typed words would go with it."""
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); let go; slow[''] = new Promise(done => { go = done; }); p.set('wish', 'About larks.'); const press = p.press(); await wait(20);
      p.act('Glossary', 'Edit').click(); const seen = [p.says(), Boolean(p.line('Glossary').querySelector('textarea'))]; p.one('[data-record-edit-open]').click(); seen.push(p.one('[data-record-edit]').hidden);
      go(); await press; await tick(); return seen;
    """)
    assert out == ["An answer is on its way. Wait for it, or stop it.", False, True]


#: An answer with two parts in one: the overview and the glossary, and the list that becomes a part of its own.
BOTH = """const both = JSON.stringify({title: 'Owls', summary: 'They hunt.', sections: [{id: 'summary', title: 'Overview', body: 'They hunt.'}, {id: 'part-2', title: 'Glossary', body: 'Of the first answer.'}], evidence_gaps: ['How do they hear?']});"""


def test_a_part_that_came_with_the_overview_is_there_once():
    out = story(BOTH + """
      answers = {'': both}; const p = await start(), first = [p.state('Glossary'), p.labels('Glossary'), p.state('Uses')]; await p.do('Uses', 'Generate Now'); await p.do('Glossary', 'Make another version');
      const box = p.window.AI_LEARN_DRAFT_PARTS.sendable(entries()[0].draft), after = [p.state('Glossary'), p.state('Uses'), p.reads('Glossary'), p.one('[data-record-result-preview]').textContent.includes('first answer')];
      await p.do('Glossary', 'Use the earlier text'); return {first, after, box, back: [p.reads('Glossary'), p.row('Glossary').provenance.model], page: asks.at(-1).page};
    """)
    assert out["first"] == ["Written together with the overview: it stands above", ["Make another version"], "Not written yet"]
    # The other part was written from the same overview, so nobody asks whether it still fits.
    assert out["after"] == ["Written", "Written", "Text of Glossary.", False]
    assert out["back"] == ["Of the first answer.", "lab/small"]
    assert "Of the first answer." in out["page"]
    whole, _, alone = _written_alone(out["box"])
    assert ([row["id"] for row in whole["sections"]], sorted(alone)) == (["summary", "part-2", "part-4"], ["part-2", "part-4"])


def test_a_part_that_came_with_only_a_title_is_known_by_it():
    """Two of them under one title are one part, and no word of them is lost."""
    out = story("""
      answers = {'': JSON.stringify({title: 'Owls', summary: 'They hunt.', sections: [{title: 'glossary', body: 'One.'}, {title: 'Overview', body: 'They hunt.'}, {title: 'Glossary', body: 'Two.'}, {title: 'Food', body: 'Mice.'}]})};
      const p = await start(), first = p.state('Glossary'); await p.do('Glossary', 'Make another version'); const titles = entries()[0].draft.sections.map(row => row.title); await p.do('Glossary', 'Use the earlier text'); return {first, titles, back: p.row('Glossary').body};
    """)
    assert out["first"] == "Written together with the overview: it stands above"
    assert sorted(title.lower() for title in out["titles"]) == ["food", "glossary", "overview", "overview"]
    assert out["back"] == "One.\n\nTwo."


#: What a model wrote as a wrong example stands as text here, and only the note says so.
BLIND = "```markdown\\n# Owls\\n\\nOwls are blind.\\n```\\nThat is wrong. This is right:\\n```\\nThey see well.\\n```"


def test_a_note_stays_with_its_draft_until_its_reader_has_looked():
    out = story(f"const blind = '{BLIND}';" + """
      const seen = p => [p.one('[data-record-result-preview]').querySelectorAll('[data-doubt]').map(node => node.dataset.doubt), p.state('Glossary'), p.looks('Glossary'), p.foot().includes('ask you to look first') || p.foot().includes('asks you to look first') ? p.one('[data-draft-parts-said] strong').textContent : ''];
      answers = {'': blind, Glossary: 'Owl, ear. My plan.</think>\\n\\nPellet: what an owl brings up.'}; const p = await start(); await p.do('Glossary', 'Generate Now'); const said = p.says(), first = seen(p); p.close();
      const q = helped(await open('topic', {about: []})); await tick(); const later = seen(q), whole = q.foot();
      const box = q.window.AI_LEARN_DRAFT_PARTS.sendable(entries()[0].draft); await q.do('Glossary', 'Read'); await q.do('Glossary', 'It is right'); const one = seen(q), at = q.document.activeElement === q.act('Glossary', 'Edit');
      q.one('[data-record-result-preview]').querySelector('[data-act=right]').click(); await tick(); const none = seen(q); q.close();
      const r = helped(await open('topic', {about: []})); await tick(); return {said, first, later, whole, leaves: JSON.stringify(box).includes('doubts'), one, at, none, last: seen(r), bodies: entries()[0].draft.sections.map(row => row.body.includes('</think>'))};
    """)
    assert "It has a note that asks you to look." in out["said"]
    assert out["first"] == out["later"] == [["code"], "Written. Look at the note in it", True, "2 notes ask you to look first."]
    assert out["whole"] == "The overview and 1 written part go along. 2 notes ask you to look first. What is missing can be written later, on the page itself."
    assert (out["leaves"], out["at"]) == (False, True)
    assert out["one"] == [["code"], "Written", False, "1 note asks you to look first."]
    assert out["none"] == out["last"] == [[], "Written", False, ""]
    # Only the note went. The text is the reader's to change.
    assert out["bodies"] == [False, True]


def test_a_changed_text_has_no_note_and_an_earlier_one_brings_its_own_back():
    out = story(f"const blind = '{BLIND}';" + """
      const notes = p => p.one('[data-record-result-preview]').querySelectorAll('[data-doubt]').length; answers = {'': blind, Glossary: 'My plan.</think>\\n\\nAn owl.'}; const p = await start(), before = notes(p); await p.do('Glossary', 'Generate Now');
      p.one('[data-record-edit-open]').click(); const form = p.one('[data-record-edit]'); form.querySelector('textarea').value = 'Owls see well.'; form.requestSubmit(); await tick(); const after = notes(p);
      answers = {Glossary: 'An owl.'}; await p.do('Glossary', 'Make another version'); const states = [p.state('Glossary')]; await p.do('Glossary', 'Use the earlier text'); states.push(p.state('Glossary'));
      await p.change('Glossary', 'An owl is a bird.'); states.push(p.state('Glossary')); return {before, after, states, kept: entries().length};
    """)
    assert (out["before"], out["after"], out["kept"]) == (1, 0, 1)
    assert out["states"] == ["Written", "Written. Look at the note in it", "Written, and changed by you"]


@pytest.mark.parametrize(("first", "title", "value", "left"), [
    # The words that a note is about are the same, so nobody has answered it.
    (BLIND, "Night owls", None, ["code"]), (BLIND, None, "Owls see well.", []), (BLIND, "Night owls", "Owls see well.", []),
    ("Here it is:\\n\\n# Owls\\n\\nThey hunt.", "Night owls", None, ["words"]),
    ("# Owls</think>\\n\\nThey hunt.", "Owls", None, []), ("# Owls</think>\\n\\nThey hunt.", None, "They sleep.", ["notes"]),
    ("# Owls\\n\\nMy plan.</think> So.", "Night owls", None, ["notes"]), ("# Owls\\n\\nMy plan.</think> So.", None, "They sleep.", []),
])
def test_a_change_answers_only_the_notes_about_its_words(first, title, value, left):
    out = story(f"const first = '{first}', title = {json.dumps(title)}, value = {json.dumps(value)};" + """
      answers = {'': first}; const p = await start(); p.one('[data-record-edit-open]').click(); const form = p.one('[data-record-edit]');
      if (title) form.elements.title.value = title; if (value) form.querySelector('textarea').value = value; form.requestSubmit(); await tick();
      return p.one('[data-record-result-preview]').querySelectorAll('[data-doubt]').map(node => node.dataset.doubt);
    """)
    assert out == left


def test_an_answered_note_makes_no_second_draft_in_another_tab():
    out = story(f"const blind = '{BLIND}';" + """
      answers = {'': blind}; const p = await start(), q = helped(await open('topic', {about: [], tab: 'B'})); await tick(); p.one('[data-record-edit-open]').click(); const form = p.one('[data-record-edit]'); form.elements.title.value = 'Night owls';
      q.one('[data-record-result-preview]').querySelector('[data-act=right]').click(); await tick(); form.requestSubmit(); await tick();
      return [entries().length, entries()[0].title, entries()[0].draft.local.doubts, p.says()];
    """)
    assert out == [1, "Night owls", [], "Your changes are saved in this browser."]


def test_a_part_with_a_greeting_has_its_note_and_keeps_it_when_only_its_end_is_confirmed():
    out = story("""
      answers = {Glossary: () => say('Here it is:\\n\\n```markdown\\nPrey: what is hunted.\\n```\\n\\nMore?', 'length')}; const p = await start(); await p.do('Glossary', 'Generate Now'); const first = p.row('Glossary').local.doubts;
      const body = p.row('Glossary').body; await p.change('Glossary', body); return {first, later: p.row('Glossary').local.doubts, state: p.state('Glossary')};
    """)
    assert out == {"first": ["words"], "later": ["words"], "state": "Written, and changed by you. Look at the note in it"}


@pytest.mark.parametrize("kind", ["skill", "topic-prompt"])
def test_an_entry_without_parts_has_its_notes_too(kind):
    out = run(MODEL + f"const kind = {kind!r}, blind = '{BLIND}';" + """
      const p = await open(kind); answers = {'': blind}; p.set('wish', 'About owls.'); await p.press(); const notes = q => q.one('[data-record-result-preview]').querySelectorAll('[data-doubt]').length, first = notes(p); p.close();
      const q = await open(kind); await tick(); const later = notes(q); q.one('[data-record-result-preview]').querySelector('[data-act=right]').click(); await tick(); return [first, later, notes(q), q.says()];
    """, "")
    assert out == [1, 1, 0, "The note is gone."]


def test_one_part_as_a_section_and_as_a_list_loses_nothing():
    out = story("""
      answers = {'': JSON.stringify({title: 'Owls', summary: 'They hunt.', sections: [{id: 'summary', title: 'Overview', body: 'They hunt.'}, {id: 'knowledge-gaps', title: 'Gaps', body: 'Of the section.'}], evidence_gaps: ['Of the list?']})};
      const p = await start(); await p.do('Gaps', 'Make another version'); await p.do('Gaps', 'Use the earlier text'); return p.row('Gaps').body;
    """)
    assert out == "Of the section.\n\n- Of the list?"


def test_a_part_takes_the_place_of_a_list():
    """The list "Knowledge gaps" of an answer is the part *Gaps* on the page, and the site keeps only one of them."""
    out = story(BOTH + """
      answers = {'': both}; const p = await start(), seen = () => p.one('[data-record-result-preview]').textContent.includes('How do they hear?'), first = [p.state('Gaps'), seen()]; await p.do('Gaps', 'Make another version');
      const after = [p.state('Gaps'), seen(), entries()[0].draft.evidence_gaps]; await p.do('Gaps', 'Use the earlier text'); return {first, after, back: p.row('Gaps').body};
    """)
    assert out == {"first": ["Written together with the overview: it stands above", True], "after": ["Written", False, []], "back": "- How do they hear?"}


def test_the_names_of_the_lists_are_those_of_the_site():
    code = (HERE.parent / "_static/draft-parts.js").read_text(encoding="utf-8")
    assert json.loads(re.search(r"const LISTS = (\{.*?\});", code)[1].replace("'", '"')) == {part: key for key, part in LIST_SECTIONS.items()}
    assert dict(re.findall(r"(\w+): '(\w+)'", re.search(r"const OVERVIEW = \{(.*?)\};", code)[1])) == {kind: SUMMARY_SECTION[kind] for kind in ("topic", "source", "problem")}


def test_a_part_that_was_taken_out_while_it_was_written_stays_out():
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); let go; slow.Glossary = new Promise(done => { go = done; }); answers = {Glossary: 'Second.'};
      p.act('Glossary', 'Make another version').click(); await wait(5); await p.do('Glossary', 'Take out'); go(); await tick(); const out = [p.state('Glossary'), p.labels('Glossary'), p.send(), p.says()];
      await p.do('Glossary', 'Undo'); await p.do('Glossary', 'Read'); return {out, back: [p.state('Glossary'), p.reads('Glossary')]};
    """)
    assert out["out"][:3] == ["Taken out", ["Undo"], "Send for review: the overview"]
    assert out["out"][3].startswith("“Glossary” is written, but it does not go along, because you took it out. Undo brings it back.")
    assert out["back"] == ["Written", "Second."]


def test_the_words_of_a_reader_are_kept_after_any_number_of_versions():
    out = story("""
      const p = await start(), next = async text => { answers = {Glossary: text}; await p.do('Glossary', 'Make another version'); }; await p.do('Glossary', 'Generate Now');
      await p.change('Glossary', 'Mine, one.'); await next('Second.'); await next('Third.'); await p.change('Glossary', 'Mine, two.'); await next('Fourth.'); await next('Fifth.');
      const seen = [p.reads('Glossary')]; for (let i = 0; i < 4; i += 1) { await p.do('Glossary', 'Use the earlier text'); seen.push([p.reads('Glossary'), p.state('Glossary')]); } return seen;
    """)
    mine, model = "Written, and changed by you", "Written"
    # The last text of the model is there, too. "Second." and "Third." are not: another press makes such a text again.
    assert out == ["Fifth.", ["Fourth.", model], ["Mine, two.", mine], ["Mine, one.", mine], ["Fifth.", model]]


def test_a_part_without_the_notes_of_its_draft_says_so():
    """A draft of an earlier version has no notes in this browser, and says that it was made from some."""
    out = story("""
      const p = await open('topic', {about: ['topic', 't1']}); p.about('text', 'My notes.'); p.set('wish', 'Owls.'); await p.press(); helped(p); await p.do('Uses', 'Generate Now'); const withNotes = p.says(); p.close();
      delete entries()[0].draft.local; const q = helped(await open('topic', {about: []})); await tick(); await q.do('Glossary', 'Generate Now'); return [withNotes, q.says(), q.row('Glossary').provenance.own_notes ?? null];
    """)
    line = "The overview was made from your own notes. This browser does not have them, so this part was written without them."
    assert (line in out[0], line in out[1], out[2]) == (False, True, None)


def test_two_tabs_write_into_one_draft():
    out = story("""
      const p = await start(), q = helped(await open('topic', {about: [], tab: 'B'})); await tick();
      p.act('Glossary', 'Generate Now').click(); q.act('Uses', 'Generate Now').click(); await tick(); await tick();
      return {rows: entries().map(row => row.draft.sections.map(part => part.title)), seen: [p.state('Uses'), q.state('Glossary')]};
    """)
    assert out["rows"] == [["Overview", "Glossary", "Uses"]]
    assert out["seen"] == ["Written", "Written"]


def test_what_leaves_the_browser_has_the_writers_and_no_notes():
    out = story("""
      const p = await open('topic', {about: ['topic', 't1']}); p.about('text', 'My notes.'); p.set('wish', 'Tell Ada.'); await p.press(); helped(p);
      answers = {Uses: '<think>\\nHm.\\n</think>\\n\\n# Uses\\n\\n```markdown\\nIn the garden.\\n```', Limits: () => say('Cut o', 'length')};
      for (const name of ['Glossary', 'Uses', 'Limits', 'Gaps']) await p.do(name, 'Generate Now'); await p.do('Gaps', 'Take out'); await p.change('Glossary', 'Owl: a bird.');
      const box = p.window.AI_LEARN_DRAFT_PARTS.sendable(entries()[0].draft); let saved = ''; const {createObjectURL} = URL; URL.createObjectURL = blob => { saved = blob; return 'blob:x'; };
      p.one('[data-publication-save]').click(); URL.createObjectURL = createObjectURL; const request = JSON.parse(await saved.text());
      return {request, inside: 'local' in box, box: p.one('[data-publication-recipe]').textContent, whole: entries()[0].draft.sections.length};
    """)
    draft = out["request"]["draft"]
    assert out["inside"] is False
    assert [row["title"] for row in draft["sections"]] == ["Overview", "Glossary", "Uses"]
    assert draft["sections"][2]["body"] == "In the garden."
    assert out["whole"] == len(("Overview", "Glossary", "Uses", "Limits", "Gaps"))
    for words in ("My notes.", "Tell Ada.", "Hm.", "Cut o", "local"):
        assert words not in str(out["request"])
    assert "Other parts" in out["box"]
    assert "Glossary (lab/small, edited by you) · Uses (lab/small)" in out["box"]
    # The site takes it as it is.
    _, together, alone = _written_alone(draft)
    assert ([row["id"] for row in together["sections"]], sorted(alone)) == (["summary"], ["part-2", "part-4"])


def test_too_much_for_one_request_is_said_before_the_press():
    out = story("""
      const p = await start(); answers = {Glossary: 'a '.repeat(20000), Uses: 'b '.repeat(20000)}; await p.do('Glossary', 'Generate Now'); const one = p.foot(); await p.do('Uses', 'Generate Now');
      const two = p.foot(); await p.do('Uses', 'Take out'); return [one, two, p.foot() === one];
    """)
    assert "too large" not in out[0]
    assert "But it is too large to be sent at once: " in out[1]
    assert out[1].endswith(" of 60,000 bytes. Take a part out, and add it later on the page itself.")
    assert out[2] is True


@pytest.mark.parametrize(("options", "says"), [("{model: ''}", "No model is chosen. Choose a model."), ("{chat: ''}", "This site has no AI service.")])
def test_without_a_service_or_a_model_nothing_is_sent(options, says):
    out = story(f"""
      const p = await start(); p.close(); const q = helped(await open('topic', {{about: [], ...{options}}})); const n = asks.length; await q.do('Glossary', 'Generate Now');
      return [q.state('Glossary'), q.looks('Glossary'), q.labels('Glossary'), asks.length - n];
    """)
    assert out == [f"Nothing was sent. {says}", True, ["Try again"], 0]


def test_a_draft_of_before_and_a_part_that_the_site_has_no_longer():
    """An older draft has no notes and no parts. A part whose prompt is gone stays, and cannot be asked for again."""
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); p.close();
      const row = entries()[0]; delete row.draft.local; row.draft.sections.push({...row.draft.sections[1], id: 'old-prompt', title: 'Old', body: 'Kept.'});
      const q = helped(await open('topic', {about: []})); await tick(); await q.do('Old', 'Read');
      return {names: q.names(), reads: q.reads('Old'), labels: q.labels('Old'), send: q.send()};
    """)
    assert out["names"][-1] == "Old"
    assert (out["reads"], out["send"]) == ("Kept.", "Send for review: overview and 2 parts")
    assert "Make another version" not in out["labels"]


def test_a_part_names_the_state_of_the_site_at_its_own_moment():
    """The overview is of an earlier build. A part of today was not written from the records of then."""
    out = story("""
      const p = await start(); await p.do('Glossary', 'Generate Now'); p.close();
      const row = entries()[0]; row.draft.provenance.base_revision = 'r0'; row.draft.sections[1].provenance.base_revision = 'r0';
      const q = helped(await open('topic', {about: []})); await tick(); await q.do('Uses', 'Generate Now');
      return [entries()[0].draft.provenance.base_revision, q.row('Glossary').provenance.base_revision, q.row('Uses').provenance.base_revision];
    """)
    assert out == ["r0", "r0", "r1"]


@pytest.mark.parametrize("kind", ["skill", "topic-prompt"])
def test_an_entry_without_other_parts_has_no_list(kind):
    out = story(f"answers = {{'': '# Ask\\n\\nTo ask.\\n\\nAsk first.'}}; const p = await open('{kind}'); p.set('wish', 'x'); await p.press(); return [Boolean(p.one('[data-draft-parts]')), p.one('[data-record-publish]').textContent, p.one('[data-record-result-by]').textContent];")
    assert out[:2] == [False, "Open pull request"]
    assert out[2].startswith("Written by lab/small")
