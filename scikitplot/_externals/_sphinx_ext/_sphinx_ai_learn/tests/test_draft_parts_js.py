"""The other parts below the draft of a new entry (``draft-parts.js``), run in Node on the real templates.

The page, the disk and the AI service are those of ``test_record_generation_js.py``. What the site makes of a sent draft is
tested in ``test__recipe.py``.
"""

from __future__ import annotations

import pytest

from .._publication_request_cli import _written_alone
from .test_media_generation_js import NODE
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
    assert out["order"] == ["summary", "part-2", "part-3", "part-4"]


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
