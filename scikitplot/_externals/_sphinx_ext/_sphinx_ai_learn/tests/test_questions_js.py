"""New questions for *Continue Learning* (``questions.js``), run in Node on the real templates.

The model is a function of the test. How it looks is tested in a real browser
(``tools/maint_tools/docs_stack_ui_data/cases/learn.json``).
"""

from __future__ import annotations

import json
import subprocess

import pytest

from .._registry import NEXT_QUESTIONS, NEXT_QUESTIONS_SKILL, topic_sections
from .test_answer_js import HARNESS, page
from .test_section_generation_js import BROWSER, HERE, NODE

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

MORE = r"""
let made = 0;
const wantedIn = body => Number(/Write exactly (\d+)/.exec(body.user_message)[1]);
const lines = number => Array.from({length: number}, () => `- Number ${made += 1}?`).join('\n');
service = async body => answer(lines(wantedIn(body)));
const make = (t, name) => t.all('.learn-section-content button').find(node => node.textContent === name);
async function write(t, {count, group, words, basis} = {}) {
  const set = (selector, value) => { if (value !== undefined) t.all(selector)[0].value = value; };
  set('.learn-questions-make input', count); set('.learn-section-content textarea', words);
  if (group) t.all('.learn-questions-make select')[1].value = group;
  if (basis) t.all('.learn-questions-make select')[0].value = basis;
  make(t, 'Generate questions').click(); await tick();
}
const shown = t => t.names('.learn-questions-mine .learn-question'), told = t => t.all('.learn-section-content [role="status"]')[0].textContent;
const list = () => kept().find(row => row.request === 'questions')?.draft.questions.map(item => [item.question, item.from]) || [];
"""


def run(story):
    html = page().replace('"mode": "chat"', '"mode": "chat", "instruction": "THE SKILL"')
    code = (BROWSER + (HERE / "_page.js").read_text(encoding="utf-8") + f"const html = {json.dumps(html)}, REPLY = 'x';" + HARNESS.replace("'answer']", "'answer', 'questions']") + MORE +
            "(async () => { const out = await (async () => {" + story +
            "})(); process.stdout.write(JSON.stringify(out)); process.exit(0); })().catch(e => { console.error(e); process.exit(1); });")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_every_topic_asks_with_the_same_skill():
    rows = [next(row for row in topic_sections(subject) if row["id"] == "continue-learning") for subject in ({}, {"id": "topic-x", "sections": [{"id": "continue-learning", "title": "T"}]})]
    assert [(row["generation"]["skill"], row["generation"]["instruction"], row["generation"]["mode"]) for row in rows] == [(NEXT_QUESTIONS_SKILL, NEXT_QUESTIONS, "chat")] * 2
    assert "one question in a line" in NEXT_QUESTIONS


def test_five_questions_come_at_a_press_and_stay():
    out = run("""
      const t = await tab(), before = [t.names('.learn-questions-mine')[0], t.all('.learn-questions-make input')[0].value]; await write(t); const says = told(t), again = await tab();
      return {before, says, shown: shown(t), sent: sent.length, skill: /THE SKILL/.test(sent[0].user_message), page: /The page text/.test(sent[0].context.page_text), there: /- Two\\?/.test(sent[0].user_message), later: [shown(again).length, sent.length]};
    """)
    assert out == {"before": ["", "5"], "says": "5 questions added.", "shown": [f"Number {n}?" for n in range(1, 6)], "sent": 1, "skill": True, "page": True, "there": True, "later": [5, 1]}


def test_many_questions_come_in_groups_without_repeats():
    out = run("""
      const t = await tab(), sizes = []; let first = true;
      service = async body => { sizes.push(wantedIn(body)); const text = (first ? '- one\\n- ONE??\\n- Two?\\n' : '') + lines(wantedIn(body)); first = false; return answer(text); };
      await write(t, {count: '23', group: '10'}); const rows = list();
      return {sizes, says: told(t), all: rows.length, different: new Set(rows.map(row => row[0].toLowerCase())).size, two: rows.some(row => row[0] === 'Two?'), one: rows.filter(row => /^one/i.test(row[0])).length, shown: shown(t).length, newest: shown(t)[0]};
    """)
    assert out == {"sizes": [10, 10, 3], "says": "23 questions added.", "all": 23, "different": 23, "two": False, "one": 0, "shown": 10, "newest": "Number 21?"}


def test_the_words_of_the_reader_are_added_to_the_skill():
    out = run("""
      const t = await tab(); await write(t, {count: '1', words: 'I work in medicine'}); await write(t, {count: '1', words: '', basis: 'One?'});
      return {from: list().map(row => row[1]), words: /THE SKILL[\\s\\S]*I work in medicine/.test(sent[0].user_message), basis: /Go on from this question[^\\n]*\\nOne\\?/.test(sent[1].user_message), one: /exactly 1 question\\./.test(sent[0].user_message)};
    """)
    assert out == {"from": ["Based on: One?", "Your idea: I work in medicine"], "words": True, "basis": True, "one": True}


@pytest.mark.parametrize("count", ["0", "101", "2.5", "", "-1"])
def test_a_wrong_number_asks_nobody(count):
    out = run(f"const t = await tab(); await write(t, {{count: {json.dumps(count)}}}); return [told(t), sent.length];")
    assert out == ["Enter a whole number from 1 to 100.", 0]


def test_what_is_there_stays_when_a_model_fails_or_the_reader_stops():
    out = run("""
      const t = await tab(); let turn = 0;
      service = async body => (turn += 1) === 2 ? reply({detail: 'All models are busy.'}, 503) : answer(lines(wantedIn(body)));
      await write(t, {count: '15'}); const failed = [told(t), list().length];
      service = () => new Promise(() => {}); make(t, 'Generate questions').click(); await wait(20); const stop = [make(t, 'Stop').hidden, make(t, 'Generate questions').disabled]; make(t, 'Stop').click(); await tick();
      return {failed, stop, stopped: [told(t), list().length, make(t, 'Stop').hidden, make(t, 'Generate questions').disabled]};
    """)
    assert out == {"failed": ["All models are busy. 5 questions added.", 5], "stop": [False, True], "stopped": ["Stopped. Nothing was added. You can try again.", 5, True, False]}


def test_a_model_that_only_repeats_is_not_asked_for_ever():
    out = run("service = async () => answer('Sure!\\n\\n1. One?\\n2. A statement.'); const t = await tab(); await write(t, {count: '50'}); return [told(t), sent.length, list().length];")
    assert out == ["The model has no more new questions. Nothing was added. You can try again.", 2, 0]


def test_a_model_that_writes_too_much_is_cut_to_the_number():
    out = run("service = async () => answer(lines(9)); const t = await tab(); await write(t, {count: '2'}); return [told(t), list().length];")
    assert out == ["2 questions added.", 2]


def test_lines_and_other_scripts_are_questions_too():
    out = run("service = async () => answer('**Is it so?**\\nPourquoi ?\\n\\n1. 為什麼？\\n2) No question'); const t = await tab(); await write(t, {count: '3'}); return list().map(row => row[0]);")
    assert out == ["Is it so?", "Pourquoi ?", "為什麼？"]


def test_remove_copy_and_delete():
    out = run("""
      const t = await tab(); await write(t, {count: '12'}); const some = shown(t).length; make(t, 'Show all 12').click(); await tick(); const all = shown(t).length; make(t, 'Remove').click(); await tick(); const less = list().length;
      make(t, 'Copy list').click(); await tick(); const copy = t.copied[0].split('\\n').length; make(t, 'Delete all…').click(); await tick();
      return {some, all, less, copy, none: [list().length, t.all('.learn-questions-mine')[0].hidden, asked.length]};
    """)
    assert out == {"some": 10, "all": 12, "less": 11, "copy": 11, "none": [0, True, 1]}


def test_a_new_question_is_answered_as_the_others():
    out = run("const t = await tab(); await write(t, {count: '1'}); service = async () => answer('# T\\n\\nx'); await t.question(2); return [t.names('.learn-answer-title'), t.location.hash];")
    assert out == [["T"], "#ask=Number%201%3F"]
