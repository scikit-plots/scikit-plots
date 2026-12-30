"""How the answer of a model becomes the draft of an entry (``_static/entry-draft.js``), run in Node.

What a draft may hold is decided by ``_publication.py``. So each draft here also goes through it, as if a reader had sent it.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from .._publication import prompt_from_draft, record_from_draft, skill_from_draft
from .._registry import SUMMARY_SECTION
from .test_media_generation_js import HERE, NODE

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

RECORDS, INSTRUCTIONS = ("topic", "source", "problem"), ("topic-prompt", "skill")
MADE = {"authorship": "ai-generated", "model": "lab/small", "generated_at": "2026-12-30T10:00:00Z", "base_revision": "r1"}


def js(story, **values):
    """Run *story* with the two scripts. ``draft`` is the module, and each of *values* a constant."""
    code = ("const fs = require('fs'), window = {}; for (const name of ['text', 'entry-draft']) new Function('window', fs.readFileSync(`${process.argv[2]}/${name}.js`, 'utf8'))(window);"
            "const draft = window.AI_LEARN_ENTRY_DRAFT, caught = f => { try { return f(); } catch (error) { return error.message; } };"
            + "".join(f"const {name} = {json.dumps(value)};" for name, value in values.items())
            + f"const out = (() => {{ {story} }})(); process.stdout.write(JSON.stringify(out));")
    done = subprocess.run([NODE, "-", str(HERE.parent / "_static")], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def read(reply, kind="topic", title="", url="https://example.org/a"):
    return js("return draft.read(kind, reply, {title, url});", reply=reply, kind=kind, title=title, url=url)


def published(draft):
    """The draft as the planner takes it."""
    whole = {**draft, "provenance": MADE}
    if draft["kind"] == "topic-prompt":
        return prompt_from_draft(whole, prompt_id="p1", author="Ada", order=1)
    if draft["kind"] == "skill":
        return skill_from_draft(whole, skill_id="s1", author="Ada", order=1)
    return record_from_draft(whole, record_id="r1", created_at="2026-12-30T10:00:00Z", metadata_reviewed=True)


TEXT = "Owls hunt at night. They hear well.\n\n- Barn owl\n- Snowy owl"


@pytest.mark.parametrize(("reply", "title", "body"), [
    (f"# Owls\n\n{TEXT}", "Owls", TEXT),
    (f"## **Owls** ##\n{TEXT}", "Owls", TEXT),
    (f"**Owls**\n\n{TEXT}", "Owls", TEXT),
    (f"Title: “Owls”\n\n{TEXT}", "Owls", TEXT),
    (f"**Title:** Owls\r\n\r\n{TEXT}", "Owls", TEXT),
    (f"# Title: C#\n\n{TEXT}", "C#", TEXT),
    # Words before the title stay: nothing of an answer is lost.
    (f"Here is your overview.\n\n# Owls\n\n{TEXT}", "Owls", f"Here is your overview.\n\n\n{TEXT}"),
    # A fence around all of it.
    (f"```markdown\n# Owls\n\n{TEXT}\n\n```sh\nowl\n```\n```", "Owls", f"{TEXT}\n\n```sh\nowl\n```"),
    (f"```\n# Owls\n\n{TEXT}\n```", "Owls", TEXT),
    # Without a title, the first sentence is one, and it stays in the text.
    (TEXT, "Owls hunt at night", TEXT),
    ("no JSON", "no JSON", "no JSON"),
    ("# Overview\n\nOwls hunt.", "Owls hunt", "# Overview\n\nOwls hunt."),
    ("# Owls", "Owls", "# Owls"),
    # A name of a part, and a line that opens a list, are no titles.
    ("## Overview\n\n**What it is:**\n\nOwls hunt.", "Owls hunt", "## Overview\n\n**What it is:**\n\nOwls hunt."),
    # A comment in code is no heading, and two blocks of code are no fence around the text.
    ("```python\n# load\n```\n\nThen run it.\n\n```\nend\n```", "Then run it", "```python\n# load\n```\n\nThen run it.\n\n```\nend\n```"),
    ("```\na\n```\n\nThen run it.\n\n```\nb\n```", "Then run it", "```\na\n```\n\nThen run it.\n\n```\nb\n```"),
    # A heading far below is a heading of the text.
    ("Owls hunt.\n\nAt night.\n\nThey hear.\n\n# Food\n\nMice.", "Owls hunt", "Owls hunt.\n\nAt night.\n\nThey hear.\n\n# Food\n\nMice."),
    ("# Baykuşlar\n\nGece avlanır.", "Baykuşlar", "Gece avlanır."),
    ("# 梟\n\n梟は夜に狩りをする。耳がよい。", "梟", "梟は夜に狩りをする。耳がよい。"),
    # Broken JSON, a list and an object without a text are words like others.
    ('{"title": "Owls", "summary": "They', '{"title": "Owls", "summary": "They', '{"title": "Owls", "summary": "They'),
    ("[1]", "[1]", "[1]"),
    ('{"title": "Owls"}', '{"title": "Owls"}', '{"title": "Owls"}'),
])
def test_any_text_becomes_a_draft(reply, title, body):
    draft = read(reply)
    assert (draft["title"], [row["body"] for row in draft["sections"]]) == (title, [body])
    assert published(draft)["sections"][0]["body"].strip()


def test_the_title_that_was_typed_stays_and_is_not_said_twice():
    assert read(f"# owls\n\n{TEXT}", title=" Owls ")["sections"][0]["body"] == TEXT
    other = read(f"# Night birds\n\n{TEXT}", title="Owls")
    assert (other["title"], other["sections"][0]["body"]) == ("Owls", f"# Night birds\n\n{TEXT}")


@pytest.mark.parametrize("kind", RECORDS)
def test_an_overview_is_the_first_part_of_its_page(kind):
    draft = read(f"# Owls\n\n**Owls** hunt\nat `night`. They hear well.\n\n{TEXT}", kind)
    assert [(row["id"], row["title"]) for row in draft["sections"]] == [(SUMMARY_SECTION[kind], {"problem": "Statement"}.get(kind, "Overview"))]
    assert draft["summary"] == "Owls hunt at night. They hear well."
    page = published(draft)
    assert (page["title"], page["summary"], len(page["sections"])) == ("Owls", draft["summary"], 1)
    assert (draft.get("url"), draft.get("status")) == ({"source": "https://example.org/a"}.get(kind), {"problem": "open"}.get(kind))


@pytest.mark.parametrize(("first", "summary"), [
    ("One. " + "word " * 80 + "end.", "One."),
    ("Is it 3.5 m? " + "word " * 80, "Is it 3.5 m?"),
    ("word " * 80, ("word " * 60).strip()[:299].rsplit(" ", 1)[0] + "…"),
    ("夜。" + "梟" * 400 + "。", "夜。"),
    ("x" * 400, "x" * 299 + "…"),
])
def test_a_long_first_paragraph_gives_whole_sentences(first, summary):
    found = read(f"# Owls\n\n{first}")["summary"]
    assert found == summary
    assert len(found) <= 300


@pytest.mark.parametrize("kind", INSTRUCTIONS)
@pytest.mark.parametrize(("body", "description", "instruction"), [
    ("Checks a claim.\n\n1. Read it.\n2. Ask.", "Checks a claim.", "1. Read it.\n2. Ask."),
    ("1. Read it.\n2. Ask.", "Read it. Ask.", "1. Read it.\n2. Ask."),
    ("Read it, then ask.", "Read it, then ask.", "Read it, then ask."),
    # A long first paragraph is a part of the instruction.
    ("Read it. " + "word " * 130 + "\n\nAsk.", "Read it.", "Read it. " + "word " * 130 + "\n\nAsk."),
])
def test_a_prompt_and_a_skill_have_a_sentence_and_an_instruction(kind, body, description, instruction):
    draft = read(f"# Check\n\n{body}", kind)
    assert (draft["title"], draft["description"], draft["instruction"]) == ("Check", description, instruction)
    assert published(draft)["title"] == "Check"


def test_an_answer_in_json_still_works():
    """A site can have an instruction of its own that asks for it."""
    whole = {"title": "Owls", "summary": "They hunt.", "domains": ["Birds!", "", 3], "sections": [{"id": "Idea", "title": "", "body": "They fly."}, {"id": "idea", "body": "Again."}, {"id": "x"}, None],
             "evidence_gaps": ["No count", 4], "related_questions": "none"}
    draft = read("```json\n" + json.dumps(whole) + "\n```")
    assert [(row["id"], row["body"]) for row in draft["sections"]] == [("summary", "They hunt."), ("idea", "They fly."), ("idea-2", "Again.")]
    assert (draft["domains"], draft["evidence_gaps"], draft["related_questions"]) == (["birds"], ["No count"], [])
    assert len(published(draft)["sections"]) == 4
    # It is one only when it is the whole answer: an example in a text stays an example.
    example = '# The format\n\nAn entry looks so:\n\n```json\n{"title": "Owls", "summary": "They hunt."}\n```'
    assert read(example)["title"] == "The format"
    skill = read(json.dumps({"title": "Check", "instruction": "Read it. Ask."}), "skill")
    assert read(json.dumps({"summary": "They hunt. At night."}))["title"] == "They hunt"
    assert (skill["description"], skill["instruction"]) == ("Read it. Ask.", "Read it. Ask.")


def test_what_cannot_be_kept_is_said():
    out = js("""return [caught(() => draft.read('topic', ' \\n ')), caught(() => draft.read('topic', '# T\\n\\n' + 'x'.repeat(50010))), caught(() => draft.read('skill', '# T\\n\\nWhy.\\n\\n' + 'x'.repeat(16001)))];""")
    assert out == ["The answer has no text.", "“Overview” is 10 characters too long.", "“Instruction” is 1 character too long."]


def test_a_changed_draft_keeps_the_rest_and_its_line_follows():
    whole = {"title": "Owls", "summary": "They hunt.", "sections": [{"id": "summary", "title": "Summary", "body": "They hunt."}, {"id": "idea", "title": "Idea", "body": "They fly."}], "evidence_gaps": ["A", "B"]}
    out = js("""const first = draft.read('topic', JSON.stringify(whole)), kept = JSON.stringify(first);
      const next = draft.change(first, ' Barn owls ', {'section:0': 'They sleep. By day.', 'section:1': 'They glide.', evidence_gaps: 'A\\n\\n C '});
      const own = draft.change({...first, summary: 'My line.'}, 'Owls', {'section:0': 'New.'});
      return {parts: draft.parts(first).map(part => [part.key, part.label, part.value]), next, own: own.summary, same: kept === JSON.stringify(first), text: draft.text(next),
        no: [caught(() => draft.change(first, ' ', {})), caught(() => draft.change(first, 'Owls', {'section:1': ' '})), caught(() => draft.change(first, 'Owls', {evidence_gaps: 'x\\n'.repeat(21)}))]};""", whole=whole)
    assert out["parts"] == [["section:0", "Summary", "They hunt."], ["section:1", "Idea", "They fly."], ["evidence_gaps", "Knowledge gaps", "A\nB"]]
    assert (out["next"]["title"], out["next"]["summary"], out["next"]["evidence_gaps"], out["own"], out["same"]) == ("Barn owls", "They sleep. By day.", ["A", "C"], "My line.", True)
    assert out["text"] == "## Summary\n\nThey sleep. By day.\n\n## Idea\n\nThey glide.\n\n## Knowledge gaps\n\n- A\n- C"
    assert out["no"] == ["Enter a title.", "“Idea” is empty. Write it first.", "“Knowledge gaps” takes 20 lines at most."]
    assert published(out["next"])["title"] == "Barn owls"


def test_a_damaged_draft_shows_what_it_has():
    out = js("""return [{kind: 'topic', title: 'T'}, {kind: 'topic', title: 'T', sections: 'no list', summary: 5}, {kind: 'source', title: 'T', sections: [null, {body: 'b'}], metadata_questions: [1, 'Who?']}, {kind: 'skill', title: 'T'}]
      .map(one => [draft.text(one), draft.parts(one).length]);""")
    assert out == [["", 1], ["", 1], ["## Part 1\n\nb\n\n## To check about this source\n\n- Who?", 2], ["", 2]]


@pytest.mark.parametrize("kind", (*RECORDS, *INSTRUCTIONS))
def test_a_model_is_asked_for_a_text(kind):
    free, typed = js("return [draft.ask(kind), draft.ask(kind, 'Owls')];", kind=kind)
    assert "Return only this text: no JSON" in free
    assert ("later, one by one" in free) == (kind in RECORDS)
    assert "The first line is the title" in free
    assert "The title is “Owls”. Do not write it again." in typed
    assert "first line is the title" not in typed


def test_the_two_ticks_speak_about_the_text_that_is_wanted():
    """Questions at the end of a skill would be a part of what an AI has to follow."""
    out = js("return ['topic', 'skill'].map(kind => [[true, true], [true, false], [false, false]].map(ticks => draft.extras(kind, ...ticks)));")
    assert out[0] == ["Say what is uncertain, and which evidence is missing. End with two or three questions that help to go on.", "Say what is uncertain, and which evidence is missing.", ""]
    assert out[1][0] == "The instruction says how to name what is uncertain and which evidence is missing. It asks to end each answer with two or three questions that help to go on."


def test_an_answer_cannot_make_the_page_slow():
    """A row of 49,000 equal signs is one that a stuck model writes. Reading it takes no longer than reading a text."""
    slow = js("""const now = () => Number(process.hrtime.bigint() / 1000000n), long = sign => sign.repeat(49000);
      return ['.' , ' ', '`', '*', '#', '\\n', '| ', '- ', '"', '\\n\\n', '。', 'a '].flatMap(sign => ['x' + long(sign) + 'y', '# T' + long(sign) + 'y', '```' + long(sign) + '\\n', '**' + long(sign) + ' y']).map(reply => {
        const start = now(); caught(() => draft.read('topic', reply)); caught(() => draft.read('skill', reply)); return [now() - start, reply.slice(0, 8)]; }).filter(([ms]) => ms > 1500);""")
    assert slow == []
