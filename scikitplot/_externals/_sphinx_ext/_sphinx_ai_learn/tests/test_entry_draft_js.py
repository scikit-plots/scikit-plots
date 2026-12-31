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


def whole(reply, kind="topic", title="", url="https://example.org/a"):
    return js("return draft.read(kind, reply, {title, url});", reply=reply, kind=kind, title=title, url=url)


def answer(reply, kind="topic", title=""):
    """The draft of an answer, and what came with it that is no text."""
    out = whole(reply, kind, title)
    return out["draft"], out["aside"]


def read(reply, kind="topic", title=""):
    """The draft of an answer that is nothing but a text."""
    draft, aside = answer(reply, kind, title)
    assert aside == ""
    return draft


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
    # The name of a part is no title, and it stays where it stands.
    ("Owls hunt at night.\n\n**How they hear**\n\nTheir ears are not level.", "Owls hunt at night", "Owls hunt at night.\n\n**How they hear**\n\nTheir ears are not level."),
    ("Owls hunt at night.\n\n## Food\n\nMice.", "Owls hunt at night", "Owls hunt at night.\n\n## Food\n\nMice."),
    ("## What it is\n\nA bird.\n\n## Food\n\nMice.", "A bird", "## What it is\n\nA bird.\n\n## Food\n\nMice."),
    ("## Barn owls\n\nThey fly.\n\n## Eagle owls\n\nThey sit.", "They fly", "## Barn owls\n\nThey fly.\n\n## Eagle owls\n\nThey sit."),
    ("**Night**\n\nThey hunt.\n\n**Day**\n\nThey sleep.", "They hunt", "**Night**\n\nThey hunt.\n\n**Day**\n\nThey sleep."),
    ("## Owls\n\nThey fly.\n\n### Food\n\nMice.", "Owls", "They fly.\n\n### Food\n\nMice."),
    # A first line without a mark and without an end is a title, too. A list and a sentence are none.
    (f"Owls\n\n{TEXT}", "Owls", TEXT),
    ("- Owls\n\nThey fly.", "They fly", "- Owls\n\nThey fly."),
    ("Owls hunt.\n\nAt night.", "Owls hunt", "Owls hunt.\n\nAt night."),
    # Marks and signs of a title.
    ("# **Title:** Owls\n\nThey fly.", "Owls", "They fly."),
    ("# “Hello” and “goodbye”\n\nTwo words.", "“Hello” and “goodbye”", "Two words."),
    ("# 'Owls'\n\nThey fly.", "Owls", "They fly."),
    # Where a sentence ends.
    ("Dr. Smith counted owls. There were 3.", "Dr. Smith counted owls", "Dr. Smith counted owls. There were 3."),
    ("Some birds, e.g. owls, hunt at night. Others sleep.", "Some birds, e.g. owls, hunt at night", "Some birds, e.g. owls, hunt at night. Others sleep."),
    ("J. K. Smith vs. the owls. It ended well.", "J. K. Smith vs. the owls", "J. K. Smith vs. the owls. It ended well."),
    ("The genus Strix sp. hunts at night. Others sleep.", "The genus Strix sp. hunts at night", "The genus Strix sp. hunts at night. Others sleep."),
    ("**In short:**\n\nOwls hunt.", "Owls hunt", "**In short:**\n\nOwls hunt."),
    ("# In short:\n\nOwls hunt.", "Owls hunt", "# In short:\n\nOwls hunt."),
    # Several headings of one kind are parts.
    ("Owls fly.\n\n# Food\n\nMice.\n\n# Night\n\nThey hunt.", "Owls fly", "Owls fly.\n\n# Food\n\nMice.\n\n# Night\n\nThey hunt."),
    # Behind a long text, a file with a title is an example.
    ("Owls fly. " * 50 + "\n\n```markdown\n# Mice\n\nThey run.\n```", "Owls fly", ("Owls fly. " * 50).strip() + " \n\n```markdown\n# Mice\n\nThey run.\n```"),
    # Blocks of code that only begin and end a text.
    ("```text\nowl --hunt\n```\n\nThen it flies.\n\n```text\nowl --sleep\n```", "Then it flies", "```text\nowl --hunt\n```\n\nThen it flies.\n\n```text\nowl --sleep\n```"),
    ("```text\na\n```\n\nThen it flies.\n\n```\nb\n```", "Then it flies", "```text\na\n```\n\nThen it flies.\n\n```\nb\n```"),
    ("```md\nA\n```\n\nOr so.\n\n```md\nB\n```", "Or so", "```md\nA\n```\n\nOr so.\n\n```md\nB\n```"),
    ("Run this:\n\n```sh\nowl\n```", "Run this", "Run this:\n\n```sh\nowl\n```"),
    ("```md\n# A\n```\n\nOr so.\n\n```md\n# B\n```", "Or so", "```md\n# A\n```\n\nOr so.\n\n```md\n# B\n```"),
    # A fence around a text that has code in it.
    ("```\n# Owls\n\n```sh\nowl\n```\n\nThey fly.\n```", "Owls", "```sh\nowl\n```\n\nThey fly."),
    ("```markdown\n# Owls\n\n```\nowl\n```\n\nThey fly.\n```", "Owls", "```\nowl\n```\n\nThey fly."),
    ("````md\n# Owls\n\n```sh\nowl\n```\n````", "Owls", "```sh\nowl\n```"),
    # The answer stopped, so the fence has no end.
    ("```markdown\n# Owls\n\nThey hunt at", "Owls", "They hunt at"),
    ("```markdown\n# Owls\n\n```sh\nowl\n```\n\nThey hu", "Owls", "```sh\nowl\n```\n\nThey hu"),
    ("```markdown\n# Owls\n\n```sh\now", "Owls", "```sh\now"),
    ("```\n# Owls\n\nThey hunt at", "Owls", "They hunt at"),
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


@pytest.mark.parametrize(("reply", "aside"), [
    (f"<think>\nThe user wants owls.\n\n# No\n</think>\n\n# Owls\n\n{TEXT}", "The user wants owls.\n\n# No"),
    (f"The user wants owls. I begin now.</think>\n\n# Owls\n\n{TEXT}", "The user wants owls. I begin now."),
    (f"The user wants “owls.”</think>\n# Owls\n\n{TEXT}", "The user wants “owls.”"),
    # Some services take the first mark away.
    (f"The user wants owls.\n</think>\n\n# Owls\n\n{TEXT}", "The user wants owls."),
    (f"---\ntitle: Owls\nlicense: MIT\n---\n\n{TEXT}", "license: MIT"),
    (f"---\nname: owls-page\nlicense: MIT\n---\n\n# Owls\n\n{TEXT}", "name: owls-page\nlicense: MIT"),
])
def test_what_is_surely_no_text_stands_beside_the_draft(reply, aside):
    draft, said = answer(reply)
    assert (draft["title"], draft["sections"][0]["body"], said) == ("Owls", TEXT, aside)
    # Alone in its line, the mark needs no title behind it.
    assert answer(f"The user wants owls.\n</think>\n\n{TEXT}")[1] == "The user wants owls."


@pytest.mark.parametrize(("reply", "body"), [
    (f"Here is the overview:\n\n# Owls\n\n{TEXT}", f"Here is the overview:\n\n{TEXT}"),
    (f"Here is the overview\n\n# Owls\n\n{TEXT}", f"Here is the overview\n\n{TEXT}"),
    (f"Sure!\n\nTitle: Owls\n\n{TEXT}", f"Sure!\n\n{TEXT}"),
    (f"Here is the overview:\n\n```markdown\n# Owls\n\n{TEXT}\n```", f"Here is the overview:\n\n{TEXT}"),
    (f"```markdown\n# Owls\n\n{TEXT}\n```\n\nLet me know if you want more.", f"{TEXT}\n\nLet me know if you want more."),
    (f"Sure!\n```\n# Owls\n\n{TEXT}\n```\nIs it good?", f"Sure!\n\n{TEXT}\n\nIs it good?"),
])
def test_words_around_an_answer_stay_and_the_page_says_so(reply, body):
    """Nobody but the reader can know that they are a greeting. So they stay at their place, and the title and the line of the lists are right."""
    out = whole(reply)
    text = out["draft"]["sections"][0]["body"]
    assert (out["draft"]["title"], "\n\n".join(part for part in text.split("\n\n") if part.strip()).replace("\n\n\n", "\n\n"), out["aside"], out["around"]) == ("Owls", body, "", True)
    assert out["draft"]["summary"] == "Owls hunt at night. They hear well."
    assert whole(f"# Owls\n\n{TEXT}")["around"] is False


EXAMPLES = ["```\nOwls are blind by day.\n```", "~~~\nOwls are blind by day.\n~~~", "```text\nOwls are blind by day.\n```", "```markdown\nOwls are blind by day.\n```", "```markdown\n# My project\n\nWhat it does.\n```", '```json\n{"name": "Barn owl"}\n```',
            '```json\n{"summary": "Owls are blind by day."}\n```', '```json\n{"title": "Owls", "summary": "They are blind.", "instruction": "Say so."}\n```', '```json\n{"title": "Owl eyes", "summary": "They are blind.", "instruction": "Say so."}\n```',
            '{"title": "Owl eyes", "summary": "They are blind.", "instruction": "Say so."}', "```markdown\n# Owl eyes\n\nThey are blind.\n```", "```markdown\n# Owls are blind\n```\n\nThis heading is wrong.\n\n```\n# Owls see well\n```"]


@pytest.mark.parametrize("kind", ["topic", "skill"])
@pytest.mark.parametrize("example", EXAMPLES)
def test_an_example_never_takes_the_place_of_the_text(kind, example):
    """What a model shows as wrong would become the page, and the page would say the opposite."""
    text = f"This old text is wrong:\n\n{example}\n\nThey see well."
    out = whole(text, kind, "Owl eyes")
    assert (out["draft"]["title"], out["aside"]) == ("Owl eyes", "")
    if kind == "topic":
        assert out["draft"]["sections"][0]["body"] == text
    else:
        assert f"{out['draft']['description']}\n\n{out['draft']['instruction']}" == text


def test_an_example_in_json_stays_without_a_typed_title_too():
    text = 'An entry looks so:\n\n```json\n{"title": "Owls", "summary": "They hunt."}\n```\n\nThat is all.'
    out = whole(text)
    assert (out["draft"]["title"], out["draft"]["sections"][0]["body"], out["aside"]) == ("That is all", text, "")
    assert read('Here it is:\n{"title": "Owls", "summary": "They hunt."}')["title"] == "Here it is"
    assert read('Here it is:\n{\n  "title": "Owls"\n}')["title"] == "Here it is"
    # Within a sentence it is a part of it, and marks that are no JSON belong to the title.
    assert read('What does {"a": 1} mean in Python?\n\nIt is a dict.')["title"] == 'What does {"a": 1} mean in Python?'
    assert read('The set {"a", "b"} is small. It has two.')["title"] == 'The set {"a", "b"} is small'
    assert read('A row of data\nlike {"a": 1} is a dict. It has one key.')["title"] == 'A row of data like {"a": 1} is a dict'
    assert read('```json\n{"a": 1}\n```\n\nIt is a dict.')["title"] == "It is a dict"
    assert read("Owls [[Owl]] and {x} hunt at night. They see.")["title"] == "Owls [[Owl]] and {x} hunt at night"
    alone = '```json\n{"name": "Barn owl"}\n```'
    assert read(alone, title="Data")["sections"][0]["body"] == alone


def test_two_blocks_at_both_ends_do_not_turn_around():
    text = "```markdown\n# Owls are blind\n```\n\nThis heading is wrong.\n\n```\n# Owls see well\n```"
    assert read(text, title="Owl eyes")["sections"][0]["body"] == text


INSIDE = "Owls hunt at night.\n\n```\nowl --hunt\n```\n\nThey sleep by day."


@pytest.mark.parametrize(("reply", "title", "body"), [
    (f"```markdown\n{INSIDE}\n```", "Owls", INSIDE),
    (f"```markdown\n# Owls\n\n{INSIDE}\n```", "Owls", INSIDE),
    (f"```markdown\n{INSIDE}\n```", "", INSIDE),
    (f"```\n{INSIDE}\n```", "Owls", INSIDE),
    (f"````markdown\n{INSIDE}\n````", "Owls", INSIDE),
    ("````markdown\nOwls hunt.\n```\nowl\n```\nThey sleep.\n````", "Owls", "Owls hunt.\n```\nowl\n```\nThey sleep."),
    (f"~~~markdown\n{INSIDE}\n~~~", "Owls", INSIDE),
    ("```markdown\nOwls hunt.\n~~~\nowl\n~~~\nThey sleep.\n```", "Owls", "Owls hunt.\n~~~\nowl\n~~~\nThey sleep."),
    # The answer stopped behind the block.
    (f"```markdown\n{INSIDE}", "Owls", INSIDE),
    # Two blocks at both ends stay, however they are written.
    *((text, title, text) for title in ("Owls", "") for text in (
        "```markdown\nThey are blind\n```\n\nThis is wrong.\n\n```\nThey see\n```", "```markdown\nThey are blind\n\n```\nThis is wrong.\n\n```\nThey see\n```",
        "```markdown\nThey are blind\n```\nThis is wrong.\n```\nThey see\n```", "````markdown\nThey are blind\n````\n\nThis is wrong.\n\n````\nThey see\n````", "```markdown\n# Blind\n```\n\nThis is wrong.\n\n```\n# See\n```",
        # One of the two marks between them says it, or the name of the second block does.
        "```markdown\n# Blind\n```\n\nThis is wrong.\n```\n# See\n```", "```markdown\nThey are blind\n```\nThis is wrong.\n```\n\nThey see\n```", "```markdown\n# Blind\n```\nThis is wrong.\n```sh\nsee\n```")),
])
def test_a_block_without_a_name_inside_of_a_fence_does_not_turn_around(reply, title, body):
    """The sentences would be code, and the code a sentence, and nothing on the page would say so."""
    draft = read(reply, title=title)
    assert draft["sections"][0]["body"] == body
    assert draft["title"] == (title or ("Owls hunt at night" if body == INSIDE else "This is wrong"))


@pytest.mark.parametrize(("inner", "title"), [("Owls are blind.\n\n```\nThat is wrong. This is right:\n\n```\nThey see well.", "That is wrong"), ("Owls hunt.\n\n```\nowl --hunt\n\n```\nThey sleep.", "owl --hunt")])
def test_two_examples_and_an_entry_with_code_can_have_the_same_marks(inner, title):
    """The marks speak for two examples, and what a model shows as wrong must not become the text. So both stay as they came."""
    reply = f"```markdown\n# Owls\n\n{inner}\n```"
    for typed in ("", "Owls"):
        out = whole(reply, title=typed)
        assert (out["draft"]["title"], out["draft"]["sections"][0]["body"], out["doubts"]) == (typed or title, reply, ["code"])


@pytest.mark.parametrize(("reply", "is_unsure"), [
    # The marks say nothing: the fence is taken off, and the reader has to look.
    ("```markdown\n# Owls\n\nOwls are blind.\n```\nThat is wrong:\n```\nThey see well.\n```", True),
    ("```markdown\n# Owls\n\nOwls are blind.\n\n```\nThat is wrong:\n```\nThey see well.\n```", True),
    ("```markdown\n# Owls\n\nOwls hunt.\n```\nowl\n```\n\nThey sleep.\n```", True),
    # They stay, and nobody knows whether that is right.
    ("```\n# Owls\n\nOwls hunt.\n```\nowl\n```\nThey sleep.\n```", True),
    ("```markdown\n# Blind\n```\n\nThis is wrong.\n\n```\n# See\n```", True),
    # All of it is said.
    (f"```markdown\n# Owls\n\n{INSIDE}\n```", False),
    ("```markdown\n# Owls\n\nOwls hunt.\n\n```\nowl\n```\n```", False),
    ("```markdown\n# Owls\n\nOwls hunt.\n\n```sh\nowl\n\n```\nThey sleep.\n```", False),
    ("````markdown\n# Owls\n\nOwls hunt.\n```\nowl\n```\nThey sleep.\n````", False),
    ("```markdown\n# Owls\n\nThey hunt.\n```", False), ("# Owls\n\nThey hunt:\n```\nowl\n```\nThey sleep.", False),
    ("```\n# install it\nowl --get\n```\n\nThen it flies.", False), ("```sh\nowl\n```\n\nIt flies.\n\n```sh\nowl\n```", False),
])
def test_a_reader_is_asked_when_no_mark_says_where_code_begins(reply, is_unsure):
    assert whole(reply)["doubts"] == (["code"] if is_unsure else [])


@pytest.mark.parametrize("notes", ["Okay, I write it now</think>", "I write it now:</think>", "Plan:\n- title\n- text</think>", "Plan:\n- text\n\nNow.</think> So:", "<think>Now."])
@pytest.mark.parametrize("kind", ["topic", "skill"])
def test_a_mark_of_notes_that_stays_is_named(notes, kind):
    out = whole(f"{notes}\n\n# Owls\n\nOwls hunt.", kind)
    assert (out["doubts"], out["around"], out["aside"]) == (["notes"], False, "")
    assert notes.split("\n")[-1] in json.dumps(out["draft"], ensure_ascii=False)


@pytest.mark.parametrize(("reply", "is_asked"), [
    ("Prey is hunted.\n\n```\nowl\n```\n\nIt waits.", False), ("Run this:\n\n```\nowl --hunt\n```\n\nThen the owl waits until something moves.", False), ("Run it like this:\n\n```text\nowl\n```", False),
    ("Here it is:\n\n```\nPrey: what is hunted by an owl at night.\n```", True), ("Here is the glossary:\n\n```markdown\nPrey.\n```\n\nLet me know if you need more.", True),
    ("```\nPrey: what is hunted by an owl at night.\n```\n\nMore?", True), ("```\nPrey: what is hunted by an owl at night.\n```", False),
])
def test_an_example_in_a_text_is_no_greeting(reply, is_asked):
    assert whole(reply, title="Glossary")["around"] is is_asked
    assert js("return draft.body(reply, 'Glossary').doubts;", reply=reply) == (["words"] if is_asked else [])
    # Without a typed title an entry has the same rule.
    assert whole(reply)["around"] is is_asked


def test_a_mark_of_notes_in_the_title_is_named():
    out = whole("# Owls</think>\n\nThey hunt.")
    assert (out["draft"]["title"], out["doubts"]) == ("Owls</think>", ["notes"])


def test_a_part_has_the_doubts_of_an_entry():
    out = js("return ['Owl: a bird.', 'My plan.</think>\\n\\nOwl: a bird.', '```markdown\\nOwls are blind.\\n\\n```\\nThat is wrong:\\n\\n```\\nThey see.\\n```', '# Glossary\\n\\n```sh\\nowl </think>\\n```', 'Here it is:\\n\\n```markdown\\nOwl: a bird.\\n```\\n\\nMore?'].map(reply => draft.body(reply, 'Glossary').doubts);")
    assert out == [[], ["notes"], ["code"], [], ["words"]]


@pytest.mark.parametrize("reply", ["# Owls\n\nA model ends its notes with `</think>`.", "# Owls\n\nSo:\n\n```\nA note\n</think>\n```\n\nIt hunts.", "<think>\nA plan.\n</think>\n\n# Owls\n\nThey hunt.", "# Owls\n\nThey think."])
def test_a_mark_in_code_and_notes_that_are_out_ask_nobody(reply):
    assert whole(reply)["doubts"] == []


def test_a_greeting_before_a_fence_that_stays_is_named():
    out = whole("Here is the overview:\n\n```markdown\nOwls hunt.\n```", title="Owls")
    assert (out["around"], "```markdown" in out["draft"]["sections"][0]["body"]) == (True, True)
    assert whole("```markdown\nOwls hunt.\n```", title="Owls")["around"] is False


def test_a_text_about_the_mark_of_notes_keeps_its_beginning():
    for text in ("Every note of the model ends with </think>\n\nThe answer follows.", "A model thinks first.</think>\n\nThen it answers.", "A model ends its notes with </think>\n\n# Examples\n\nSo it looks.", "It looks so:\n\n```\nA note\n</think>\n```\n\nThe answer follows."):
        assert read(text, title="Notes")["sections"][0]["body"] == text


@pytest.mark.parametrize("reply", [
    "**Never guess.**\n\nRead the source.\n\nSay what it shows.", "**Never guess**\n\nRead the source.\n\nSay what it shows.", "Never guess\n\nRead the source.\n\nSay what it shows.",
    "## Rules for the sources\n\nRead them.\n\nSay what they show.", "Owls hunt at night.\n\n# Food\n\nThey eat mice.", "The page is a leaflet.\n\nTitle: Owls of Europe\n\nIt has maps.",
])
@pytest.mark.parametrize("kind", ["topic", "skill"])
def test_with_a_typed_title_all_of_the_text_stays(kind, reply):
    """The model was asked not to write a title, so a heading or a first line is a part of the text: in a skill it can be a rule."""
    out = whole(reply, kind, "Check")
    made = out["draft"]
    assert (made["title"], out["aside"], out["around"]) == ("Check", "", False)
    said = made["sections"][0]["body"] if kind == "topic" else made["instruction"] if made["instruction"] == reply else f"{made['description']}\n\n{made['instruction']}"
    assert said == reply


def test_a_first_line_that_names_a_skill_stays_in_it():
    for rule in ("**Never feed bread to an owl**", "Never feed bread to an owl"):
        draft = read(f"{rule}\n\nRead the source.\n\nThen ask.", "skill")
        assert (draft["title"], draft["instruction"]) == ("Never feed bread to an owl", f"{rule}\n\nRead the source.\n\nThen ask.")
        assert draft["description"] == ("Read the source." if rule[0] == "*" else "Read the source. Then ask.") or draft["description"].startswith("Read the source.")
    # One with an end is a sentence, and no title.
    assert read("**Never feed bread to an owl.**\n\nRead the source.\n\nThen ask.", "skill")["title"] == "Read the source"


def test_notes_without_an_answer_are_the_answer():
    for reply in ("<think>\nOwls.", "<think>Owls.</think>", "---\nOwls fly.\n---\n\nAt night.", "Close it with </think> there."):
        assert read(reply)["sections"][0]["body"] == reply.strip()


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
    ("One. " + "Word " * 80 + "end.", "One."),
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
    ("Read it. " + "Word " * 130 + "\n\nAsk.", "Read it.", "Read it. " + "Word " * 130 + "\n\nAsk."),
])
def test_a_prompt_and_a_skill_have_a_sentence_and_an_instruction(kind, body, description, instruction):
    draft = read(f"# Check\n\n{body}", kind)
    assert (draft["title"], draft["description"], draft["instruction"]) == ("Check", description, instruction)
    assert published(draft)["title"] == "Check"


def test_a_greeting_and_a_head_are_no_sentence_about_a_skill():
    out = whole("Here is the skill.\n\n# Check\n\nChecks a claim.\n\n1. Read it.", "skill")
    assert (out["draft"]["title"], out["draft"]["description"], out["draft"]["instruction"], out["around"]) == ("Check", "Checks a claim.", "Here is the skill.\n\n1. Read it.", True)
    head = "---\nname: check-claims\ndescription: \"Checks a claim.\"\n---\n\n"
    draft, aside = answer(head + "# Check claims\n\nFirst read it.\n\nThen ask.", "skill")
    assert (draft["title"], draft["description"], draft["instruction"], aside) == ("Check claims", "Checks a claim.", "First read it.\n\nThen ask.", "name: check-claims")
    assert read(head + "Read it. Then ask.", "skill")["title"] == "check-claims"
    # The name of a part is no title of a skill.
    draft = read("## Purpose\n\nChecks a claim.\n\n## Steps\n\n1. Read it.", "skill")
    assert (draft["title"], draft["instruction"][:10]) == ("Checks a claim", "## Purpose")


def test_an_answer_in_json_still_works():
    """A site can have an instruction of its own that asks for it."""
    whole = {"title": "Owls", "summary": "They hunt.", "domains": ["Birds!", "", 3], "sections": [{"id": "Idea", "title": "", "body": "They fly."}, {"id": "idea", "body": "Again."}, {"id": "x"}, None],
             "evidence_gaps": ["No count", 4], "related_questions": "none"}
    draft, aside = answer("```json\n" + json.dumps(whole) + "\n```")
    assert [(row["id"], row["body"]) for row in draft["sections"]] == [("summary", "They hunt."), ("idea", "They fly."), ("idea-2", "Again.")]
    assert (draft["domains"], draft["evidence_gaps"], draft["related_questions"]) == (["birds"], ["No count", "4"], ["none"])
    assert json.loads(aside) == {"domains": ["3"], "sections": [{"id": "x"}]}
    assert len(published(draft)["sections"]) == 5
    # An example in a text stays an example.
    example = '# The format\n\nAn entry looks so:\n\n```json\n{"title": "Owls", "summary": "They hunt."}\n```'
    assert read(example)["title"] == "The format"
    skill = read(json.dumps({"title": "Check", "instruction": "Read it. Ask."}), "skill")
    assert read(json.dumps({"summary": "They hunt. At night."}))["title"] == "They hunt"
    assert (skill["description"], skill["instruction"]) == ("Read it. Ask.", "Read it. Ask.")


def test_what_has_no_place_in_a_draft_stands_beside_it():
    whole = {"title": "Owls", "sections": [{"title": f"P{n}", "content": f"Text {n}."} for n in range(34)], "tone": "calm", "evidence_gaps": [f"G{n}" for n in range(22)]}
    draft, aside = answer(json.dumps(whole))
    assert ([row["body"] for row in draft["sections"]], len(draft["evidence_gaps"])) == ([f"Text {n}." for n in range(32)], 20)
    rest = json.loads(aside)
    assert (rest["tone"], rest["evidence_gaps"], [row["body"] for row in rest["sections"]]) == ("calm", ["G20", "G21"], ["Text 32.", "Text 33."])
    published(draft)


@pytest.mark.parametrize(("kind", "sent", "rest"), [
    ("topic", {"title": "Night birds", "summary": "They hunt.", "sections": [{"id": "food", "title": "Food", "body": "Mice.", "note": "Not sure."}]}, {"title": "Night birds", "sections": [{"title": "Food", "note": "Not sure."}]}),
    ("topic", {"summary": "They hunt.", "sections": {"Food": "They eat mice."}}, {"sections": {"Food": "They eat mice."}}),
    ("topic", {"summary": "They hunt.", "sections": "They eat mice."}, {"sections": "They eat mice."}),
    ("topic", {"summary": "They hunt.", "sections": ["They eat mice."]}, {"sections": ["They eat mice."]}),
    ("topic", {"summary": "They hunt.", "evidence_gaps": {"a": "No count."}}, {"evidence_gaps": [{"a": "No count."}]}),
    ("topic", {"summary": "They hunt.", "related_questions": ["Why?", {"question": "How do they hear?"}]}, {"related_questions": [{"question": "How do they hear?"}]}),
    ("topic", {"summary": "They hunt. " + "x" * 2000, "sections": [{"id": "summary", "body": "Short."}]}, {"summary": "They hunt. " + "x" * 2000}),
    ("topic", {"summary": ["They hunt."], "sections": [{"id": "food", "body": "Mice."}]}, {"summary": ["They hunt."]}),
    ("topic", {"summary": "They hunt.", "sections": [{"title": {"en": "Food"}, "body": "Mice."}]}, {"sections": [{"title": {"en": "Food"}}]}),
    ("problem", {"summary": "Why?", "status": "solved"}, {"status": "solved"}),
    ("problem", {"summary": "Why?", "status": "open", "kind": "problem"}, None),
    ("skill", {"instruction": "Read it.", "description": ["Checks", "a claim"]}, {"description": ["Checks", "a claim"]}),
])
def test_no_word_of_an_answer_in_json_is_lost(kind, sent, rest):
    """What the draft has no place for stands below it, also when a field has a form that nobody expects."""
    draft, aside = answer(json.dumps(sent), kind, "Owls")
    assert draft["title"] == "Owls"
    assert (json.loads(aside) if aside else None) == rest


def test_an_answer_that_is_too_long_is_a_draft_that_says_so():
    """Somebody waited and perhaps paid for it. It is shown whole, and shortened before it is sent."""
    out = js("""const made = (kind, reply) => { const {draft: one} = draft.read(kind, reply); return [draft.text(one).length, draft.problem(one)]; };
      return [caught(() => draft.read('topic', ' \\n ')), made('topic', '# T\\n\\n' + 'x'.repeat(50010)), made('skill', '# T\\n\\nWhy.\\n\\n' + 'x'.repeat(16001)), made('topic', JSON.stringify({title: 'T'.repeat(203), summary: 'S.'})),
        made('topic', JSON.stringify({title: 'T', summary: 'S.', evidence_gaps: ['ok', 'x'.repeat(802)]})), made('topic', '# T\\n\\nShort.')];""")
    assert out[0] == "The answer has no text."
    assert out[1] == [50010, "“Overview” is 10 characters too long."]
    assert out[2][1] == "“Instruction” is 1 character too long."
    assert out[3][1] == "“Title” is 3 characters too long."
    assert out[4][1] == "“Knowledge gaps, line 2” is 2 characters too long."
    assert out[5][1] == ""


def test_a_changed_draft_keeps_the_rest_and_its_line_follows():
    whole = {"title": "Owls", "summary": "They hunt.", "sections": [{"id": "summary", "title": "Summary", "body": "They hunt."}, {"id": "idea", "title": "Idea", "body": "They fly."}], "evidence_gaps": ["A", "B"]}
    out = js("""const first = draft.read('topic', JSON.stringify(whole)).draft, kept = JSON.stringify(first);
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
    assert ("Write only this statement" in free) == (kind == "problem")
    assert ("later, one by one" in free) == (kind in RECORDS)
    assert "The first line is the title" in free
    assert "The title is “Owls”. Do not write it again." in typed
    assert "first line is the title" not in typed


def test_the_two_ticks_speak_about_the_text_that_is_wanted():
    """Questions at the end of a skill would be a part of what an AI has to follow."""
    out = js("return ['topic', 'skill'].map(kind => [[true, true], [true, false], [false, false]].map(ticks => draft.extras(kind, ...ticks)));")
    assert out[0] == ["Say what is uncertain, and which evidence is missing. End with two or three questions that help to go on.", "Say what is uncertain, and which evidence is missing.", ""]
    assert out[1][0] == "The instruction says how to name what is uncertain and which evidence is missing. It asks to end each answer with two or three questions that help to go on."


@pytest.mark.parametrize("kind", ["topic", "skill"])
@pytest.mark.parametrize("typed", ["", "Owls"])
def test_every_word_of_a_text_is_in_its_draft(kind, typed):
    """Every order of up to four pieces, with and without a fence around them. Beside the draft stand only notes that a model wrote to itself."""
    out = js("""
      const pieces = ['Here it is:', '# Alpha', '## Beta', '**Gamma**', 'Title: Delta', 'Epsilon', 'Zeta flies. Eta too.', '- Theta\\n- Iota', '```sh\\nkappa\\n```', '```\\nlambda\\n```', '```markdown', '```', '| My |\\n| --- |\\n| Ny |', '<think>Xi</think>'];
      const words = text => (text.match(/[A-Z][a-z]+|kappa|lambda/g) || []).filter(word => word !== 'Title'), lost = [], moved = []; let count = 0;
      const look = reply => {
        const {draft: one, aside} = draft.read(kind, reply, {title: typed}), there = new Set(words([one.title === typed ? '' : one.title, draft.text(one)].join('\\n'))); count += 1;
        const notes = reply.startsWith('<think>') && aside === 'Xi';
        if (!one.title.trim() || !(aside === '' || notes) || words(reply).some(word => !there.has(word) && !(notes && word === 'Xi')) || !draft.parts(one).every(part => part.value)) lost.push(reply);
        // What is left of the text stands in its order.
        if (kind === 'topic') { const all = words(reply); let at = -1; for (const word of words(one.sections[0].body)) { const next = all.indexOf(word, at + 1); if (next < 0) { moved.push(reply); break; } at = next; } }
      };
      const grow = (row, left) => { if (row.length) { const text = row.join('\\n\\n'); look(text); look('```markdown\\n' + text + '\\n```'); look('```\\n' + text + '\\n```'); } if (left) for (const piece of pieces) if (!row.includes(piece)) grow([...row, piece], left - 1); };
      grow([], 4); return {count, lost: lost.slice(0, 5), moved: moved.slice(0, 5)};""", kind=kind, typed=typed)
    assert (out["lost"], out["moved"]) == ([], [])
    assert out["count"] > 70_000


def test_an_answer_cannot_make_the_page_slow():
    """A row of 49,000 equal signs is one that a stuck model writes. Reading it takes no longer than reading a text."""
    slow = js("""const now = () => Number(process.hrtime.bigint() / 1000000n), long = sign => sign.repeat(49000);
      return ['.' , ' ', '`', '*', '#', '\\n', '| ', '- ', '"', '\\n\\n', '。', 'a '].flatMap(sign => ['x' + long(sign) + 'y', '# T' + long(sign) + 'y', '```' + long(sign) + '\\n', '**' + long(sign) + ' y']).map(reply => {
        const start = now(); caught(() => draft.read('topic', reply)); caught(() => draft.read('skill', reply)); return [now() - start, reply.slice(0, 8)]; }).filter(([ms]) => ms > 1500);""")
    assert slow == []
