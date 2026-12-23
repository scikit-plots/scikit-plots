"""A plain text is shown with its lists, in a draft exactly as when it is published."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from docutils import nodes

from .._pages import paragraphs, text_blocks

STATIC = Path(__file__).resolve().parents[1] / "_static"
NODE = shutil.which("node")

CASES = {
    "": [],
    " \n\n ": [],
    "One.\n\nTwo.": [("text", 0, ["One."]), ("text", 0, ["Two."])],
    "- a\n- b": [("bullets", 0, ["a", "b"])],
    "Intro:\n- a\n* b\n\u2022 c\n\nEnd": [("text", 0, ["Intro:"]), ("bullets", 0, ["a", "b", "c"]), ("text", 0, ["End"])],
    "- a\n\n- b": [("bullets", 0, ["a", "b"])],
    "1. a\n2) b\n\n3. c": [("numbers", 1, ["a", "b", "c"])],
    "1. a\n\nBetween\n\n2. b": [("numbers", 1, ["a"]), ("text", 0, ["Between"]), ("numbers", 2, ["b"])],
    "1. a\n1. b": [("numbers", 1, ["a"]), ("numbers", 1, ["b"])],
    "- a\n  more\n- b": [("bullets", 0, ["a\nmore", "b"])],
    "- a\n\nafter": [("bullets", 0, ["a"]), ("text", 0, ["after"])],
    "line one\nline two": [("text", 0, ["line one\nline two"])],
    # No lists: a dash inside a word or alone, a year, a decimal, a signed number, emphasis.
    "-not a list\n-": [("text", 0, ["-not a list\n-"])],
    "1999. was a year": [("text", 0, ["1999. was a year"])],
    "3.14 is pi": [("text", 0, ["3.14 is pi"])],
    "**bold** text": [("text", 0, ["**bold** text"])],
    "- a\r\n- b\r\n\r\nc": [("bullets", 0, ["a", "b"]), ("text", 0, ["c"])],
    "- <img src=x onerror=alert(1)>": [("bullets", 0, ["<img src=x onerror=alert(1)>"])],
}


@pytest.mark.parametrize(("text", "blocks"), CASES.items())
def test_a_text_is_split_into_paragraphs_and_lists(text, blocks):
    assert text_blocks(text) == blocks


@pytest.mark.skipif(NODE is None, reason="needs Node.js")
def test_the_browser_follows_the_same_rule():
    script = (
        "const fs=require('fs'),vm=require('vm');const window={dispatchEvent(){}};"
        "vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),{window,CustomEvent:class{}});"
        "const f=window.AI_LEARN_TEXT_GENERATION_API.textBlocks;"
        "process.stdout.write(JSON.stringify(JSON.parse(process.argv[2]).map(f)));"
    )
    done = subprocess.run(
        [NODE, "-e", script, str(STATIC / "text-generation-ui.js"), json.dumps(list(CASES))],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    assert [[tuple(block) for block in blocks] for blocks in json.loads(done.stdout)] == list(CASES.values())


def test_a_published_list_is_a_list_and_keeps_its_first_number():
    root = nodes.container()
    paragraphs(root, "Steps\n\n3. <b>a</b>\n4. b\n\n- c")
    text, numbers, bullets = root.children
    assert isinstance(text, nodes.paragraph)
    assert isinstance(numbers, nodes.enumerated_list)
    assert numbers["start"] == 3
    assert [item.astext() for item in numbers] == ["<b>a</b>", "b"]
    assert isinstance(bullets, nodes.bullet_list)
