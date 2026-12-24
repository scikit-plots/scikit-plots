"""What a text of a record can hold: one rule for a published text, a draft and an answer.

``_text.py`` reads a text at the build and ``text.js`` in the browser. Both get the same texts here.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import time
from html.parser import HTMLParser
from pathlib import Path

import pytest
from docutils import nodes

from .._pages import Check, paragraphs
from .._text import text_blocks, text_html, text_words

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
TABLE = "| Item | In stock |\n|---|--:|\n| Drill | 2 |"

BLOCKS = {
    "": [],
    " \n\n ": [],
    "One.\n\nTwo.": [("text", 0, ["One."]), ("text", 0, ["Two."])],
    "line one\nline two": [("text", 0, ["line one\nline two"])],
    # Lists
    "- a\n- b": [("bullets", 0, ["a", "b"])],
    "Intro:\n- a\n* b\n\u2022 c\n\nEnd": [("text", 0, ["Intro:"]), ("bullets", 0, ["a", "b", "c"]), ("text", 0, ["End"])],
    "- a\n\n- b": [("bullets", 0, ["a", "b"])],
    "1. a\n2) b\n\n3. c": [("numbers", 1, ["a", "b", "c"])],
    "1. a\n\nBetween\n\n2. b": [("numbers", 1, ["a"]), ("text", 0, ["Between"]), ("numbers", 2, ["b"])],
    "1. a\n1. b": [("numbers", 1, ["a"]), ("numbers", 1, ["b"])],
    "- a\n  more\n- b": [("bullets", 0, ["a\nmore", "b"])],
    "- a\n\nafter": [("bullets", 0, ["a"]), ("text", 0, ["after"])],
    "- a\r\n- b\r\n\r\nc": [("bullets", 0, ["a", "b"]), ("text", 0, ["c"])],
    "- <img src=x onerror=alert(1)>": [("bullets", 0, ["<img src=x onerror=alert(1)>"])],
    "- [ ] a\n- [x] b\n- c": [("bullets", 0, ["[ ] a", "[x] b", "c"])],
    # No lists: a dash inside a word or alone, a year, a decimal.
    "-not a list\n-": [("text", 0, ["-not a list\n-"])],
    "1999. was a year": [("text", 0, ["1999. was a year"])],
    "3.14 is pi": [("text", 0, ["3.14 is pi"])],
    # Tables
    TABLE: [("table", 0, [["", "right"], ["Item", "In stock"], ["Drill", "2"]])],
    f"Shelf A:\n{TABLE}\nCount again.": [
        ("text", 0, ["Shelf A:"]), ("table", 0, [["", "right"], ["Item", "In stock"], ["Drill", "2"]]), ("text", 0, ["Count again."]),
    ],
    "|a|b\n|:-|:-:|\n|1\n|1|2|3|\n||": [("table", 0, [["left", "center"], ["a", "b"], ["1", ""], ["1", "2 | 3"], ["", ""]])],
    "|a|b|c|\n|-|-|-|\n|1|": [("table", 0, [["", "", ""], ["a", "b", "c"], ["1", "", ""]])],
    "|a\\|b|\n|-|": [("table", 0, [[""], ["a|b"]])],
    # No tables: without the dashes, with too few of them, cut off by a model, a bar in a sentence.
    "|a|b|\n|1|2|": [("text", 0, ["|a|b|\n|1|2|"])],
    "|a|b|\n|-|": [("text", 0, ["|a|b|\n|-|"])],
    "|a|b|\n|-": [("text", 0, ["|a|b|\n|-"])],
    "|a|b|": [("text", 0, ["|a|b|"])],
    "|": [("text", 0, ["|"])],
    "p(a|b) = 1\n|-|": [("text", 0, ["p(a|b) = 1\n|-|"])],
    # Code: what stands in it is no table, no heading and no list. Cut off, it goes on to the end.
    "Run:\n```sh\n# all\n- a\n\n|a|\n```\nDone": [("text", 0, ["Run:"]), ("code", 0, ["# all\n- a\n\n|a|"]), ("text", 0, ["Done"])],
    "~~~\n```\n~~~": [("code", 0, ["```"])],
    "````\n```\n````": [("code", 0, ["```"])],
    "```\na\n\n": [("code", 0, ["a"])],
    # Headings, and signs that are none.
    "## Before ##\nText": [("heading", 0, ["Before"]), ("text", 0, ["Text"])],
    "#5 is open\n# #": [("text", 0, ["#5 is open\n# #"])],
}
WORDS = {
    "Leave by the **nearest** exit.": [("", "Leave by the "), ("bold", [("", "nearest")]), ("", " exit.")],
    "*so* and `a*b*c`": [("slanted", [("", "so")]), ("", " and "), ("code", "a*b*c")],
    "**`fit`**": [("bold", [("code", "fit")])],
    "`<b>`": [("code", "<b>")],
    "\u3053\u308c\u306f**\u91cd\u8981**\u3067\u3059": [("", "\u3053\u308c\u306f"), ("bold", [("", "\u91cd\u8981")]), ("", "\u3067\u3059")],
    # A star that multiplies, calls or stands alone marks nothing.
    **{words: [("", words)] for words in (
        "x**2 + y**2", "2*3*4", "2 * 3 * 4", "(a)*b*", "*args, **kwargs", "**", "** a **", "**open", "\\*not\\*", "snake_case_name", "a ` b", "*a*b",
    )},
}  # fmt: skip


def seeded(count=600):
    """Texts of marks in any order. They are the same in every run."""
    dice = random.Random(20261224)  # noqa: S311 - no secret
    signs = ["a", "b ", "z", "*", "**", "`", "|", "\n", "\n", "\n\n", "- ", "1. ", "2. ", "[ ] ", "[x] ", "# ", "\n```\n", "|-|-|\n", "|-|\n", ":-:", "\\|", " ", "<b>", "&amp;"]
    return ["".join(dice.choice(signs) for _ in range(dice.randint(1, 30))) for _ in range(count)]


class Tree(HTMLParser):
    """The elements of a text as ``[tag, attributes, children]``, letters next to each other as one."""

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.root = ["div", {}, []]
        self.open = [self.root]
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = [tag, dict(attrs), []]
        self.open[-1][2].append(node)
        self.open.append(node)

    def handle_endtag(self, tag):
        assert self.open.pop()[0] == tag

    def handle_data(self, data):
        inside = self.open[-1][2]
        if inside and isinstance(inside[-1], str):
            inside[-1] += data
        else:
            inside.append(data)


def letters(node):
    return node if isinstance(node, str) else "".join(map(letters, node[2]))


def node(script):
    """Run a script behind ``_page.js`` in Node, with ``text.js`` as its argument, and return what it writes."""
    head = "const fs = require('fs'), vm = require('vm');\n" + (HERE / "_page.js").read_text(encoding="utf-8")
    done = subprocess.run(
        [NODE, "-", str(HERE.parent / "_static" / "text.js")],
        input=head + script, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def browser():
    """What ``text.js`` makes of a list of texts: blocks, words and the shown elements."""
    if NODE is None:
        pytest.skip("Node.js is not installed")

    def run(texts):
        script = r"""
const {document} = new Page('<div></div>'), window = {};
vm.runInNewContext(fs.readFileSync(process.argv[2], 'utf8'), {window, document});
const text = window.AI_LEARN_TEXT, joined = nodes => nodes.reduce((all, node) => {
  if (typeof node === 'string' && typeof all[all.length - 1] === 'string') all[all.length - 1] += node; else all.push(node);
  return all;
}, []);
const tree = node => node.tagName ? [node.tagName.toLowerCase(), {...node.attributes}, joined(node.childNodes.map(tree).filter(item => item !== ''))] : node.textContent;
process.stdout.write(JSON.stringify(TEXTS.map(value => {
  const root = document.createElement('div');
  text.render(root, value);
  return {blocks: text.blocks(value), words: text.words(value), shown: tree(root)};
})));
"""
        return node(script.replace("TEXTS", json.dumps(texts)))

    return run


def same(value):
    """Lists instead of tuples, as JSON has them."""
    return json.loads(json.dumps(value))


@pytest.mark.parametrize(("text", "blocks"), BLOCKS.items())
def test_a_text_is_split_into_its_blocks(text, blocks):
    assert text_blocks(text) == blocks


@pytest.mark.parametrize(("text", "words"), WORDS.items())
def test_a_line_is_split_at_its_marks(text, words):
    assert text_words(text) == words


def test_the_browser_follows_the_same_rule(browser):
    """A draft and an answer look exactly as the text will look when it is published."""
    texts = [*BLOCKS, *WORDS, *seeded()]
    for text, there in zip(texts, browser(texts)):
        assert there["blocks"] == same(text_blocks(text)), text
        assert there["words"] == same(text_words(text)), text
        assert there["shown"] == same(Tree(text_html(text)).root), text


def test_nothing_of_a_text_is_lost():
    for text in [*WORDS, *seeded()]:
        shown = letters(Tree(text_html(text)).root)
        assert re.findall(r"[abz]|<b>|&amp;", shown) == re.findall(r"[abz]|<b>|&amp;", text), text


def test_a_published_text_says_the_same_as_its_html():
    """The nodes for a page, a PDF and plain text hold the words of the HTML, in the same order."""
    for text in [*BLOCKS, *seeded(200)]:
        root = nodes.container()
        paragraphs(root, text)
        assert re.sub(r"\s", "", root.astext()) == re.sub(r"\s", "", letters(Tree(text_html(text)).root)), text


def test_a_published_text_is_made_of_nodes():
    root = nodes.container()
    paragraphs(root, f"Steps\n\n3. <b>a</b>\n4. b\n\n- [x] c\n- d\n\n{TABLE}\n\n## Then\n```\n# x\n```\n**e** *f* `g`")
    text, numbers, bullets, table, heading, code, words = root.children
    assert isinstance(text, nodes.paragraph)
    assert (type(numbers), numbers["start"], [item.astext() for item in numbers]) == (nodes.enumerated_list, 3, ["<b>a</b>", "b"])
    task, plain = bullets
    assert (task["classes"], plain["classes"]) == (["learn-task"], [])
    assert [(type(node), node["done"]) for node in task[0] if not isinstance(node, nodes.Text)] == [(Check, True)]
    group = table[0][0]
    assert (table["classes"], group["cols"]) == (["learn-table"], 2)
    head, body = (node for node in group if not isinstance(node, nodes.colspec))
    assert [cell.astext() for cell in head[0]] == ["Item", "In stock"]
    assert [node["colwidth"] for node in group if isinstance(node, nodes.colspec)] == [8, 8]
    assert [(cell.astext(), cell["classes"]) for cell in body[0]] == [("Drill", []), ("2", ["learn-right"])]
    assert (type(heading), heading.astext()) == (nodes.rubric, "Then")
    assert (type(code), code.astext()) == (nodes.literal_block, "# x")
    assert [type(node) for node in words] == [nodes.strong, nodes.Text, nodes.emphasis, nodes.Text, nodes.literal]


@pytest.mark.parametrize("sign", ["*a ", "**a", "|a", "`", "|-", "# ", " ", "\\|", "```a\n", "- \n", "|a|\n|-|\n", "_*_"])
def test_a_long_text_of_marks_is_read_at_once(sign):
    text = (sign * 50000)[:50000]
    started = time.perf_counter()
    text_html(text)
    assert time.perf_counter() - started < 5


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_an_answer_puts_links_only_where_a_source_is():
    """``plain`` gets the words without a mark, also those in a cell and in bold words, and never code."""
    script = r"""
const {document} = new Page('<div></div>'), window = {}, root = document.createElement('div'), asked = [];
vm.runInNewContext(fs.readFileSync(process.argv[2], 'utf8'), {window, document});
window.AI_LEARN_TEXT.render(root, '# A [1]\n**b [2]** `[3]`\n\n|[4]|\n|-|', {heading: 'h2', plain: words => { asked.push(words); return [words]; }});
process.stdout.write(JSON.stringify([asked, root.childNodes[0].tagName]));
"""
    assert node(script) == [["A [1]", "b [2]", " ", "[4]"], "H2"]
