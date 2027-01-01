"""A text holds what its reader can see: one rule for a field, a request, an answer and a publication.

``_readable.py`` reads a text at a publication and ``readable.js`` in the browser. Both get the same texts here.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from .. import _readable
from .._readable import bare_json, readable, readable_json

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")


def small(letters):
    """The same letters as tags: characters that no screen shows."""
    return "".join(chr(0xE0000 + ord(letter)) for letter in letters)


#: What a text becomes.
GOES = {
    "zero\u200bwidth": "zerowidth",
    "soft\u00adhyphen": "softhyphen",
    "\ufeffThe first line": "The first line",
    f"Owls{small('abc')}": "Owls",
    "a\u202eb\u202c": "ab",
    "one\u2028two": "one\u2028two",
    # Old Windows signs become what they were, and two words stay two.
    "one\u0085two": "one\ntwo",
    "don\u0092t \u0096 \u0080": "don\u2019t \u2013 \u20ac",
    "a\u0081b": "ab",
    "a\u200db\u200cc": "abc",
    "a\ufe0f": "a",
    "C++\u200e and C": "C++ and C",
    # Nothing but such characters is an empty text.
    "\u3164\u200b": "",
    "\ud83d": "",
    # One of each stays behind a letter that needs it, and not a row of them.
    "\U0001f44d\ufe0f\ufe0f\u200d\u200d": "\U0001f44d\ufe0f",
    "\U0001f44d" + "\ufe01\ufe02\ufe03": "\U0001f44d",
    "\u0645 \u200e\u200f\u200b\u0645": "\u0645 \u200e\u0645",
    # Between two letters a direction mark does nothing.
    "\u0645\u200e\u0645 a\u200fb": "\u0645\u0645 ab",
    # Each of them needs its own letter: a joiner in a script whose letters join, a line end in one without spaces.
    "\u732b\u200d\u5934\u200c\u9e70\u200b": "\u732b\u5934\u9e70",
    "\u3042\ufe0f\u3044\u200d": "\u3042\u3044",
    "\u0915\u200b\u0937": "\u0915\u0937",
    "\u0e01\u200d\u0e02": "\u0e01\u0e02",
    "\u0e01\u200b\u200b\u0e02": "\u0e01\u200b\u0e02",
    # A digit keeps the sign only as a key in a box.
    "1\ufe0f2\ufe0e": "12",
    "a\u115fb\u1160": "ab",
    "\u115f\u1160": "",
    # The other form of a letter is lost, the letter is not.
    "\u845b\U000e0100\u57ce": "\u845b\u57ce",
    # A black flag with other letters than those of a country.
    f"\U0001f3f4{small('abc')}\U000e007f": "\U0001f3f4",
    f"\U0001f3f4{small('gbabc')}\U000e007f": "\U0001f3f4",
}
#: What stays as it is, by what needs it.
STAYS = {
    "plain": "Owls hunt at night.\n\n- one\t\u00bd\u00a0m\r\n",
    "persian": "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645",
    "hindi": "\u0915\u094d\u200d\u0937",
    "mongolian": "\u182e\u180b\u1823\u180e\u1820",
    "old korean": "\u115f\u1161 \u1100\u1160 \u115f\u1160\u11a8",
    "khmer": "\u1797\u17b6\u179f\u17b6\u200b\u1781\u17d2\u1798\u17c2\u179a",
    "thai": "\u0e1e\u0e34\u0e18\u0e35\u200b\u0e23\u0e48\u0e32\u0e07",
    "burmese": "\u1019\u103c\u1014\u103a\u200b\u1019\u102c",
    "sinhala": "\u0dc1\u0dca\u200d\u0dbb\u0dd3",
    "a woman at a computer": "\U0001f469\U0001f3fd\u200d\U0001f4bb",
    "a heart on fire": "\u2764\ufe0f\u200d\U0001f525",
    "a key": "1\ufe0f\u20e3",
    "a sign as a letter": "\u00a9\ufe0e",
    "scotland": f"\U0001f3f4{small('gbsct')}\U000e007f",
    "arabic with a name": "C++\u200e \u0648\u0644\u063a\u0629",
    "hebrew": "\u05d0\u200f!",
    "chinese": "\u732b\u5934\u9e70",
    "turkish": "I\u011f\u0131r ve \u0130zmir",
}


@pytest.mark.parametrize(("text", "seen"), GOES.items(), ids=lambda value: ascii(value)[:40])
def test_what_no_screen_shows_is_taken_out(text, seen):
    assert readable(text) == seen


@pytest.mark.parametrize("text", STAYS.values(), ids=STAYS)
def test_what_a_language_or_a_picture_needs_stays(text):
    assert readable(text) == text


def test_every_text_in_the_data_is_read_and_the_data_itself_is_not_changed():
    data = {"title": "Owls\u200b", "na\u200bme": [{"deep": ["night\u00ad", 1, None, True]}], "empty": {}}
    before = json.dumps(data)
    assert readable_json(data) == ({"title": "Owls", "na\u200bme": [{"deep": ["night", 1, None, True]}], "empty": {}}, 2)
    assert json.dumps(data) == before
    assert readable_json("a\u200b") == ("a", 1)
    assert readable_json(7) == (7, 0)


def test_the_letters_alone():
    """For the look for a key: also what a language needs is no letter."""
    data = {"a": ["1\ufe0f\u20e3", "\u0645\u06cc\u200c\u062e", 3], "b\u200b": "x\u115fy"}
    assert bare_json(data) == {"a": ["1\u20e3", "\u0645\u06cc\u062e", 3], "b\u200b": "xy"}
    assert data["a"][0] == "1\ufe0f\u20e3"


def test_what_stays_can_hold_no_message():
    """In a text without a script that needs them, nothing stays of 158 marks behind 120 letters."""
    marks = "\u200b\u200c\u200d\u200e\u200f\ufe00\ufe0e\ufe0f\u2060\U000e0100\U000e0161\u115f"
    for letter in "\u3042\u732b\ud55c\u03b1\u0436a1":
        text = "".join(letter + marks[place % len(marks)] + marks[place * 5 % len(marks)] for place in range(120))
        assert readable(text) == letter * 120


def test_data_can_be_very_deep():
    data = inner = []
    for _ in range(50_000):
        inner.append([])
        inner = inner[0]
    inner.append("x\u200b")
    found, removed = readable_json(data)
    while isinstance(found, list):
        found = found[0]
    assert (found, removed) == ("x", 1)


def mixtures(number=20_000):
    """Texts of everything that the rule knows, in any order."""
    choice = random.Random(5)  # noqa: S311 - a test
    letters = [*"\u00ad\u200b\u200c\u200d\u200e\u200f\u061c\u180b\u180e\ufe00\ufe0e\ufe0f\u202e\ufeffab1# \n\u0645\u0915\u094d\u182e\u845b\u2764\u00a9\u0e01\u1780\u1100\u115f\u1160\u1161\u11a8\u20e3\u0085\u0092\u05d0",
               *"\U0001f469\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f\U000e0100"]
    return ["".join(choice.choice(letters) for _ in range(choice.randint(1, 14))) for _ in range(number)]


def test_to_read_a_text_twice_changes_nothing_more():
    assert [text for text in mixtures() if readable(readable(text)) != readable(text)] == []


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_the_browser_has_the_same_rule():
    texts = [*GOES, *STAYS.values(), *mixtures()]
    unseen = re.compile(_readable._UNSEEN)
    code = """const fs = require('fs'), window = {}, document = {addEventListener() {}}, texts = JSON.parse(fs.readFileSync(0, 'utf8'));
      eval(fs.readFileSync(process.argv[1], 'utf8')); const ignored = [];
      for (let sign = 0; sign < 0x110000; sign += 1) if (/\\p{Default_Ignorable_Code_Point}/u.test(String.fromCodePoint(sign))) ignored.push(sign);
      process.stdout.write(JSON.stringify([texts.map(window.AI_LEARN_READABLE.text), ignored, window.AI_LEARN_READABLE.json({a: ['x\\u200b', {b: 'y\\u00ad'}], n: 1, e: null}), texts.map(window.AI_LEARN_READABLE.bare)]));"""
    done = subprocess.run([NODE, "-e", code, str(HERE.parent / "_static" / "readable.js")], input=json.dumps(texts),
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    said, ignored, data, bare = json.loads(done.stdout)
    assert bare == bare_json(texts)
    assert [(text, one, readable(text)) for text, one in zip(texts, said) if one != readable(text)] == []
    assert data == {"a": ["x", {"b": "y"}], "n": 1, "e": None}
    # Nothing of the list of Unicode is missing.
    assert [sign for sign in ignored if not unseen.fullmatch(chr(sign))] == []
