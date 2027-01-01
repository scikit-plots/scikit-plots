# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_readable.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
A text holds what its reader can see, and nothing else.

Text from a web page, a PDF or an office program often brings characters that no
screen shows: soft hyphens, zero-width spaces, marks for the direction of a line.
They count as letters, they make two equal titles different, and a reader who checks
a draft cannot know that they are there.

Notes
-----
**User notes.** Such characters are taken out, and the page says how many there were.
What a language or a picture needs stays, one behind each letter or picture: a joiner
in a Persian, Hindi or Mongolian word, the place where a line may break in Khmer, Thai
or Burmese, the joiner of a family emoji, a key such as 1 in a box, a flag, and a
direction mark beside a sign or a space in a text with Arabic or Hebrew letters.

One thing is lost: the sign that chooses another form of a Chinese or Japanese letter,
as some names have it. The letter itself stays.

Old Windows files have signs and line ends in a place where Unicode has controls. They
become what they were: a quotation mark, a dash, a new line.

**Developer notes.** ``_static/readable.js`` is the same rule for the browser.
``tests/test__readable.py`` gives both the same texts and compares the results. The
characters are those that Unicode calls *default ignorable*, with the controls that
Windows had no letter for, the marks of an annotation and half a character. The other
controls have a rule of their own: a publication refuses them. To read a text twice
changes nothing more.

A publication takes them out first. Everything that comes after it, such as the look
for a key or a token, reads the text that is published.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from unicodedata import category

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["bare_json", "readable", "readable_json"]

# A range beyond U+FFFF is written for ``re`` (two backslashes): CodeQL reads such a character in
# the source as U+FFFD, and then sees ranges that overlap.
_UNSEEN = (
    "[\u0080-\u009f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f"
    "\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ud800-\udfff\ufe00-\ufe0f\ufeff"
    "\uffa0\ufff0-\ufffb\\U0001bca0-\\U0001bca3\\U0001d173-\\U0001d17a"
    "\\U000e0000-\\U000e0fff]"
)
#: England, Scotland and Wales: the flags that are written as a black flag and its letters.
_FLAG = (
    "\U0001f3f4\U000e0067\U000e0062"
    "(?:\U000e0065\U000e006e\U000e0067|\U000e0073\U000e0063\U000e0074|\U000e0077\U000e006c\U000e0073)"
    "\U000e007f"
)
#: Scripts whose letters join, and scripts that write no space between two words.
_JOINED = (
    "\u0600-\u08ff\u0900-\u0dff\u1000-\u109f\u1780-\u17ff\u1a00-\u1cff"
    "\ua800-\ua8ff\ua980-\ua9ff\uaa60-\uaa7f\uabc0-\uabff\U00011000-\U00011fff"
)
_SPACELESS = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u1950-\u19df\u1a20-\u1aaf\ua9e0-\ua9ff\uaa60-\uaadf"
_PICTURE = (
    "\u203c\u2049\u2122\u2139\u2194-\u21aa\u231a-\u23ff\u24c2\u25aa-\u27bf"
    "\u2934\u2935\u2b05-\u2b55\u3030\u303d\u3297\u3299\U0001f000-\U0001faff"
)
#: What is needed, always together with the letter or the picture that needs it, one of each.
_NEEDED = "|".join(
    (
        _FLAG,
        "[#*0-9]\ufe0f\u20e3",
        "[\u00a9\u00ae][\ufe0e\ufe0f]",
        "[\u1820-\u18aa](?:[\u180b-\u180d\u180f][\u180e\u200c\u200d]?|[\u180e\u200c\u200d])",
        # Old Korean: a filler stands for the letter that a syllable lacks.
        "\u115f\u1160(?=[\u11a8-\u11ff\ud7cb-\ud7fb])",
        "\u115f[\u1161-\u11a7\ud7b0-\ud7c6]|[\u1100-\u115e\ua960-\ua97c]\u1160",
        f"(?!{_UNSEEN})[{_SPACELESS}]\u200b",
        f"(?!{_UNSEEN})[{_JOINED}][\u200c\u200d]",
        f"[{_PICTURE}](?:[\ufe0e\ufe0f]\u200d?|\u200d)",
    )
)
#: One mark for the direction, where letters run from right to left.
_DIRECTION = "[\u061c\u200e\u200f]"
_RIGHT_TO_LEFT = re.compile(
    "[\u0590-\u061b\u061d-\u08ff\ufb1d-\ufdff\ufe70-\ufefc"
    "\\U00010800-\\U00010fff\\U0001e800-\\U0001efff]"
)
_ONE_WAY = re.compile(f"({_NEEDED})|{_UNSEEN}+")
_BOTH_WAYS = re.compile(f"({_NEEDED})|({_DIRECTION}){_UNSEEN}*|{_UNSEEN}+")
_ALL = re.compile(_UNSEEN)
#: U+0080 to U+009F as Windows wrote them, and the old line end. Five of them were never used.
_WINDOWS = dict(
    enumerate(
        "\u20ac\u0081\u201a\u0192\u201e\n\u2020\u2021\u02c6\u2030\u0160\u2039\u0152\u008d\u017d\u008f"
        "\u0090\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u02dc\u2122\u0161\u203a\u0153\u009d\u017e\u0178",
        0x80,
    )
)


def _is_letter(sign: str) -> bool:
    """Tell a letter, a mark of a letter or a number. Between two of them a direction mark does nothing."""
    return bool(sign) and category(sign)[0] in "LMN"


def _kept(found: re.Match[str]) -> str:
    """Return what stays of one place."""
    if found[1]:
        return found[1]
    if found.re is _BOTH_WAYS and found[2]:
        text, start, end = found.string, found.start(), found.end()
        if not (
            _is_letter(text[start - 1 : start]) and _is_letter(text[end : end + 1])
        ):
            return found[2]
    return ""


def readable(text: str) -> str:
    """
    Take the characters out of a text that no screen shows.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    str
        The text that a reader sees. A text without such characters comes back as
        it is.

    Examples
    --------
    >>> readable("zero\u200bwidth, soft\u00adhyphen")
    'zerowidth, softhyphen'
    """
    text = text.translate(_WINDOWS)
    rule = _BOTH_WAYS if _RIGHT_TO_LEFT.search(text) else _ONE_WAY
    return rule.sub(_kept, text)


def _each_text(value: Any, change: Callable[[str], str]) -> tuple[Any, int]:
    """Change every text in nested JSON data, and count the characters that went."""
    whole, removed = [value], 0
    waiting: list[Any] = [whole]
    while waiting:
        box = waiting.pop()
        for place in list(box) if isinstance(box, dict) else range(len(box)):
            item = box[place]
            if isinstance(item, str):
                box[place] = change(item)
                removed += len(item) - len(box[place])
            elif isinstance(item, (dict, list)):
                box[place] = item.copy()
                waiting.append(box[place])
    return whole[0], removed


def bare_json(value: Any) -> Any:
    """
    Return nested JSON data with none of these characters, also where a language needs one.

    Nobody reads this. It is for the look for a key or a token, which has letters alone.

    Examples
    --------
    >>> bare_json(["1\ufe0f\u20e3"]) == ["1\u20e3"]
    True
    """
    return _each_text(value, lambda text: _ALL.sub("", text))[0]


def readable_json(value: Any) -> tuple[Any, int]:
    """
    Do the same as :func:`readable` for every text in nested JSON data, however deep.

    Parameters
    ----------
    value : Any
        What :func:`json.loads` gives. It is not changed.

    Returns
    -------
    tuple of (Any, int)
        The data with readable texts, and how many characters were taken out. The
        names of the fields stay as they are.

    Examples
    --------
    >>> readable_json({"title": "Owls\u200b", "tags": ["night\u00ad"]})
    ({'title': 'Owls', 'tags': ['night']}, 2)
    """
    return _each_text(value, readable)
