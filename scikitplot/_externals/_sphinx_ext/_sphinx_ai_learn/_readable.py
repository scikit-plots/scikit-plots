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
What a language or a picture needs stays: a joiner inside a Persian, Hindi or
Mongolian word, the joiner of a family emoji, a flag, and a direction mark in a text
with Arabic or Hebrew letters.

**Developer notes.** ``_static/readable.js`` is the same rule for the browser.
``tests/test__readable.py`` gives both the same texts and compares the results. The
characters are those that Unicode calls *default ignorable*, without the two fillers
of old Korean, and with the C1 controls, the marks of an annotation and half a
character. The other controls have a rule of their own: a publication refuses them.
To read a text twice changes nothing more.

A publication takes them out first. Everything that comes after it, such as the look
for a key or a token, reads the text that is published.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["readable", "readable_json"]

_UNSEEN = (
    "[\u0080-\u009f\u00ad\u034f\u061c\u17b4\u17b5\u180b-\u180f\u200b-\u200f"
    "\u202a-\u202e\u2060-\u206f\u3164\ud800-\udfff\ufe00-\ufe0f\ufeff\uffa0"
    "\ufff0-\ufffb\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]"
)
#: England, Scotland and Wales: the flags that are written as a black flag and its letters.
_FLAG = (
    "\U0001f3f4\U000e0067\U000e0062"
    "(?:\U000e0065\U000e006e\U000e0067|\U000e0073\U000e0063\U000e0074|\U000e0077\U000e006c\U000e0073)"
    "\U000e007f"
)
#: What a character needs that stands right behind a letter or a picture, one of each.
_NEEDED = (
    "[#*0-9\u00a9\u00ae][\ufe0e\ufe0f]"
    "|[\u1820-\u18aa](?:[\u180b-\u180d\u180f][\u180e\u200c\u200d]?|[\u180e\u200c\u200d])"
    f"|(?!{_UNSEEN})[\u0590-\U0010ffff](?:[\ufe0e\ufe0f][\u200c\u200d]?|[\u200c\u200d])"
)
#: One mark for the direction, where letters run from right to left.
_DIRECTION = "[\u061c\u200e\u200f]"
_RIGHT_TO_LEFT = re.compile(
    "[\u0590-\u061b\u061d-\u08ff\ufb1d-\ufdff\ufe70-\ufefc"
    "\U00010800-\U00010fff\U0001e800-\U0001efff]"
)
_ONE_WAY = re.compile(f"({_FLAG}|{_NEEDED})|{_UNSEEN}+")
_BOTH_WAYS = re.compile(f"({_FLAG}|{_NEEDED})|({_DIRECTION}){_UNSEEN}*|{_UNSEEN}+")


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
    rule = _BOTH_WAYS if _RIGHT_TO_LEFT.search(text) else _ONE_WAY
    return rule.sub(
        lambda found: found[found.lastindex] if found.lastindex else "", text
    )


def readable_json(value: Any) -> tuple[Any, int]:
    """
    Do the same for every text in nested JSON data, however deep.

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
    whole, removed = [value], 0
    waiting: list[Any] = [whole]
    while waiting:
        box = waiting.pop()
        for place in list(box) if isinstance(box, dict) else range(len(box)):
            item = box[place]
            if isinstance(item, str):
                box[place] = readable(item)
                removed += len(item) - len(box[place])
            elif isinstance(item, (dict, list)):
                box[place] = item.copy()
                waiting.append(box[place])
    return whole[0], removed
