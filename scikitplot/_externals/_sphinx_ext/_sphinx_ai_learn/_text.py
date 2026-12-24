# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_text.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
What a text of a record can hold, and how it is read.

A text is plain text with the few marks that people and models write every day:
paragraphs, lists, check boxes, tables, small headings, code, and bold or slanted
words. Everything else stays as it was typed.

Notes
-----
**User notes.** The marks are those of Markdown. HTML, links and pictures are no
marks: they are shown letter by letter, because anybody can write a text.

**Developer notes.** ``_static/text.js`` is the same rule for the browser, so that a
draft and an answer look as the text will look when it is published.
``tests/test__text.py`` gives both the same texts and compares the results. The
functions here are pure and know neither docutils nor Sphinx. Nothing is dropped: a
mark that is not complete is text.
"""

from __future__ import annotations

import re
from html import escape

# A year such as "1999." begins no list, so a number has three digits at most.
_ITEM = re.compile(r"[ \t]{0,3}(?:[-*\u2022]|([1-9][0-9]{0,2})[.)])[ \t]+(\S.*)")
_FENCE = re.compile(r"[ \t]{0,3}(`{3,}|~{3,})([^`]*)")
_HEADING = re.compile(r"[ \t]{0,3}#{1,6}[ \t]+(\S.*)")
_ROW = re.compile(r"[ \t]*\|")
_CELL = re.compile(r"((?:\\\||[^|])*)(?:\||$)")
_RULE = re.compile(r"(:?)-+(:?)")
_TASK = re.compile(r"\[([ xX])\][ \t]+(\S.*)", re.DOTALL)
_WORDS = re.compile(
    r"`[^`\n]+`|\*\*[^ \t\n*](?:[^*\n]*[^ \t\n*])?\*\*|\*[^ \t\n*](?:[^*\n]*[^ \t\n*])?\*"
)
_MARKS = {"**": "bold", "*": "slanted", "`": "code"}
#: The end of ``x`` in ``x**2`` or ``2*3``: a star behind it multiplies, it marks nothing.
_BEFORE = re.compile(r"[A-Za-z0-9_)\]*\\]")
_AFTER = re.compile(r"[A-Za-z0-9_*]")
_SIDES = {
    ("", ""): "",
    (":", ""): "left",
    ("", ":"): "right",
    (":", ":"): "center",
}


def _cells(line):
    """Return the cells of a line that begins with a bar. A bar after a backslash is a letter."""
    found = _CELL.findall(line.strip()[1:])
    return [cell.replace("\\|", "|").strip() for cell in found[:-1]]


def _code(lines, at):
    """Return the code that begins at a line, and the line behind it. Without a last line it goes on to the end."""
    fence = _FENCE.fullmatch(lines[at])
    if not fence:
        return None, at
    end = at + 1
    while end < len(lines):
        line = lines[end].strip()
        if line.startswith(fence[1]) and not line.strip(fence[1][0]):
            break
        end += 1
    return ("code", 0, ["\n".join(lines[at + 1 : end]).rstrip("\n")]), end + 1


def _heading(lines, at):
    """Return the heading of a line, and the line behind it."""
    found = _HEADING.fullmatch(lines[at])
    words = found and found[1].rstrip().rstrip("#").rstrip()
    return (("heading", 0, [words]), at + 1) if words else (None, at)


def _table(lines, at):
    """
    Return the table that begins at a line, and the line behind it.

    A row with too few cells is filled up. One with too many keeps the rest, bars and
    all, in its last cell.
    """
    if (
        at + 1 >= len(lines)
        or not _ROW.match(lines[at])
        or not _ROW.match(lines[at + 1])
    ):
        return None, at
    head = _cells(lines[at])
    rules = [_RULE.fullmatch(cell) for cell in _cells(lines[at + 1])]
    if not head or len(rules) != len(head) or not all(rules):
        return None, at
    rows, width, end = [], len(head), at + 2
    while end < len(lines) and _ROW.match(lines[end]):
        row = _cells(lines[end])
        rows.append(
            [
                *row[: width - 1],
                *[""] * (width - 1 - len(row)),
                " | ".join(row[width - 1 :]),
            ]
        )
        end += 1
    return ("table", 0, [[_SIDES[rule.groups()] for rule in rules], head, *rows]), end


def text_blocks(text):
    r"""
    Split a text into paragraphs, lists, tables, headings and code.

    Parameters
    ----------
    text : str
        Blank lines separate blocks. A line that begins with ``-``, ``*``, a bullet or a
        number up to 999 is a list item; the lines below it belong to it until the next
        item or blank line. A table is a line of cells between bars, a line of dashes
        with as many cells, and the rows below. A heading begins with ``#``, code stands
        between two lines of three backticks, or goes on to the end without the second.

    Returns
    -------
    list of tuple
        ``("text", 0, [paragraph])``, ``("bullets", 0, items)``, ``("numbers", first,
        items)``, ``("table", 0, [sides, head, *rows])``, ``("heading", 0, [words])`` or
        ``("code", 0, [lines])``. A side is ``"left"``, ``"right"``, ``"center"`` or
        empty. Blank lines between items do not end a list.

    Examples
    --------
    >>> text_blocks("To order:\n- [x] clamps\n- glasses")
    [('text', 0, ['To order:']), ('bullets', 0, ['[x] clamps', 'glasses'])]
    """
    blocks, fresh, at = [], True, 0
    lines = text.replace("\r\n", "\n").split("\n")
    while at < len(lines):
        line = lines[at]
        if not line.strip():
            fresh, at = True, at + 1
            continue
        block, end = next(
            (
                found
                for found in (read(lines, at) for read in (_code, _table, _heading))
                if found[0]
            ),
            (None, at),
        )
        if block:
            blocks.append(block)
            fresh, at = True, end
            continue
        item = _ITEM.fullmatch(line)
        last = blocks[-1] if blocks else None
        kind = "text" if not item else "numbers" if item[1] else "bullets"
        if (
            item
            and last
            and last[0] == kind
            and (kind == "bullets" or int(item[1]) == last[1] + len(last[2]))
        ):
            last[2].append(item[2].strip())
        elif item:
            blocks.append((kind, int(item[1] or 0), [item[2].strip()]))
        elif fresh:
            blocks.append(("text", 0, [line.strip()]))
        else:
            last[2][-1] += "\n" + line.strip()
        fresh, at = False, at + 1
    return blocks


def text_words(text):
    """
    Split a line of text at its bold and slanted words and its code.

    Parameters
    ----------
    text : str
        The words of a paragraph, an item, a cell or a heading.

    Returns
    -------
    list of tuple
        ``("", words)``, ``("code", words)``, or ``("bold", parts)`` and ``("slanted",
        parts)`` with the same kind of list inside.

    Examples
    --------
    >>> text_words("Leave by the **nearest** exit.")
    [('', 'Leave by the '), ('bold', [('', 'nearest')]), ('', ' exit.')]
    >>> text_words("x**2 + y**2")
    [('', 'x**2 + y**2')]
    """
    parts, start, at = [], 0, 0
    while True:
        found = _WORDS.search(text, at)
        if not found:
            break
        sign = next(sign for sign in _MARKS if found[0].startswith(sign))
        before = text[max(found.start() - 1, 0) : found.start()]
        after = text[found.end() : found.end() + 1]
        inside = _BEFORE.match(before) or (sign == "*" and _AFTER.match(after))
        if sign != "`" and inside:
            at = found.start() + len(sign)
            continue
        if found.start() > start:
            parts.append(("", text[start : found.start()]))
        inner = found[0][len(sign) : -len(sign)]
        parts.append((_MARKS[sign], inner if sign == "`" else text_words(inner)))
        start = at = found.end()
    if start < len(text):
        parts.append(("", text[start:]))
    return parts


def text_task(item):
    """
    Return whether a list item is done, and its words.

    Parameters
    ----------
    item : str
        A list item of :func:`text_blocks`.

    Returns
    -------
    tuple
        ``(True, words)``, ``(False, words)``, or ``(None, item)`` without a check box.
    """
    found = _TASK.fullmatch(item)
    return (found[1] != " ", found[2]) if found else (None, item)


_TAGS = {"bold": "strong", "slanted": "em"}


def _parts_html(parts):
    found = []
    for mark, inner in parts:
        if not mark:
            found.append(escape(inner))
        elif mark == "code":
            found.append(f'<code class="literal">{escape(inner)}</code>')
        else:
            found.append(f"<{_TAGS[mark]}>{_parts_html(inner)}</{_TAGS[mark]}>")
    return "".join(found)


def _words_html(text):
    return _parts_html(text_words(text))


def text_check(done):
    """Return the sign of a check box, as it is written in a text."""
    return "[x]" if done else "[ ]"


def check_html(done):
    """
    Return the check box of an item and the space behind it.

    It shows a state and is no switch. The sign stays in the page as text, drawn as a box
    by ``topic.css``: a copy of the page, its Markdown and a page without styles keep it.
    """
    state = "Done" if done else "Not done"
    return f'<span class="learn-check" role="img" aria-label="{state}">{text_check(done)}</span> '


def _item_html(item):
    done, words = text_task(item)
    if done is None:
        return f"<li>{_words_html(item)}</li>"
    return f'<li class="learn-task">{check_html(done)}{_words_html(words)}</li>'


def _row_html(tag, sides, cells):
    found = []
    for side, cell in zip(sides, cells):
        place = f' class="learn-{side}"' if side else ""
        found.append(f"<{tag}{place}>{_words_html(cell)}</{tag}>")
    return f"<tr>{''.join(found)}</tr>"


def _table_html(parts):
    sides, head, *rows = parts
    body = "".join(_row_html("td", sides, row) for row in rows)
    return (
        f'<div class="learn-table"><table><thead>{_row_html("th", sides, head)}</thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def text_html(text):
    """
    Return a text as HTML, with everything in it escaped.

    Parameters
    ----------
    text : str
        A text of a record.

    Returns
    -------
    str
        What ``AI_LEARN_TEXT.render`` of ``text.js`` puts into a page for the same text.
    """
    found = []
    for kind, first, parts in text_blocks(text):
        if kind == "table":
            found.append(_table_html(parts))
        elif kind == "code":
            found.append(f"<pre>{escape(parts[0])}</pre>")
        elif kind == "heading":
            found.append(f'<p class="rubric">{_words_html(parts[0])}</p>')
        elif kind == "text":
            found.append(f"<p>{_words_html(parts[0])}</p>")
        else:
            tag = "ul" if kind == "bullets" else "ol"
            start = f' start="{first}"' if first > 1 else ""
            found.append(f"<{tag}{start}>{''.join(map(_item_html, parts))}</{tag}>")
    return "".join(found)
