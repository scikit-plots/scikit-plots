#!/usr/bin/env python3
r"""
Check the tables that ``PDFReader(tables="lines")`` gives against random PDF pages.

A page of a real file has no right answer in it. This tool writes pages that
do: random tables, drawn in the ways that programs draw them, with the text
of every cell known. It reads them and compares every cell, and it checks that
the option loses and doubles no character of the page.

What is random: the number and the width of the columns, the rows, the text
(empty cells, wrapped lines, numbers, hyphens), its size and place in the
cell, merged cells, the drawing of the lines (:data:`STYLES`), whether the
outer frame is there, the order in which the cells are drawn, marks behind some
of the text as a highlighter leaves them, paragraphs around the table, and
turns of the table and of the page.

Usage
-----
::

    python pdf_table_check.py run --first 0 --count 1000
    python pdf_table_check.py run --count 200 --style shaded --show 5
    python pdf_table_check.py make 23 --out page.pdf
    python pdf_table_check.py programs
    python pdf_table_check.py files my-documents/ --compare

``run`` prints how many tables are right, wrong or not found, and shows the
first that are not right (``--show``). It exits 1 if a table with an outer
frame is wrong or a character is lost; ``--json`` gives the numbers for a
record. ``make`` writes the page of one seed, to look at it.

``programs`` reads a few known tables (:data:`TABLES`) as real programs draw
them, because each draws in its own way: a browser, LibreOffice, wkhtmltopdf
and LaTeX, those that are installed. It exits 1 if a table does not give the
answer that is expected of its style, and 2 if there is no such program.

``files`` reads files that you have, or all PDF files in a folder, without and
with the option. It tells how many tables there are and the time of both, and
names each file that lost or doubled a character or gave an error with the
option alone; then it exits 1. ``--compare`` asks pdfplumber, if installed, for
the table at the same place and names each table in which the two differ. That
is a list of places to look at: either of the two can be right.

Notes
-----
**Tables without a frame.** Of a table without an outer frame, a merged cell
at the edge cannot be known from the lines: nothing is drawn around it. Such
a table can come out without that row or column. These are counted apart
(``wrong_without_frame``) and do not fail the check.

**Developer notes.** The same seed gives the same page on every Python
version from 3.8 on: only ``random.Random`` methods with a fixed algorithm
are used. The page is written by hand, so no PDF library decides how a table
looks; the letters are those of Helvetica, whose widths pdfminer.six holds.
This module imports nothing from ``scikitplot`` or pdfminer.six until a page
is made or read, and its tests need neither.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import html
import importlib.util
import json
import logging
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Sequence, Tuple

#: How the lines of a table are drawn.
STYLES = (
    "lines",  # one stroke for each side of a cell
    "boxes",  # a rectangle for each cell
    "thin",  # thin filled rectangles, as office programs do
    "dotted",  # small squares
    "gaps",  # lines that stop short of each crossing
    "shaded",  # filled cells side by side and no line
    "open-rows",  # no line between the rows below the header
    "open-columns",  # a shaded header, then a line under each row only
)

#: Styles that show the rows, or the columns, by the text alone. In them every
#: row has its first and its last cell, and no cell is merged: else nothing on
#: the page would say where a row begins.
_BY_TEXT = ("open-rows", "open-columns")

_WORDS = (
    "alpha beta gamma delta 12 3.50 1,204 north total rate x yes no (a) 7% item"
    " value long-term 2023 Q1"
).split()

#: The loggers that would fill the output, and the level that is still shown.
_QUIET = {"scikitplot": logging.ERROR, "pdfminer": logging.CRITICAL}

_PARAGRAPH = (
    "Some words of a paragraph that stands before the table and fills the line"
    " of the page with text."
)


class Page(NamedTuple):
    """
    One page and what is on it.

    Attributes
    ----------
    stream : str
        The content of the page.
    rotate : int
        Its ``/Rotate``.
    rows : list of str
        The lines that the chunk of the table must have.
    settings : dict
        How the table was drawn.
    """

    stream: str
    rotate: int
    rows: List[str]
    settings: Dict[str, Any]


def helvetica(text: str, size: float) -> float:
    """Return the width of *text* in Helvetica, as pdfminer.six measures it."""
    from pdfminer.fontmetrics import FONT_METRICS  # noqa: PLC0415

    widths = FONT_METRICS["Helvetica"][1]
    return sum(widths[char] for char in text) * size / 1000


def _say(x: float, y: float, text: str, size: float) -> str:
    text = text.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
    return f"BT /F1 {size} Tf {x:.3f} {y:.3f} Td ({text}) Tj ET"


def _spans(rng: random.Random, n_rows: int, n_columns: int) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """Return the height and width of each cell in rows and columns, by its place."""
    taken = set()
    spans = {}
    for r in range(n_rows):
        for c in range(n_columns):
            if (r, c) in taken:
                continue
            high = wide = 1
            if n_rows * n_columns >= 9 and rng.random() < 0.08:
                if rng.random() < 0.5 and c + 1 < n_columns and (r, c + 1) not in taken:
                    wide = 2
                elif r + 1 < n_rows:
                    high = 2
            spans[r, c] = (high, wide)
            taken.update((r + i, c + j) for i in range(high) for j in range(wide))
    return spans


def _wrap(words: List[str], room: float, size: float, width: Callable[[str, float], float]) -> List[str]:
    """Return *words* as lines that are no wider than *room*."""
    lines: List[str] = []
    for word in words:
        if lines and width(f"{lines[-1]} {word}", size) <= room:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


def _drawn_lines(
    style: str,
    xs: List[float],
    ys: List[float],
    spans: Dict[Tuple[int, int], Tuple[int, int]],
    frame: bool,
    rng: random.Random,
) -> List[str]:
    """Return the drawing of the lines of a table in one of the :data:`STYLES`."""
    n_rows, n_columns = len(ys) - 1, len(xs) - 1
    if style in ("boxes", "shaded"):
        how, out = ("f", [".9 g"]) if style == "shaded" else ("S", [])
        for (r, c), (high, wide) in spans.items():
            gap = rng.choice([0, 0, 0.5, 1]) if style == "shaded" else 0
            x0, x1, y0, y1 = xs[c] + gap, xs[c + wide] - gap, ys[r + high] + gap, ys[r] - gap
            out.append(f"{x0:.3f} {y0:.3f} {x1 - x0:.3f} {y1 - y0:.3f} re {how}")
        return [*out, "0 g"]
    if style == "open-columns":
        out = [".8 g"]
        for x0, x1 in zip(xs, xs[1:]):
            out.append(f"{x0:.3f} {ys[1]:.3f} {x1 - x0:.3f} {ys[0] - ys[1]:.3f} re f")
        return [*out, "0 g", *(f"{xs[0]:.3f} {y:.3f} m {xs[-1]:.3f} {y:.3f} l S" for y in ys[1:])]
    owner = {
        (r + i, c + j): (r, c)
        for (r, c), (high, wide) in spans.items()
        for i in range(high)
        for j in range(wide)
    }
    sides = []
    for r in range(n_rows + 1):
        for c in range(n_columns):
            inside = 0 < r < n_rows
            if inside and (owner[r, c] == owner[r - 1, c] or (style == "open-rows" and r > 1)):
                continue
            if inside or frame:
                sides.append((xs[c], ys[r], xs[c + 1], ys[r]))
    for c in range(n_columns + 1):
        for r in range(n_rows):
            inside = 0 < c < n_columns
            if inside and owner[r, c] == owner[r, c - 1]:
                continue
            if inside or frame:
                sides.append((xs[c], ys[r + 1], xs[c], ys[r]))
    if rng.random() < 0.3:
        rng.shuffle(sides)
    out = []
    for x0, y0, x1, y1 in sides:
        if style == "thin":
            out.append(f"{x0 - 0.3:.3f} {y0 - 0.3:.3f} {x1 - x0 + 0.6:.3f} {y1 - y0 + 0.6:.3f} re f")
        elif style == "dotted":
            steps = max(int(max(x1 - x0, y1 - y0) / 2), 1)
            for k in range(steps + 1):
                x, y = x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps
                out.append(f"{x - 0.25:.3f} {y - 0.25:.3f} .5 .5 re f")
        else:
            short = 2.5 if style == "gaps" and frame and y0 == y1 else 0
            out.append(f"{x0 + short:.3f} {y0:.3f} m {x1 - short:.3f} {y1:.3f} l S")
    return out


def random_page(
    seed: int, style: str | None = None, width: Callable[[str, float], float] = helvetica
) -> Page | None:
    """
    Return the page of a seed.

    Parameters
    ----------
    seed : int
        The same seed gives the same page.
    style : str or None, optional
        One of :data:`STYLES`; ``None`` draws one at random. Default: ``None``.
    width : callable, optional
        ``width(text, size)`` in points. Default: :func:`helvetica`.

    Returns
    -------
    Page or None
        ``None`` if what came out is no table: text in one row or one column
        only, or at least as many merged cells with text as others.
    """
    rng = random.Random(seed)
    drawn = rng.choice(STYLES)
    style = style or drawn
    by_text = style in _BY_TEXT
    size, margin = rng.choice([7, 8, 9, 10, 12]), rng.choice([0, 1.5, 2, 3, 4, 6])
    if by_text:
        margin = max(margin, 0.25 * size)  # else the columns touch
    elif style == "shaded":
        margin = margin or 1.5  # else nothing tells a cell from a mark
    n_rows, n_columns = rng.randint(2, 9), rng.randint(2, 6)
    widths = [rng.uniform(45, 85) for _ in range(n_columns)]
    xs = [40.0]
    for one in widths:
        xs.append(xs[-1] + one)
    spans = _spans(rng, n_rows, n_columns)
    if by_text:
        spans = {(r, c): (1, 1) for r in range(n_rows) for c in range(n_columns)}

    cells = [[""] * n_columns for _ in range(n_rows)]
    lines: Dict[Tuple[int, int], List[str]] = {}
    heights = [size * 1.2 + 2 * margin] * n_rows
    for (r, c), (high, wide) in spans.items():
        room = xs[c + wide] - xs[c] - 2 * margin
        words = [rng.choice(_WORDS) for _ in range(rng.choice([0, 1, 1, 1, 2, 3, 6]))]
        words = [word for word in words if width(word, size) <= room]
        if not words and (r == 0 or (by_text and c in (0, n_columns - 1))):
            words = ["x"]
        lines[r, c] = _wrap(words, room, size, width)
        cells[r][c] = " ".join(words)
        needed = (len(lines[r, c]) * size * 1.2 + 2 * margin) / high
        for i in range(high):
            heights[r + i] = max(heights[r + i], needed)
    ys = [700.0]
    for one in heights:
        ys.append(ys[-1] - one)

    frame = rng.random() > 0.2 or style in ("boxes", "shaded", *_BY_TEXT)
    by_column = rng.random() < 0.2 and not by_text
    marked = rng.random() < 0.25 and margin > 0
    align, valign = [rng.choice("lcr") for _ in xs], rng.choice("tmb")
    if by_text:
        valign = "t"
    said = []
    for r, c in sorted(spans, key=(lambda place: place[::-1]) if by_column else None):
        high, wide = spans[r, c]
        rest = ys[r] - ys[r + high] - 2 * margin - len(lines[r, c]) * size * 1.2
        y = ys[r] - margin - {"t": 0, "m": rest / 2, "b": rest}[valign] - 0.95 * size
        for text in lines[r, c]:
            long = width(text, size)
            x = {
                "l": xs[c] + margin,
                "c": (xs[c] + xs[c + wide] - long) / 2,
                "r": xs[c + wide] - margin - long,
            }[align[c]]
            if marked and rng.random() < 0.4:
                said.append(f"1 1 0 rg {x:.3f} {y - size / 4:.3f} {long:.3f} {size * 1.2:.3f} re f 0 g")
            if rng.random() < 0.5:
                said.append(_say(x, y, text, size))
            else:
                for word in text.split(" "):
                    said.append(_say(x, y, word, size))
                    x += width(f"{word} ", size)
            y -= size * 1.2
    before = [_say(40, 714 + 12 * k, _PARAGRAPH, 9) for k in range(rng.randint(0, 3))]
    after = [_say(40, ys[-1] - 20 - 12 * k, _PARAGRAPH, 9) for k in range(rng.randint(0, 3))]
    drawing = _drawn_lines(style, xs, ys, spans, frame, rng)
    parts = [*before, *drawing, *said, *after]
    if rng.random() < 0.5:
        parts = [*drawing, *before, *said, *after]
    turn, rotate = rng.choice([0, 0, 0, 90, 180, 270]), rng.choice([0, 0, 0, 90, 270])
    stream = "\n".join(parts)
    if turn:
        a, b, x, y = {90: (0, 1, 752, -40), 180: (-1, 0, 612, 792), 270: (0, -1, -100, 700)}[turn]
        stream = f"q {a} {b} {-b} {a} {x} {y} cm\n{stream}\nQ"

    columns = [c for c in range(n_columns) if any(row[c] for row in cells)]
    rows = ["\t".join(row[c] for c in columns).rstrip("\t") for row in cells if any(row)]
    filled = [span for (r, c), span in spans.items() if cells[r][c]]
    if len(rows) < 2 or len(columns) < 2 or 2 * filled.count((1, 1)) <= len(filled):
        return None
    return Page(
        stream,
        rotate,
        rows,
        {
            "style": style,
            "frame": frame,
            "rows": n_rows,
            "columns": n_columns,
            "size": size,
            "margin": margin,
            "merged": sum(span != (1, 1) for span in spans.values()),
            "by_column": by_column,
            "marked": marked,
            "turn": turn,
            "rotate": rotate,
        },
    )


def write_pdf(path: Path, page: Page) -> Path:
    """Write *page* as a PDF file with one page."""
    data = zlib.compress(page.stream.encode("latin-1"))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate %d" % page.rotate
        + b" /Contents 5 0 R /Resources << /Font << /F1 3 0 R >> >> >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream",
    ]
    out, places = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    start, size = len(out), len(objects) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    out += b"".join(b"%010d 00000 n \n" % place for place in places)
    out += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, start)
    path.write_bytes(out)
    return path


def read_chunks(path: Path, tables: str) -> List[Dict[str, Any]]:
    """Return the raw chunks that ``PDFReader`` gives of a file."""
    from scikitplot.corpus._readers._pdf import PDFReader  # noqa: PLC0415

    return list(PDFReader(input_path=path, tables=tables).get_raw_chunks())


def changed_characters(plain: List[Dict[str, Any]], chunks: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Return the characters that the option lost or doubled, and how often.

    Parameters
    ----------
    plain, chunks : list of dict
        The raw chunks of a file without and with ``tables="lines"``.

    Notes
    -----
    A table that goes on over a page has its header again in the chunk of
    each later page, whether that page prints it or not. That is not doubled.
    """
    once, now = (
        collections.Counter("".join("".join(chunk["text"].split()) for chunk in some)) for some in (plain, chunks)
    )
    again: collections.Counter = collections.Counter()
    for chunk, is_later in _table_parts(chunks):
        if is_later:
            again.update("".join(chunk["header"].split()))
    return dict((once - now) + (now - once - again))


def _table_parts(chunks: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], bool]]:
    """Return the chunks of tables, each with whether its table began on an earlier page."""
    begun: set = set()
    out = []
    for chunk in chunks:
        if chunk["section_type"] == "table":
            out.append((chunk, chunk["table_index"] in begun))
            begun.add(chunk["table_index"])
    return out


def judge(page: Page, plain: List[Dict[str, Any]], chunks: List[Dict[str, Any]]) -> str:
    """
    Compare what was read with what is on the page.

    Parameters
    ----------
    page : Page
        The page.
    plain, chunks : list of dict
        Its raw chunks without and with ``tables="lines"``.

    Returns
    -------
    str
        ``"right"``, ``"wrong"``, ``"none"`` (no table was found) or
        ``"characters"`` (the option lost or doubled some).
    """
    if changed_characters(plain, chunks):
        return "characters"
    found = [chunk["text"].split("\n") for chunk in chunks if chunk["section_type"] == "table"]
    return "right" if found == [page.rows] else "wrong" if found else "none"


def run(
    first: int,
    count: int,
    style: str | None = None,
    show: int = 3,
    read: Callable[[Path, str], List[Dict[str, Any]]] = read_chunks,
    width: Callable[[str, float], float] = helvetica,
) -> Dict[str, Any]:
    """
    Read the pages of *count* seeds and count the answers.

    Parameters
    ----------
    first, count : int
        The seeds: *first*, *first* + 1, ...
    style : str or None, optional
        See :func:`random_page`. Default: ``None``.
    show : int, optional
        How many pages that are not right to describe. Default: ``3``.
    read : callable, optional
        ``read(path, tables)``. Default: :func:`read_chunks`.
    width : callable, optional
        See :func:`random_page`. Default: :func:`helvetica`.

    Returns
    -------
    dict
        ``right``, ``wrong``, ``wrong_without_frame``, ``none`` and
        ``characters`` (counts of tables), ``no_table`` (seeds that gave none
        to read), ``by_style`` and ``examples``.
    """
    counts = dict.fromkeys(("right", "wrong", "wrong_without_frame", "none", "characters", "no_table"), 0)
    by_style: Dict[str, Dict[str, int]] = {}
    examples = []
    with tempfile.TemporaryDirectory() as folder:
        for seed in range(first, first + count):
            page = random_page(seed, style, width)
            if page is None:
                counts["no_table"] += 1
                continue
            path = write_pdf(Path(folder) / "page.pdf", page)
            chunks = read(path, "lines")
            answer = judge(page, read(path, "off"), chunks)
            if answer == "wrong" and not page.settings["frame"] and page.settings["merged"]:
                answer = "wrong_without_frame"
            counts[answer] += 1
            of_style = by_style.setdefault(page.settings["style"], {})
            of_style[answer] = of_style.get(answer, 0) + 1
            if answer != "right" and len(examples) < show:
                found = [chunk["text"] for chunk in chunks if chunk["section_type"] == "table"]
                examples.append(
                    {"seed": seed, "answer": answer, **page.settings, "right": page.rows, "found": found}
                )
    return {"first": first, "count": count, **counts, "by_style": by_style, "examples": examples}


# ---------------------------------------------------------------------------
# Tables that real programs draw
# ---------------------------------------------------------------------------

#: Known tables. ``None`` stands for a place that the cell before it covers.
TABLES: Dict[str, List[List[str | None]]] = {
    "plain": [
        ["Region", "Units", "Price"],
        ["North", "120", "3.50"],
        ["South", "95", "4.10"],
        ["West", "1,204", "0.99"],
    ],
    "wrapped": [
        ["Item", "Description", "Owner"],
        ["Valve", "A long text that does not go in one line of this column", "Ann Lee"],
        ["Pump", "Short", "Bo"],
    ],
    "empty cells": [["Name", "Score", "Note"], ["Ann", "5", ""], ["", "7", "late"], ["Cy", "", "none"]],
    "merged cells": [
        ["Region", "2023", None, "2024", None],
        ["All", "Q1", "Q2", "Q1", "Q2"],
        ["North", "1", "2", "3", "4"],
        ["South", "5", "6", "7", "8"],
    ],
}


class CellStyle(NamedTuple):
    """
    How a web page or an office document draws a table.

    Attributes
    ----------
    cell, header : str
        CSS of every cell, and what the cells of the first row have besides.
        Only names that OpenDocument has too.
    table : str
        CSS of the table, for web pages only.
    answer : str
        What reading must give (see :func:`judge`): ``"none"`` where neither
        a line nor a shaded cell parts the columns.
    """

    cell: str
    header: str = ""
    table: str = "border-collapse:collapse"
    answer: str = "right"


class LatexStyle(NamedTuple):
    """
    How LaTeX draws a table.

    Attributes
    ----------
    sides : str
        The upright lines left of the table, between two columns and right of it.
    lines : tuple of bool
        Whether there is a line around the table, and one below each row.
    answer : str
        See :class:`CellStyle`.
    """

    sides: Tuple[str, str, str]
    lines: Tuple[bool, bool]
    answer: str = "right"


_LINE = "1pt solid #000000"

CELL_STYLES = {
    "all lines": CellStyle(f"border:{_LINE};padding:4pt"),
    "no space in the cells": CellStyle(f"border:{_LINE};padding:0pt"),
    "a line around each cell": CellStyle(
        f"border:{_LINE};padding:4pt", table="border-collapse:separate;border-spacing:2px"
    ),
    "dotted": CellStyle("border:1pt dotted #000000;padding:4pt"),
    "double": CellStyle("border:3pt double #000000;padding:4pt"),
    "thick, two colours": CellStyle(
        "border:3pt solid #000000;padding:4pt", header="border-top:3pt solid #cc0000"
    ),
    "no outer frame": CellStyle(
        f"border:{_LINE};padding:4pt", table="border-collapse:collapse;border-style:hidden"
    ),
    "shaded cells": CellStyle("border:1pt solid #ffffff;padding:4pt;background-color:#ddddff"),
    "shaded header, row lines": CellStyle(
        f"border-bottom:{_LINE};padding:4pt", header="background-color:#aabbcc"
    ),
    "row lines only": CellStyle(f"border-bottom:{_LINE};padding:4pt", answer="none"),
    "no lines": CellStyle("padding:4pt", answer="none"),
}

LATEX_STYLES = {
    "all lines": LatexStyle(("|", "|", "|"), (True, True)),
    "no lines between rows": LatexStyle(("|", "|", "|"), (True, False)),
    "no outer frame": LatexStyle(("", "|", ""), (False, False)),
    "no upright lines": LatexStyle(("", "", ""), (True, False), "none"),
}

#: Answers that differ from that of the style. Where a shaded header alone
#: parts the columns, those below a merged cell of it stay one column.
KNOWN = {("shaded header, row lines", "merged cells"): "wrong"}

_PROGRAMS = {
    "browser": ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"),
    "LibreOffice": ("soffice", "libreoffice"),
    "wkhtmltopdf": ("wkhtmltopdf",),
    "LaTeX": ("pdflatex",),
}


def _cells(row: List[str | None]) -> List[Tuple[str, int]]:
    """Return the text and the width in columns of each cell of a row."""
    out: List[Tuple[str, int]] = []
    for cell in row:
        out.append((cell, 1) if cell is not None else (out.pop()[0], 2))
    return out


def web_page(rows: List[List[str | None]], style: CellStyle) -> str:
    """Return a web page with a table between two paragraphs."""
    body = ""
    for number, row in enumerate(rows):
        tag = "td" if number else "th"
        cells = (f"<{tag} colspan={wide}>{html.escape(text)}</{tag}>" for text, wide in _cells(row))
        body += f"<tr>{''.join(cells)}</tr>"
    rules = f"table{{width:320px;{style.table}}}td,th{{{style.cell}}}th{{{style.header}}}"
    return (
        f"<!DOCTYPE html><meta charset=utf-8><style>body{{font:12px sans-serif}}{rules}</style>"
        f"<p>Text before it.</p><table>{body}</table><p>Text after it.</p>"
    )


def office_page(rows: List[List[str | None]], style: CellStyle) -> str:
    """Return the same as an OpenDocument text in one XML file."""
    names = {"office": "", "style": "", "text": "", "table": ""}
    names["fo"] = "xsl-fo-compatible"  # codespell:ignore fo
    spaces = " ".join(
        f'xmlns:{name}="urn:oasis:names:tc:opendocument:xmlns:{part or name}:1.0"' for name, part in names.items()
    )
    looks = ""
    for name, css in (("th", f"{style.cell};{style.header}"), ("td", style.cell)):
        pairs = dict(rule.split(":") for rule in css.split(";") if rule)
        looks += (
            f'<style:style style:name="{name}" style:family="table-cell"><style:table-cell-properties '
            + " ".join(f'fo:{key}="{value}"' for key, value in pairs.items())
            + "/></style:style>"
        )
    body = f'<table:table-column table:number-columns-repeated="{len(rows[0])}"/>'
    for number, row in enumerate(rows):
        body += "<table:table-row>"
        for text, wide in _cells(row):
            body += (
                f'<table:table-cell table:style-name="{"td" if number else "th"}"'
                f' table:number-columns-spanned="{wide}"><text:p>{html.escape(text)}</text:p></table:table-cell>'
                + "<table:covered-table-cell/>" * (wide - 1)
            )
        body += "</table:table-row>"
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><office:document {spaces} office:version="1.2"'
        ' office:mimetype="application/vnd.oasis.opendocument.text">'
        f"<office:automatic-styles>{looks}</office:automatic-styles><office:body><office:text>"
        f"<text:p>Text before it.</text:p><table:table>{body}</table:table><text:p>Text after it.</text:p>"
        "</office:text></office:body></office:document>"
    )


def latex_page(rows: List[List[str | None]], style: LatexStyle) -> str:
    """Return the same as a LaTeX document."""
    (left, between, right), (around, below) = style.sides, style.lines
    lines = []
    for row in rows:
        cells, place = [], 0
        for text, wide in _cells(row):
            place += wide
            side = right if place == len(row) else between
            cells.append(rf"\multicolumn{{2}}{{l{side}}}{{{text}}}" if wide > 1 else text)
        lines.append(" & ".join(cells) + r" \\")
    last = len(lines) - 1
    body = "\n".join(
        line + (r"\hline" if (around if n == last else below or n == 0) else "") for n, line in enumerate(lines)
    )
    columns = left + between.join(["p{2cm}"] * len(rows[0])) + right
    return (
        r"\documentclass{article}\hyphenpenalty=10000 \begin{document}Text before it.\par\medskip\noindent" + "\n"
        rf"\begin{{tabular}}{{{columns}}}" + (r"\hline" if around else "") + f"\n{body}\n"
        r"\end{tabular}\par\medskip Text after it.\end{document}"
    )


def installed() -> Dict[str, str]:
    """Return the path of each program of this tool that is installed, by its name."""
    found = {name: next(filter(None, map(shutil.which, files)), None) for name, files in _PROGRAMS.items()}
    return {name: path for name, path in found.items() if path}


def convert(program: str, path: str, text: str, folder: Path) -> Path | None:
    """
    Let a program make a PDF file.

    Parameters
    ----------
    program, path : str
        An item of :func:`installed`.
    text : str
        The page, in the form that the program reads.
    folder : pathlib.Path
        Where to write the page and the PDF file.

    Returns
    -------
    pathlib.Path or None
        ``None`` if the program wrote no file, or not in two minutes.
    """
    source = folder / {"LaTeX": "page.tex", "LibreOffice": "page.fodt"}.get(program, "page.html")
    source.write_text(text, encoding="utf-8")
    out = folder / "page.pdf"
    if out.exists():
        out.unlink()
    options = {
        "browser": ["--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer"]
        + [f"--print-to-pdf={out}", source.as_uri()],
        "LibreOffice": ["--headless", "--convert-to", "pdf", "--outdir", str(folder), str(source)],
        "wkhtmltopdf": ["-q", str(source), str(out)],
        "LaTeX": ["-interaction=batchmode", f"-output-directory={folder}", str(source)],
    }[program]
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        subprocess.run([path, *options], check=False, timeout=120, **quiet)  # noqa: S603
    except subprocess.TimeoutExpired:
        return None
    return out if out.exists() else None


def run_programs(
    programs: Dict[str, str],
    make: Callable[[str, str, str, Path], "Path | None"] = convert,
    read: Callable[[Path, str], List[Dict[str, Any]]] = read_chunks,
) -> List[Dict[str, Any]]:
    """
    Read the known tables as programs draw them.

    Parameters
    ----------
    programs : dict
        See :func:`installed`.
    make : callable, optional
        ``make(program, path, text, folder)``. Default: :func:`convert`.
    read : callable, optional
        ``read(path, tables)``. Default: :func:`read_chunks`.

    Returns
    -------
    list of dict
        For each table ``program``, ``style``, ``table``, ``answer`` (see
        :func:`judge`, or ``"not made"``) and ``ok``, whether it is the
        answer of the style or that of :data:`KNOWN`.
    """
    found = []
    with tempfile.TemporaryDirectory() as folder:
        for program, path in programs.items():
            write = {"LaTeX": latex_page, "LibreOffice": office_page}.get(program, web_page)
            styles = LATEX_STYLES if program == "LaTeX" else CELL_STYLES
            for style, how in styles.items():
                for table, rows in TABLES.items():
                    made, answer = make(program, path, write(rows, how), Path(folder)), "not made"
                    if made is not None:
                        lines = ["\t".join(cell or "" for cell in row).rstrip("\t") for row in rows]
                        answer = judge(Page("", 0, lines, {}), read(made, "off"), read(made, "lines"))
                    ok = answer == KNOWN.get((style, table), how.answer)
                    found.append({"program": program, "style": style, "table": table, "answer": answer, "ok": ok})
    return found


def _tell_programs(found: List[Dict[str, Any]]) -> None:
    """Print a line for each program and one for each table with another answer than expected."""
    for program in dict.fromkeys(one["program"] for one in found):
        mine = [one for one in found if one["program"] == program]
        counts = ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(one["answer"] for one in mine).items()))
        print(f"{program:12} {sum(one['ok'] for one in mine)} of {len(mine)} as expected ({counts})")
        for one in mine:
            if not one["ok"]:
                print(f"  {one['style']} / {one['table']}: {one['answer']}")


# ---------------------------------------------------------------------------
# Files that somebody has
# ---------------------------------------------------------------------------


def pdf_files(paths: Iterable[Path]) -> List[Path]:
    """Return the files among *paths* and the PDF files in the folders, each once."""
    found = set()
    for path in paths:
        if path.is_dir():
            found.update(one for one in sorted(path.rglob("*")) if one.suffix.lower() == ".pdf")
        else:
            found.add(path)
    return sorted(found)


def pdfplumber_tables(path: Path, pages: Iterable[int]) -> Dict[int, List[Tuple[Sequence[float], List[Any]]]]:
    """
    Return the tables that pdfplumber finds, with its default settings.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    pages : iterable of int
        The numbers of the pages to look at, from 0.

    Returns
    -------
    dict of int to list of tuple
        For each page the place of each table, as in the ``bbox`` of our
        chunks, and its rows.
    """
    import pdfplumber  # noqa: PLC0415

    out = {}
    with pdfplumber.open(path) as pdf:
        for number in pages:
            page = pdf.pages[number]
            out[number] = [
                ((x0, page.height - bottom, x1, page.height - top), table.extract())
                for table in page.find_tables()
                for x0, top, x1, bottom in [table.bbox]
            ]
    return out


def compare(chunk: Dict[str, Any], is_later: bool, others: List[Tuple[Sequence[float], List[Any]]]) -> str:
    """
    Compare a table with those that another reader found on the page.

    Parameters
    ----------
    chunk : dict
        A raw chunk of a table.
    is_later : bool
        Whether the table began on an earlier page: its header need not be on
        this one.
    others : list of tuple
        See :func:`pdfplumber_tables`.

    Returns
    -------
    str
        ``"same"`` if the rows have the same cells in the same order, empty
        cells and white space aside, ``"differs"``, or ``"not there"`` if the
        other reader has no table at that place.
    """

    def filled(rows: Iterable[Iterable[Any]]) -> List[List[str]]:
        cells = (["".join((cell or "").split()) for cell in row] for row in rows)
        return [row for row in ([cell for cell in row if cell] for row in cells) if row]

    def shared(box: Sequence[float]) -> float:
        (a0, b0, a1, b1), (c0, d0, c1, d1) = chunk["bbox"], box
        both = max(min(a1, c1) - max(a0, c0), 0) * max(min(b1, d1) - max(b0, d0), 0)
        return both / ((a1 - a0) * (b1 - b0) + (c1 - c0) * (d1 - d0) - both)

    rows = [line.split("\t") for line in chunk["text"].split("\n")]
    ours = [filled(rows)]
    if is_later:
        ours.append(filled(rows[chunk["header"].count("\n") + 1 :]))
    near = [(shared(box), its) for box, its in others]
    share, its = max(near, key=lambda both: both[0], default=(0, []))
    return "not there" if share < 0.3 else "same" if filled(its) in ours else "differs"


def read_files(
    files: Iterable[Path],
    others: Callable[[Path, Iterable[int]], Dict[int, List[Any]]] | None = None,
    read: Callable[[Path, str], List[Dict[str, Any]]] = read_chunks,
) -> Dict[str, Any]:
    """
    Read files without and with the option.

    Parameters
    ----------
    files : iterable of pathlib.Path
        The files.
    others : callable or None, optional
        ``others(path, pages)`` gives the tables of another reader, see
        :func:`pdfplumber_tables`. Default: ``None``, compare with none.
    read : callable, optional
        ``read(path, tables)``. Default: :func:`read_chunks`.

    Returns
    -------
    dict
        ``files``, ``pages`` (with text), ``tables`` (one that goes on over a
        page counts once), ``seconds`` without and with the option,
        ``unreadable`` (files that give an error without it too), ``errors``
        and ``characters`` (what is wrong, by file), and ``found``: ``file``,
        ``page``, ``text`` and ``compared`` of each part of a table.
    """
    result: Dict[str, Any] = {"files": 0, "pages": 0, "tables": 0, "seconds": [0.0, 0.0]}
    result.update(unreadable={}, errors={}, characters={}, found=[])
    for path in files:
        start = time.perf_counter()
        try:
            plain = read(path, "off")
        except Exception as error:  # noqa: BLE001
            result["unreadable"][str(path)] = f"{type(error).__name__}: {error}"
            continue
        middle = time.perf_counter()
        try:
            chunks = read(path, "lines")
        except Exception as error:  # noqa: BLE001
            result["errors"][str(path)] = f"{type(error).__name__}: {error}"
            continue
        result["seconds"][0] += middle - start
        result["seconds"][1] += time.perf_counter() - middle
        result["files"] += 1
        result["pages"] += len({chunk["page_number"] for chunk in plain})
        changed = changed_characters(plain, chunks)
        if changed:
            result["characters"][str(path)] = changed
        parts = _table_parts(chunks)
        result["tables"] += sum(not is_later for _, is_later in parts)
        theirs = others(path, sorted({chunk["page_number"] for chunk, _ in parts})) if others and parts else {}
        for chunk, is_later in parts:
            number = chunk["page_number"]
            one = {"file": str(path), "page": number, "text": chunk["text"]}
            if others:
                one["compared"] = compare(chunk, is_later, theirs[number])
            result["found"].append(one)
    return result


def _tell_files(result: Dict[str, Any]) -> None:
    """Print the counts, what is wrong, and the tables that another reader reads otherwise."""
    without, with_it = result["seconds"]
    print(f"{result['files']} files, {result['pages']} pages with text, {result['tables']} tables")
    print(f"{without:.1f} s without the option, {with_it:.1f} s with it")
    compared = collections.Counter(one["compared"] for one in result["found"] if "compared" in one)
    if compared:
        print("parts of tables against pdfplumber: " + ", ".join(f"{v} {k}" for k, v in sorted(compared.items())))
    for name in ("unreadable", "errors", "characters"):
        for path, what in result[name].items():
            print(f"{name}: {path}: {what}")
    for one in result["found"]:
        if one.get("compared", "same") != "same":
            first = one["text"].split("\n")[0][:80]
            print(f"{one['compared']}: {one['file']}, page {one['page']}: {first!r}")


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Hide the warnings of the readers; another program in this process gets its levels back."""
    levels = {logging.getLogger(name): level for name, level in _QUIET.items()}
    before = {logger: logger.level for logger in levels}
    try:
        for logger, level in levels.items():
            logger.setLevel(level)
        yield
    finally:
        for logger, level in before.items():
            logger.setLevel(level)


def main(argv: List[str] | None = None) -> int:
    """Run the command line; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("run", help="read random pages and compare every cell")
    check.add_argument("--first", type=int, default=0, help="first seed (default: 0)")
    check.add_argument("--count", type=int, default=1000, help="number of seeds (default: 1000)")
    check.add_argument("--show", type=int, default=3, help="pages to describe that are not right (default: 3)")
    check.add_argument("--json", action="store_true", help="print the result as JSON")
    make = commands.add_parser("make", help="write the page of one seed")
    make.add_argument("seed", type=int)
    make.add_argument("--out", type=Path, required=True, help="the PDF file to write")
    for one in (check, make):
        one.add_argument("--style", choices=STYLES, help="how the lines are drawn (default: at random)")
    drawn = commands.add_parser("programs", help="read known tables that installed programs draw")
    drawn.add_argument("--json", action="store_true", help="print the result as JSON")
    yours = commands.add_parser("files", help="read files without and with the option")
    yours.add_argument("paths", nargs="+", type=Path, help="PDF files, or folders with some")
    yours.add_argument("--compare", action="store_true", help="compare each table with that of pdfplumber")
    yours.add_argument("--json", action="store_true", help="print the result, with the text of each table, as JSON")
    options = parser.parse_args(argv)
    with quiet():
        return _run_command(options)


def _run_command(options: argparse.Namespace) -> int:
    """Do what the command line says; return the exit code."""
    if options.command == "files":
        files = pdf_files(options.paths)
        if options.compare and importlib.util.find_spec("pdfplumber") is None:
            print("--compare needs pdfplumber, which is not installed", file=sys.stderr)
            return 2
        if not files:
            print("there is no PDF file", file=sys.stderr)
            return 2
        result = read_files(files, pdfplumber_tables if options.compare else None)
        if options.json:
            print(json.dumps(result, indent=1, ensure_ascii=False))
        else:
            _tell_files(result)
        return int(bool(result["errors"] or result["characters"]))
    if options.command == "programs":
        programs = installed()
        if not programs:
            print(f"none of these programs is installed: {', '.join(_PROGRAMS)}", file=sys.stderr)
            return 2
        found = run_programs(programs)
        if options.json:
            print(json.dumps(found, indent=1, ensure_ascii=False))
        else:
            _tell_programs(found)
        return int(not all(one["ok"] for one in found))
    if options.command == "make":
        page = random_page(options.seed, options.style)
        if page is None:
            print(f"seed {options.seed} gives no table")
            return 1
        write_pdf(options.out, page)
        print(f"{options.out}: {json.dumps(page.settings)}")
        return 0
    result = run(options.first, options.count, options.style, options.show)
    if options.json:
        print(json.dumps(result, indent=1, ensure_ascii=False))
    else:
        for name, value in result.items():
            if name not in ("by_style", "examples"):
                print(f"{name:20} {value}")
        for style, counts in sorted(result["by_style"].items()):
            print(f"  {style:18} {', '.join(f'{k} {v}' for k, v in sorted(counts.items()))}")
        for example in result["examples"]:
            print(json.dumps(example, ensure_ascii=False))
    return int(bool(result["wrong"] or result["none"] or result["characters"]))


if __name__ == "__main__":
    sys.exit(main())
