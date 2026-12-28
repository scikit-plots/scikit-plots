# scikitplot/corpus/_readers/_pdf_tables.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tables with drawn lines on the pages of a PDF file.

A PDF page has no tables, only characters and lines at positions.
:func:`find_tables` puts the lines together to a grid and each word into the
cell that holds its middle. :class:`TableChunks` follows a table over the
pages and makes the chunks that
:class:`~scikitplot.corpus._readers.PDFReader` gives with ``tables="lines"``.

**Developer note:** Without drawn lines there is no table here. A grid is read
only if nothing speaks against it (:func:`_refusal`, :func:`_open_rows`,
:func:`_goes_on`); the words of any other grid, such as that of a chart, stay
in the text of the page. The names of the directions: a *level* line runs from
left to right, an *upright* one from the bottom to the top. A table that is
turned on its page is read by turning the page (:meth:`_View.turned`), so all
that comes after sees upright text.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter, deque
from itertools import takewhile
from typing import TYPE_CHECKING, Any, Iterable, Iterator, NamedTuple, Sequence

from .._base import _is_unspaced
from ._table import _chunk

if TYPE_CHECKING:
    _Box = tuple[float, float, float, float]
    _Stroke = tuple[tuple[float, float], tuple[float, float]]
    _Cell = tuple[int, int, int, int]
    _Row = dict[int, "list[_Word]"]
    _TextLine = tuple[_Box, str]

__all__: list[str] = []

#: Lines nearer to each other than this are one line, in points; a gap of this
#: size in a line, or between two lines that meet, does not count.
_TOLERANCE = 3.0

#: How far a line may stop short of the lines it runs to. Some designs leave
#: such a gap at each crossing.
_REACH = 6.0

#: The most lines of one direction on a page, and the most cells of one grid,
#: that are looked at. An A4 page has room for some 200 rows and 100 columns.
_MAX_LINES = 2000
_MAX_CELLS = 50_000

#: A direction is level, or upright, up to this slope (about one degree).
_SLOPE = 0.02

#: The highest area, in points, that is looked at as a mark behind words.
_MAX_MARK = 60.0

#: The most rows that a header can have: a title, three levels and the units.
_MAX_HEADER = 5

#: The most lines of a note in a cell that is as wide as its table.
_MAX_NOTE = 4


class PageTable(NamedTuple):
    """
    One table of a page.

    Attributes
    ----------
    rows : list of list of str
        The text of each cell, from the top row down and from left to right.
        Rows without any text are left out, columns are not. A merged cell
        has its text in its first row and column; the other places that it
        covers are empty.
    bbox : tuple of float
        ``(x0, y0, x1, y1)`` in points, from the lower left corner of the page.
    row_bounds, column_bounds : list of tuple of float
        Where each row and each column begins and ends: for upright text
        ``(y0, y1)`` and ``(x0, x1)``, for a table turned by 90 or 270
        degrees the other way round.
    rotation : int
        The angle of its text: 0, 90 (it reads upwards), 180 or 270.
    chars : frozenset of int
        ``id()`` of each character object of the page that it holds.
    n_header : int
        How many rows its header has, see :func:`_header_rows`.
    part : bool
        Whether it is a table only as a part of the one before it, because it
        has text in one row or one column alone.
    """

    rows: list[list[str]]
    bbox: _Box
    row_bounds: list[tuple[float, float]]
    column_bounds: list[tuple[float, float]]
    rotation: int
    chars: frozenset[int]
    n_header: int
    part: bool

    def has_columns(self, bounds: list[tuple[float, ...]], rotation: int) -> bool:
        """Whether columns with these bounds stand where its own do."""
        return (
            self.rotation == rotation
            and len(self.column_bounds) == len(bounds)
            and all(
                abs(a - b) <= _TOLERANCE
                for mine, other in zip(self.column_bounds, bounds)
                for a, b in zip(mine, other)
            )
        )


class _Line(NamedTuple):
    """
    A level or upright line: its place, and where it starts and ends.

    ``firm`` is false for the side of an area that is only filled.
    """

    at: float
    start: float
    end: float
    firm: bool = True


class _Group(NamedTuple):
    """Level and upright lines that touch each other, and the box around them."""

    level: list[_Line]
    upright: list[_Line]

    @property
    def box(self) -> _Box:
        """The box around the lines."""
        return (
            min(line.start for line in self.level),
            min([a.at for a in self.level] + [b.start for b in self.upright]),
            max(line.end for line in self.level),
            max([a.at for a in self.level] + [b.end for b in self.upright]),
        )

    def turned(self, turn: int) -> _Group:
        """Return the lines as seen after turning the page by *turn* times 90 degrees."""
        flat = [_turned((a.start, a.at, a.end, a.at), turn) for a in self.level]
        tall = [_turned((a.at, a.start, a.at, a.end), turn) for a in self.upright]
        if turn % 2:
            flat, tall = tall, flat
        return _Group(
            [_Line(y, x0, x1) for x0, y, x1, _ in flat],
            [_Line(x, y0, y1) for x, y0, _, y1 in tall],
        )

    def has_columns(self) -> bool:
        """Whether an upright line stands between the ends of the level lines."""
        left = min(line.start for line in self.level) + _TOLERANCE
        right = max(line.end for line in self.level) - _TOLERANCE
        return any(left < line.at < right for line in self.upright)


class _Word(NamedTuple):
    """
    Characters that stand together; ``turn`` is their angle / 90 or ``None``.

    ``cut`` is true if only a line parts them from the word before.
    """

    chars: list[Any]
    box: _Box
    turn: Any
    cut: bool = False

    @property
    def middle(self) -> tuple[float, float]:
        """The point that decides which cell holds the word."""
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2, (y0 + y1) / 2

    @property
    def height(self) -> float:
        """The height of its characters."""
        return self.box[3] - self.box[1]

    @property
    def text(self) -> str:
        """Its characters."""
        return "".join(char.get_text() for char in self.chars)


# ---------------------------------------------------------------------------
# From the drawings and characters of a page to lines and words
# ---------------------------------------------------------------------------


def _objects(page: Any) -> Iterator[Any]:
    """Yield what *page* shows in the order it is drawn, figures opened."""
    from pdfminer.layout import LTFigure  # type: ignore[] # noqa: PLC0415

    stack = [iter(getattr(page, "drawn", page))]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
        elif isinstance(item, LTFigure):
            stack.append(iter(getattr(item, "drawn", item)))
        else:
            yield item


def _without_marks(curves: list[Any], chars: list[Any]) -> list[Any]:
    """
    Leave out the areas that only mark the words on them.

    Parameters
    ----------
    curves : list of pdfminer.layout.LTCurve
        The drawn paths of a page.
    chars : list of pdfminer.layout.LTChar
        Its characters.

    Returns
    -------
    list of pdfminer.layout.LTCurve
        A highlighter, for example, paints an area as high as a line of text
        that begins and ends with the words, give or take a space. Such an
        area is left out if no other one stands beside it: the shaded cells of
        a narrow table can be as tight, but they stand side by side.
    """
    areas = [c for c in curves if not c.stroke and min(c.width, c.height) > _TOLERANCE]
    if not areas:
        return curves

    def along(box: _Box, way: int) -> _Box:
        """Turn *box* so that text along x (0) or y (1) runs along its first axis."""
        return (box[1], box[0], box[3], box[2]) if way else box

    # The start, end and height of each character by the middle of its line.
    texts: tuple[dict[int, list[tuple[float, float, float]]], ...] = ({}, {})
    for char in chars:
        turn = _turn(char)
        if turn is not None and char.get_text().strip():
            x0, y0, x1, y1 = along(_box(char, turn), turn % 2)
            line = texts[turn % 2].setdefault(round((y0 + y1) / 2), [])
            line.append((x0, x1, y1 - y0))
    # Areas side by side leave a gap of a point or two at the most.
    corners = {
        (way, side, edge, round(box[side]), round(box[edge]))
        for way in (0, 1)
        for box in (along(area.bbox, way) for area in areas)
        for side in (0, 2)
        for edge in (1, 3)
    }

    def is_mark(way: int, box: _Box) -> bool:
        x0, y0, x1, y1 = box
        if y1 - y0 > _MAX_MARK:
            return False
        spans = sorted(
            span
            for y in range(round(y0), round(y1) + 1)
            for span in texts[way].get(y, ())
            if span[0] >= x0 - 1 and span[1] <= x1 + 1
        )
        size = max((height for _, _, height in spans), default=0.0)
        if y1 - y0 > 1.5 * size:
            return False
        space, end = 0.35 * size, x0
        for a, b, _ in spans:
            # Words are nearer to each other than the cells of a shaded row.
            if a - end > (size if end > x0 else space):
                return False
            end = max(end, b)
        return x1 - end <= space and not any(
            (way, side, edge, round(x) + dx, round(y) + dy) in corners
            for side, x in ((0, x1), (2, x0))
            for edge, y in ((1, y0), (3, y1))
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
        )

    marks = {
        id(area)
        for area in areas
        if any(is_mark(way, along(area.bbox, way)) for way in (0, 1))
    }
    return [curve for curve in curves if id(curve) not in marks]


def _drawn_lines(
    curves: Iterable[Any],
) -> tuple[list[_Line], list[_Line], list[_Stroke]]:
    """
    Sort drawn paths into level lines, upright lines and all other strokes.

    Parameters
    ----------
    curves : iterable of pdfminer.layout.LTCurve
        Lines, rectangles and other paths of a page.

    Returns
    -------
    level : list of _Line
        ``at`` is y, ``start`` and ``end`` are x.
    upright : list of _Line
        ``at`` is x, ``start`` and ``end`` are y.
    strokes : list of tuple of (point, point)
        The ends of slanted lines and curves.

    Notes
    -----
    Many programs draw a line as a thin filled rectangle, so a shape not
    wider (or not higher) than the tolerance is one line. Any other shape
    gives its straight sides.
    """
    from pdfminer.layout import LTRect  # type: ignore[] # noqa: PLC0415

    level: list[_Line] = []
    upright: list[_Line] = []
    strokes: list[_Stroke] = []
    areas: set[tuple[float, ...]] = set()
    for curve in curves:
        x0, y0, x1, y1 = curve.bbox
        wide, high = x1 - x0 > _TOLERANCE, y1 - y0 > _TOLERANCE
        if not (wide and high):
            # A line, whatever its ends look like; or a dot, which is a part of
            # a dotted line in either direction.
            if not high:
                level.append(_Line((y0 + y1) / 2, x0, x1))
            if not wide:
                upright.append(_Line((x0 + x1) / 2, y0, y1))
            continue
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        points = corners if isinstance(curve, LTRect) else list(curve.pts)
        firm = bool(curve.stroke)
        if not firm:
            # The same area painted twice is one area.
            area = tuple(round(value, 1) for point in points for value in point)
            if area in areas:
                continue
            areas.add(area)
        for p, q in zip(points, points[1:]):
            dx, dy = abs(p[0] - q[0]), abs(p[1] - q[1])
            if dx > 0 and dy <= _SLOPE * dx:
                start, end = sorted((p[0], q[0]))
                level.append(_Line((p[1] + q[1]) / 2, start, end, firm))
            elif dy > 0 and dx <= _SLOPE * dy:
                start, end = sorted((p[1], q[1]))
                upright.append(_Line((p[0] + q[0]) / 2, start, end, firm))
            elif dx or dy:
                strokes.append((p, q))
    return level, upright, strokes


def _joined(lines: list[_Line]) -> tuple[list[_Line], list[_Line]]:
    """
    Join lines that lie on each other or follow one another.

    Parameters
    ----------
    lines : list of _Line
        Lines of one direction.

    Returns
    -------
    joined : list of _Line
        Lines not further apart than the tolerance have one place, the one
        with the greatest length of line; parts of a line with a smaller gap
        are one. What is shorter than the tolerance (dots, corners) is left out.
    loose : list of _Line
        The sides of filled areas on which nothing else lies. Shaded cells
        share their sides; a coloured background behind a word, or a bar of
        a chart, does not.
    """
    joined: list[_Line] = []
    loose: list[_Line] = []
    ordered = sorted(lines)
    first = 0
    while first < len(ordered):
        stop = first
        while (
            stop < len(ordered) and ordered[stop].at - ordered[first].at <= _TOLERANCE
        ):
            stop += 1
        near = sorted(ordered[first:stop], key=lambda line: (line.start, line.end))
        length: dict[tuple[bool, float], float] = {}
        for line in near:
            place = (line.firm, round(line.at, 2))
            length[place] = length.get(place, 0.0) + line.end - line.start
        at = max(length, key=lambda place: (place[0], length[place]))[1]
        first = stop
        _, start, end, firm = near[0]
        for line in [*near[1:], _Line(at, float("inf"), float("inf"))]:
            if line.start - end <= _TOLERANCE:
                end, firm = max(end, line.end), True
                continue
            if end - start > _TOLERANCE:
                (joined if firm else loose).append(_Line(at, start, end))
            _, start, end, firm = line
    return joined, loose


def _turn(char: Any) -> int | None:
    """Return a character's angle / 90 (0 to 3), or ``None`` if it is slanted."""
    a, b = char.matrix[:2]
    if abs(b) <= _SLOPE * abs(a):
        return 0 if a >= 0 else 2
    if abs(a) <= _SLOPE * abs(b):
        return 1 if b > 0 else 3
    return None


def _box(char: Any, turn: int | None) -> _Box:
    """
    Return the box of a character, measured from the line that it stands on.

    pdfminer.six places the lower side by the descent that the font states.
    Some fonts state more than twice their size (Cambria of Microsoft Word
    does), and their letters would be found in the next row of a table.
    """
    x0, y0, x1, y1 = char.bbox
    if turn is None or char.adv < 0:  # slanted, or written from the top down
        return x0, y0, x1, y1
    c, d, e, f = char.matrix[2:]
    foot, size, up = (e, x1 - x0, c) if turn % 2 else (f, y1 - y0, d)
    # Four fifths of the size stand above the line, one fifth below it.
    below, above = (0.2, 0.8) if up > 0 else (0.8, 0.2)
    low, high = foot - below * size, foot + above * size
    return (low, y0, high, y1) if turn % 2 else (x0, low, x1, high)


def _share_half(a0: float, a1: float, b0: float, b1: float) -> bool:
    """
    Whether two spans share at least half of the shorter one.

    Words of which the heights do stand on one line of text, a raised number
    included.
    """
    return 2 * (min(a1, b1) - max(a0, b0)) >= min(a1 - a0, b1 - b0)


def _words(
    chars: Iterable[Any], level: list[_Line], upright: list[_Line], margin: float
) -> list[_Word]:
    """
    Group characters into words, in the order they are drawn.

    Parameters
    ----------
    chars : iterable of pdfminer.layout.LTChar
        The characters of a page.
    level, upright : list of _Line
        The lines of the page.
    margin : float
        pdfminer's ``word_margin``: the gap that ends a word, as a share of
        the character's size.

    Returns
    -------
    list of _Word
        A word ends at white space, at such a gap, at a line that stands
        between two characters, and where the next character is on another
        line of text or turned. White space is in no word.
    """
    lines = sorted(upright), sorted(level)
    places = [[line.at for line in both] for both in lines]

    def is_near(a: _Box, b: _Box, way: int) -> bool:
        """Whether *b* is the next letter after *a*; along x (0) or y (1)."""
        if not _share_half(a[1 - way], a[3 - way], b[1 - way], b[3 - way]):
            return False
        gap = max(a[way], b[way]) - min(a[way + 2], b[way + 2])
        return gap < margin * max(b[2] - b[0], b[3] - b[1])

    def is_parted(a: _Box, b: _Box, way: int) -> bool:
        """Whether a line stands between two letters."""
        # Text that fills its cell can end, by rounding, a little after the line.
        low, high = sorted((max(a[way], b[way]), min(a[way + 2], b[way + 2])))
        first = bisect.bisect_left(places[way], low - 0.5)
        stop = bisect.bisect_right(places[way], high + 0.5)
        middle = (a[1 - way] + a[3 - way]) / 2
        return any(line.start <= middle <= line.end for line in lines[way][first:stop])

    out: list[_Word] = []
    last: _Box | None = None
    for char in chars:
        if not char.get_text().strip():
            last = None
            continue
        turn = _turn(char)
        box = _box(char, turn)
        near = (
            last is not None
            and turn is not None
            and turn == out[-1].turn
            and is_near(last, box, turn % 2)
        )
        cut = near and is_parted(last, box, turn % 2)
        if near and not cut:
            word = out[-1]
            word.chars.append(char)
            low, high = zip(word.box[:2], box[:2]), zip(word.box[2:], box[2:])
            out[-1] = word._replace(box=(*map(min, low), *map(max, high)))
        else:
            out.append(_Word([char], box, turn, cut))
        last = box
    return out


def _turned(box: Sequence[float], turn: int) -> _Box:
    """Return *box* as seen after turning the page so that the text is upright."""
    x0, y0, x1, y1 = box
    if turn == 1:
        return y0, -x1, y1, -x0
    if turn == 2:  # noqa: PLR2004
        return -x1, -y1, -x0, -y0
    if turn == 3:  # noqa: PLR2004
        return -y1, x0, -y0, x1
    return x0, y0, x1, y1


class _View(NamedTuple):
    """What a page shows, seen after a turn that makes some text upright."""

    level: list[_Line]
    upright: list[_Line]
    words: list[_Word]
    #: Slanted lines and curves.
    strokes: list[_Stroke]
    #: The sides of filled areas that are not taken for lines.
    sides: list[_Stroke]
    #: The groups of lines, those of a frame included.
    groups: Sequence[_Group] = ()

    @classmethod
    def of(cls, page: Any, margin: float, areas: bool = True) -> _View:
        """
        Return the view of a page as it is.

        Parameters
        ----------
        page : pdfminer.layout.LTPage
            The page.
        margin : float
            See :func:`_words`.
        areas : bool, optional
            Whether the sides of filled areas are lines too. Default: ``True``.
        """
        from pdfminer.layout import LTChar, LTCurve  # type: ignore[] # noqa: PLC0415

        chars, curves = [], []
        for item in _objects(page):
            if isinstance(item, LTChar):
                chars.append(item)
            elif isinstance(item, LTCurve):
                curves.append(item)
        *both, strokes = _drawn_lines(_without_marks(curves, chars))
        sides: list[_Stroke] = []
        for way, lines in enumerate(both):
            left_out = [] if areas else [line for line in lines if not line.firm]
            both[way], loose = _joined(
                lines if areas else [line for line in lines if line.firm]
            )
            for line in [*loose, *left_out]:
                # Shorter by the tolerance: a side that only touches a line of
                # a grid does not run across it.
                a, b = line.start + _TOLERANCE, line.end - _TOLERANCE
                if a < b:
                    p, q = (a, line.at), (b, line.at)
                    sides.append((p[::-1], q[::-1]) if way else (p, q))
        level, upright = both
        if not level or not upright:
            return cls([], [], [], [], [])
        words = _words(chars, level, upright, margin)
        return cls(level, upright, words, strokes, sides)

    def turned(self, turn: int) -> _View:
        """Return the view turned by *turn* times 90 degrees."""
        if not turn:
            return self
        return _View(
            *_Group(self.level, self.upright).turned(turn),
            [
                _Word(
                    word.chars,
                    _turned(word.box, turn),
                    None if word.turn is None else (word.turn - turn) % 4,
                )
                for word in self.words
            ],
            *(
                [
                    (_turned((*p, *p), turn)[:2], _turned((*q, *q), turn)[:2])
                    for p, q in some
                ]
                for some in (self.strokes, self.sides)
            ),
            [group.turned(turn) for group in self.groups],
        )


def _is_in(inner: _Box, outer: _Box) -> bool:
    """Whether one box is inside another, or as large."""
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _within(words: Iterable[_Word], box: _Box) -> list[_Word]:
    """Return the words whose middle is in *box*."""
    x0, y0, x1, y1 = box
    return [
        word
        for word in words
        if x0 <= word.middle[0] <= x1 and y0 <= word.middle[1] <= y1
    ]


# ---------------------------------------------------------------------------
# From lines to the cells of a grid
# ---------------------------------------------------------------------------


def _groups(level: list[_Line], upright: list[_Line]) -> list[_Group]:
    """
    Return the groups of lines that touch each other.

    A level line that touches none joins the group in which both of its ends
    nearly reach an upright line, or the side of the group.
    """
    parent = list(range(len(level) + len(upright)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(upright)), key=lambda k: upright[k].at)
    places = [upright[k].at for k in order]

    def crossed(line: _Line, reach: float) -> list[int]:
        first = bisect.bisect_left(places, line.start - reach)
        stop = bisect.bisect_right(places, line.end + reach)
        return [
            k
            for k in order[first:stop]
            if upright[k].start - _TOLERANCE <= line.at <= upright[k].end + _TOLERANCE
        ]

    lone: list[int] = []
    for i, line in enumerate(level):
        touched = crossed(line, _TOLERANCE)
        for k in touched:
            parent[root(len(level) + k)] = root(i)
        if not touched:
            lone.append(i)
    groups: dict[int, _Group] = {}
    for i, line in enumerate(level):
        groups.setdefault(root(i), _Group([], [])).level.append(line)
    for k, line in enumerate(upright):
        groups.setdefault(root(len(level) + k), _Group([], [])).upright.append(line)
    for i in lone:
        line = level[i]
        for k in crossed(line, _REACH):
            rows, columns = groups[root(len(level) + k)]
            ends = [at for row in rows for at in (row.start, row.end)]
            ends += [column.at for column in columns]
            start = min(ends, key=lambda at: abs(at - line.start))
            end = min(ends, key=lambda at: abs(at - line.end))
            if (
                start < end
                and abs(start - line.start) <= _REACH
                and abs(end - line.end) <= _REACH
            ):
                rows.append(_Line(line.at, start, end))
                break
    return [group for group in groups.values() if group.level and group.upright]


class _Grid:
    """
    The cells between level and upright lines that touch each other.

    Parameters
    ----------
    level, upright : list of _Line
        The lines of one group, seen with the text upright.

    Attributes
    ----------
    rows, columns : list of float
        The places of the level lines from the top down, and of the upright
        lines from left to right.
    cells : list of tuple of int
        ``(first row, last row, first column, last column)`` of each area
        with lines around it, a merged cell included.
    ragged : set of int
        The numbers of the cells that are not rectangles: a line in them
        ends in the open.
    over, before : set of tuple of int
        ``(row, column)`` of each place with a line above it, or left of it.

    Raises
    ------
    ValueError
        If it has too many cells, or its lines close none.

    Notes
    -----
    The outer frame of a table may be missing. The level lines end at its
    sides, so these ends close it. Where upright lines go on beyond the last
    level line and end at the same height, that height is its top or bottom.
    """

    def __init__(self, level: list[_Line], upright: list[_Line]) -> None:
        left = min(line.start for line in level)
        right = max(line.end for line in level)
        top = max(line.at for line in level) + _TOLERANCE
        bottom = min(line.at for line in level) - _TOLERANCE
        for beyond in (
            [line.end for line in upright if line.end > top],
            [line.start for line in upright if line.start < bottom],
        ):
            if beyond and max(beyond) - min(beyond) <= _TOLERANCE:
                level = [*level, _Line(beyond[0], left, right)]
        self.rows = sorted({line.at for line in level}, reverse=True)
        self.columns = sorted({line.at for line in upright})
        if left < self.columns[0] - _TOLERANCE:
            self.columns.insert(0, left)
        if right > self.columns[-1] + _TOLERANCE:
            self.columns.append(right)
        if len(self.rows) * len(self.columns) > _MAX_CELLS:
            raise ValueError(f"it has more than {_MAX_CELLS} cells")
        self.over: set[tuple[int, int]] = set()
        self.before: set[tuple[int, int]] = set()
        self._set_lines(level, upright)
        self._upwards = self.rows[::-1]
        self.cells: list[_Cell] = []
        self.ragged: set[int] = set()
        self._cell_of: dict[tuple[int, int], int] = {}
        self._set_cells()

    @property
    def box(self) -> _Box:
        """The outer frame."""
        return self.columns[0], self.rows[-1], self.columns[-1], self.rows[0]

    def box_of(self, cell: _Cell) -> _Box:
        """Return the box of a cell."""
        first, last, left, right = cell
        return (
            self.columns[left],
            self.rows[last + 1],
            self.columns[right + 1],
            self.rows[first],
        )

    def _set_lines(self, level: list[_Line], upright: list[_Line]) -> None:
        """Set ``over`` and ``before``; drop lines that are no side of a place."""
        while True:  # a line that is dropped may have been the end of another
            upwards = self.rows[::-1]
            row_of = {at: r for r, at in enumerate(self.rows)}
            column_of = {at: c for c, at in enumerate(self.columns)}
            self.over = set()
            for line in level:
                if line.at in row_of:
                    a = bisect.bisect_left(self.columns, line.start - _TOLERANCE)
                    b = bisect.bisect_right(self.columns, line.end + _TOLERANCE) - 1
                    self.over.update((row_of[line.at], c) for c in range(a, b))
            self.before = set()
            for line in upright:
                if line.at in column_of:
                    a = bisect.bisect_left(upwards, line.start - _TOLERANCE)
                    b = bisect.bisect_right(upwards, line.end + _TOLERANCE) - 1
                    top = len(upwards) - 2  # the row at the bottom
                    self.before.update(
                        (top - k, column_of[line.at]) for k in range(a, b)
                    )
            used_rows = {r for r, _ in self.over}
            used_columns = {c for _, c in self.before} | {0, len(self.columns) - 1}
            rows = [at for r, at in enumerate(self.rows) if r in used_rows]
            columns = [at for c, at in enumerate(self.columns) if c in used_columns]
            if len(rows) < 2:  # noqa: PLR2004
                raise ValueError("its lines close no cells")
            if (rows, columns) == (self.rows, self.columns):
                return
            self.rows, self.columns = rows, columns

    def _set_cells(self) -> None:
        """Join the places without a line between them to cells."""
        n_rows, n_columns = len(self.rows) - 1, len(self.columns) - 1
        done: set[tuple[int, int]] = set()
        for start in ((r, c) for r in range(n_rows) for c in range(n_columns)):
            if start in done:
                continue
            area, closed, stack = [], True, [start]
            done.add(start)
            while stack:
                r, c = stack.pop()
                area.append((r, c))
                for divided, place in (
                    ((r, c) in self.over, (r - 1, c)),
                    ((r + 1, c) in self.over, (r + 1, c)),
                    ((r, c) in self.before, (r, c - 1)),
                    ((r, c + 1) in self.before, (r, c + 1)),
                ):
                    if divided or place in done or not 0 <= place[1] < n_columns:
                        continue
                    if 0 <= place[0] < n_rows:
                        done.add(place)
                        stack.append(place)
                    else:
                        closed = False
            if not closed:
                continue
            rows, columns = [r for r, _ in area], [c for _, c in area]
            cell = (min(rows), max(rows), min(columns), max(columns))
            if len(area) != (cell[1] - cell[0] + 1) * (cell[3] - cell[2] + 1):
                self.ragged.add(len(self.cells))
            self._cell_of.update(dict.fromkeys(area, len(self.cells)))
            self.cells.append(cell)

    def place(self, x: float, y: float) -> tuple[int, int]:
        """Return the row and column of a point; one outside has no cell."""
        row = len(self.rows) - 1 - bisect.bisect_right(self._upwards, y)
        return row, bisect.bisect_right(self.columns, x) - 1

    def cell_at(self, x: float, y: float) -> int | None:
        """Return the number of the cell that holds a point, or ``None``."""
        return self._cell_of.get(self.place(x, y))

    def is_crossed_by(self, stroke: _Stroke) -> bool:
        """Whether a stroke runs across one of the lines, by half a point or more."""
        (x0, y0), (x1, y1) = stroke
        first = bisect.bisect_right(self._upwards, min(y0, y1) + 0.5)
        stop = bisect.bisect_left(self._upwards, max(y0, y1) - 0.5)
        for k in range(first, stop):
            x = x0 + (x1 - x0) * (self._upwards[k] - y0) / (y1 - y0)
            if (len(self.rows) - 1 - k, self.place(x, 0.0)[1]) in self.over:
                return True
        first = bisect.bisect_right(self.columns, min(x0, x1) + 0.5)
        stop = bisect.bisect_left(self.columns, max(x0, x1) - 0.5)
        for c in range(first, stop):
            y = y0 + (y1 - y0) * (self.columns[c] - x0) / (x1 - x0)
            if (self.place(0.0, y)[0], c) in self.before:
                return True
        return False


# ---------------------------------------------------------------------------
# From words to the text of cells
# ---------------------------------------------------------------------------


def _text_lines(words: Iterable[_Word]) -> list[list[_Word]]:
    """Group upright words into lines of text, from the top down."""
    lines: list[list[_Word]] = []
    tallest: _Word | None = None
    for word in sorted(words, key=lambda word: -word.middle[1]):
        if tallest and _share_half(*word.box[1::2], *tallest.box[1::2]):
            lines[-1].append(word)
            if word.height > tallest.height:
                tallest = word
        else:
            lines.append([word])
            tallest = word
    return lines


def _joint(before: str, after: str) -> str:
    """Return what stands between the end of one line of a cell and the next."""
    if not before:
        return ""
    hyphen = before[-1] in "-\u00ad\u2010"
    broken = hyphen and before[-2:-1].isalpha() and after[0].isalpha()
    unspaced = _is_unspaced(before[-1]) and _is_unspaced(after[0])
    return "" if broken or unspaced else " "


def _text(words: Iterable[_Word]) -> str:
    """
    Return the text of a cell as one line.

    Parameters
    ----------
    words : iterable of _Word
        Its words, in the order they are drawn.

    Returns
    -------
    str
        The words from the top line to the last, each line from left to right
        (one with letters that are written from right to left keeps the order
        it is drawn in), parted by a space. A word that is broken at a hyphen
        is joined again and keeps the hyphen; scripts without spaces get none.
        Text that is turned against the table is read in its own direction.
    """
    turns: dict[int, list[_Word]] = {}
    for word in words:
        turns.setdefault(word.turn, []).append(
            word._replace(box=_turned(word.box, word.turn))
        )
    out = ""
    for same in turns.values():
        for line in _text_lines(same):
            letters = "".join(word.text for word in line)
            if not any(unicodedata.bidirectional(c) in ("R", "AL") for c in letters):
                line.sort(key=lambda word: word.box[0])
            # A box around a part of a word is a line that parts no words.
            text = "".join(("" if w.cut else " ") + w.text for w in line).lstrip()
            out += _joint(out, text) + text
    return " ".join(out.split("\t"))


def _in_columns(words: Iterable[_Word], columns: list[float]) -> int:
    """
    Return how many columns hold *words* that keep to them, or 0.

    They keep to the columns if no word stands on a column line, and words of
    one line of text on two sides of it are further apart than 0.4 times
    their height: more than the space between two words, about 0.3.
    """
    held: set[int] = set()
    for line in _text_lines(words):
        end, last = 0.0, None
        for word in sorted(line, key=lambda word: word.box[0]):
            column = bisect.bisect_right(columns, word.middle[0])
            if (
                bisect.bisect_right(columns, word.box[0] + 0.5) != column
                or bisect.bisect_right(columns, word.box[2] - 0.5) != column
                or (
                    last not in (None, column) and word.box[0] - end < 0.4 * word.height
                )
            ):
                return 0
            held.add(column)
            end, last = word.box[2], column
    return len(held)


def _open_rows(level: list[_Line], upright: list[_Line], view: _View) -> list[_Line]:
    """
    Return the level lines of the rows that go on without upright lines.

    Parameters
    ----------
    level, upright : list of _Line
        The lines of a grid.
    view : _View
        The page, turned as the grid is.

    Returns
    -------
    list of _Line
        A header with shaded cells is often followed by rows with a level
        line each and none between their columns. The next line that is as
        wide as the grid adds a row to it, if the words before it keep to its
        columns and no other column stands on that line. A row between two
        such rows that does not keep to them, such as a heading, is added.

    Raises
    ------
    ValueError
        If the last words before such a line stand across the columns, and are
        so near that they may be a row with numbers.
    """
    left = min(line.start for line in level)
    right = max(line.end for line in level)
    places = sorted({line.at for line in level})
    same = sorted(
        line.at
        for line in view.level
        if abs(line.start - left) <= _TOLERANCE and abs(line.end - right) <= _TOLERANCE
    )
    if not same or (places[0] <= same[0] and same[-1] <= places[-1]):
        return []
    ours = {line.at for line in upright}
    inner = [
        (line, any(abs(line.at - at) <= _TOLERANCE for at in ours))
        for line in view.upright
        if left + _TOLERANCE < line.at < right - _TOLERANCE
    ]
    tallest = max((b - a for a, b in zip(places, places[1:])), default=0.0)
    words = _within(view.words, (left, float("-inf"), right, float("inf")))
    out: list[_Line] = []
    for sign in (-1, 1):  # down, then up
        edge = places[-1] if sign > 0 else places[0]
        columns = sorted(
            line.at
            for line in upright
            if line.start - _TOLERANCE <= edge <= line.end + _TOLERANCE
        )
        waiting: list[_Line] = []
        crossing = False
        for at in same if sign > 0 else reversed(same):
            if (at - edge) * sign <= _TOLERANCE:
                continue
            stand = [
                mine
                for line, mine in inner
                if line.start - _TOLERANCE <= at <= line.end + _TOLERANCE
            ]
            low, high = sorted((at, edge))
            row = [word for word in words if low < word.middle[1] < high]
            held = _in_columns(row, columns)
            if held > 1 and all(stand):
                out += [*waiting, _Line(at, left, right)]
                waiting, crossing = [], False
            elif stand:
                crossing = False  # another table begins here
                break
            elif held or (row and high - low <= 1.5 * tallest):
                waiting.append(_Line(at, left, right))
                crossing = crossing or not held
            else:
                break
            edge = at
        if crossing:
            raise ValueError("a row next to it does not keep to its columns")
    return out


def _goes_on(grid: _Grid, words: Iterable[_Word]) -> bool:
    """Whether a row of text next to the grid keeps to its columns."""
    left, _, right, _ = grid.box
    for edge, inner in ((grid.rows[0], grid.rows[1]), (grid.rows[-1], grid.rows[-2])):
        low, high = sorted((edge, 2 * edge - inner))  # as far as its next row is high
        near = _text_lines(_within(words, (left, low, right, high)))
        line = [] if not near else near[-1] if edge > inner else near[0]
        if 2 * _in_columns(line, grid.columns) >= len(grid.columns):
            return True
    return False


def _runs_across(grid: _Grid, words: Iterable[_Word]) -> bool:
    """
    Whether the text goes on over the lines between the columns.

    A word that stands on such a line speaks against the grid, two words of a
    line of text on both sides of one speak for it. A few words may be too
    long for their cell.
    """
    across = parted = 0
    for line in _text_lines(word for word in words if word.turn % 2 == 0):
        end = len(grid.columns)
        for word in sorted(line, key=lambda word: word.box[0]):
            start = bisect.bisect_right(grid.columns, word.box[0] + 0.5)
            parted += start > end
            end = bisect.bisect_left(grid.columns, word.box[2] - 0.5)
            row = grid.place(*word.middle)[0]
            across += any((row, c) in grid.before for c in range(start, end))
    return across > 0 and across >= parted


def _refusal(grid: _Grid, held: dict[_Cell, list[_Word]]) -> str | None:
    """
    Return why the words in the cells of *grid* are not a table, or ``None``.

    Parameters
    ----------
    grid : _Grid
        The lines.
    held : dict of tuple of int to list of _Word
        The words of each cell that has any.
    """
    simple = sum(first == last and left == right for first, last, left, right in held)
    if 2 * simple <= len(held):
        return "most cells are merged"
    tight = sum(
        min(word.box[0] for word in words) - grid.columns[left] < 1
        and grid.columns[right + 1] - max(word.box[2] for word in words) < 1
        for (_, _, left, right), words in held.items()
    )
    if 2 * tight > len(held):
        return "its lines are boxes around words"
    if _runs_across(grid, [word for words in held.values() for word in words]):
        return "text runs across the lines between its columns"
    for word in (word for words in held.values() for word in words):
        if word.turn % 2 == 0:
            x, y = word.middle
            row, column = grid.place(x, y)
            over, under = grid.rows[row] - y, y - grid.rows[row + 1]
            if ((row, column) in grid.over and over < word.height / 4) or (
                (row + 1, column) in grid.over and under < word.height / 4
            ):
                return "a line runs through text"
    return None


def _split_rows(
    words: list[tuple[int, _Word]], room: dict[int, float]
) -> list[list[tuple[int, _Word]]]:
    """
    Split the words between two level lines into the rows they are.

    Parameters
    ----------
    words : list of tuple of (int, _Word)
        Column and word, in the order the file draws them.
    room : dict of int to float
        The width that text has in each column.

    Returns
    -------
    list of list of tuple of (int, _Word)
        The words of each row, from the top down.

    Notes
    -----
    A table may have no line between its rows. The order in which the file
    draws the words tells one tall row from several: a cell with wrapped
    text is drawn from its first line to its last before the next cell, a
    row is drawn to its end before the next row. So a new row begins where
    the file goes back to a cell that it had left, on another line.

    Where that happens at all, a new row begins also where the file goes back
    to an earlier column below the row, and at a line of a cell whose first
    word had room on the line before: nothing was wrapped there.
    """

    def split(more: bool) -> list[list[tuple[int, _Word]]]:
        rows: list[list[tuple[int, _Word]]] = [[]]
        cells: dict[int, tuple[float, float]] = {}  # of this row, from y to y
        line = (0.0, 0.0)  # the last line of the last cell, from x to x
        last = -1
        for column, word in words:
            x0, y0, x1, y1 = word.box
            low, high = cells.get(column, (y0, y1))
            below = not _share_half(y0, y1, low, high)
            new = below and column != last
            if more and below and column == last:
                width = line[1] - line[0] + 0.3 * word.height + x1 - x0
                new = width <= room.get(column, 0.0)
            elif more and column < last and column not in cells:
                new = word.middle[1] < min(low for low, _ in cells.values())
            if new:
                rows.append([])
                cells = {}
                low, high = y0, y1
            if new or below or column != last:
                line = (x0, x1)
            else:
                line = (min(line[0], x0), max(line[1], x1))
            cells[column] = (min(low, y0), max(high, y1))
            last = column
            rows[-1].append((column, word))
        return rows

    if len(split(False)) > 1:
        for more in (True, False):
            spans = []
            for row in split(more):
                heights = [word.middle[1] for _, word in row]
                spans.append((max(heights), min(heights), row))
            spans.sort(key=lambda span: -span[0])
            if all(upper[1] > lower[0] for upper, lower in zip(spans, spans[1:])):
                return [row for _, _, row in spans]
    return [words]


def _is_wide(grid: _Grid, cell: _Cell) -> bool:
    """Whether a cell is as wide as the grid, or merged in both directions."""
    first, last, left, right = cell
    return (left, right) == (0, len(grid.columns) - 2) or (
        first < last and left < right
    )


def _without_frames(
    grid: _Grid, held: dict[_Cell, list[_Word]]
) -> dict[_Cell, list[_Word]]:
    """
    Leave out the cells that are frames around text.

    The pages of a form can have a line around them, with a few cells for the
    title, the number and the date at one side. The text in such a frame is
    not a cell of that small table. A frame is a wide cell that holds more
    lines of text than all other cells together, and more than a note does.
    """
    wide = {cell for cell in held if _is_wide(grid, cell)}
    if not wide:
        return held
    others = [
        word for cell, words in held.items() if cell not in wide for word in words
    ]
    most = max(len(_text_lines(others)), _MAX_NOTE)
    return {
        cell: words
        for cell, words in held.items()
        if cell not in wide or len(_text_lines(words)) <= most
    }


def _held(grid: _Grid, view: _View) -> dict[_Cell, list[_Word]]:
    """
    Put the words of *view* into the cells of *grid*.

    Returns
    -------
    dict of tuple of int to list of _Word
        The words of each cell that has any, in the order they are drawn.

    Raises
    ------
    ValueError
        If the grid is not a table; the message says why.
    """
    held: dict[_Cell, list[_Word]] = {}
    for word in _within(view.words, grid.box):
        number = grid.cell_at(*word.middle)
        if number is None or word.turn is None:
            continue
        if number in grid.ragged:
            raise ValueError("a line ends inside a cell with text")
        held.setdefault(grid.cells[number], []).append(word)
    wide = {cell for cell in held if _is_wide(grid, cell)}
    # The rows of a table can be groups of lines with the same columns; a group
    # with other columns is another table.
    others = [
        box
        for group, box in ((g, g.box) for g in view.groups if wide)
        if _is_in(box, grid.box)
        and group.has_columns()
        and any(
            min(abs(line.at - at) for at in grid.columns) > _TOLERANCE
            for line in group.upright
        )
    ]
    for cell in list(held):
        if cell in wide and any(_is_in(box, grid.box_of(cell)) for box in others):
            del held[cell]  # a table in a wide cell is a table of its own
            continue
        first, last, left, right = cell
        inner = grid.columns[left + 1 : right + 1]
        if _in_columns(held[cell], inner) > 1:
            # A row without lines between its columns, not a merged cell.
            for word in held.pop(cell):
                column = left + bisect.bisect_right(inner, word.middle[0])
                held.setdefault((first, last, column, column), []).append(word)
    held = _without_frames(grid, held)
    reason = _refusal(grid, held)
    if reason:
        raise ValueError(reason)
    x0, y0, x1, y1 = grid.box
    # The ground of a table or of a row is as wide as the grid; a bar of a chart
    # is not. A side is shorter than its area by the tolerance at each end.
    long = x1 - x0 - 3 * _TOLERANCE
    bars = [side for side in view.sides if abs(side[0][0] - side[1][0]) < long]
    near = [
        (p, q)
        for p, q in [*view.strokes, *bars]
        if max(p[0], q[0]) >= x0
        and min(p[0], q[0]) <= x1
        and max(p[1], q[1]) >= y0
        and min(p[1], q[1]) <= y1
    ]
    if any(map(grid.is_crossed_by, near)):
        raise ValueError("a drawing runs across its lines")
    if _goes_on(grid, view.words):
        raise ValueError("a row next to it has no lines")
    return held


def _room(grid: _Grid, held: dict[_Cell, list[_Word]]) -> dict[int, float]:
    """Return the width that the text of each column has, its margins left out."""
    room: dict[int, float] = {}
    for column, (left, right) in enumerate(zip(grid.columns, grid.columns[1:])):
        boxes = [
            word.box
            for cell, words in held.items()
            if cell[2:] == (column, column)
            for word in words
        ]
        if boxes:
            start, end = min(box[0] for box in boxes), max(box[2] for box in boxes)
            room[column] = right - left - 2 * max(min(start - left, right - end), 0.0)
    return room


def _has_labels(grid: _Grid, cells: Iterable[_Cell]) -> bool:
    """
    Whether *cells* fill half of one of the first two rows or columns with text.

    A table names its columns or its rows, sometimes below a title or beside
    the name of a group; a grid of a drawing has text here and there.
    """
    across: dict[int, int] = {}
    down: dict[int, int] = {}
    for first, last, left, right in cells:
        across[first] = across.get(first, 0) + right - left + 1
        down[left] = down.get(left, 0) + last - first + 1
    return any(
        2 * filled[place] >= len(lines) - 1
        for filled, lines in ((across, grid.columns), (down, grid.rows))
        for place in sorted(filled)[:2]
    )


def _header_rows(
    grid: _Grid, starts: list[tuple[int, list[_Cell]]], rows: list[_Row]
) -> int:
    """
    Return how many of *rows* are the header.

    Parameters
    ----------
    grid : _Grid
        The lines.
    starts : list of tuple of (int, list of tuple of int)
        For each row of the grid with text: the number of its first row in
        *rows*, and the cells that begin in it.
    rows : list of dict of int to list of _Word
        The words of each row by their column.

    Returns
    -------
    int
        1 if no other row is known to be a part of it.

    Notes
    -----
    The first row is the header. More of it follows

    - below a cell over some columns, such as a year above its quarters: the
      row with their names, and all rows that a cell beside it reaches,
    - below a title over all columns: such a row, or one whose letters are not
      of the font that is usual below it.
    """
    whole = (0, len(grid.columns) - 2)

    def is_group(cell: _Cell) -> bool:
        return cell[2] < cell[3] and cell[2:] != whole

    def is_set_apart(number: int) -> bool:
        usual: dict[int, Counter[str]] = {}
        for row in rows[number + 1 :]:
            for column, words in row.items():
                font = words[0].chars[0].fontname
                usual.setdefault(column, Counter())[font] += 1
        mine = {
            column: words[0].chars[0].fontname
            for column, words in rows[number].items()
            if column in usual
        }
        others = sum(usual[c].most_common(1)[0][0] != font for c, font in mine.items())
        return not usual or 2 * others >= len(mine) > 0

    deepest = -1
    for place, (start, cells) in enumerate(starts):
        below, others = [*starts, (len(rows), [])][place + 1]
        if any(map(is_group, cells)):
            deepest = max(deepest, *(cell[1] for cell in cells))
            more = True
        elif any(cell[2:] == whole for cell in cells):
            more = (
                below == len(rows) or any(map(is_group, others)) or is_set_apart(below)
            )
        else:
            more = bool(others) and others[0][0] <= deepest
        if not more:
            return start + 1 if start < _MAX_HEADER else 1
    return 1


def _read(
    grid: _Grid, view: _View, turn: int, before: Sequence[PageTable]
) -> PageTable:
    """
    Read the table in *grid*.

    Parameters
    ----------
    grid : _Grid
        The lines.
    view : _View
        The page, turned by *turn* as the grid is.
    turn : int
        The angle of the text on the page / 90.
    before : sequence of PageTable
        See :func:`find_tables`.

    Raises
    ------
    ValueError
        If the grid is not a table; the message says why.
    """
    x0, y0, x1, y1 = grid.box
    back, way = (4 - turn) % 4, turn % 2
    column_bounds = [
        _turned((a, y0, b, y1), back)[way::2]
        for a, b in zip(grid.columns, grid.columns[1:])
    ]
    held = _held(grid, view)
    room = _room(grid, held)
    order = {id(word): n for n, word in enumerate(view.words)}
    starting: dict[int, list[_Cell]] = {}
    for cell in held:
        starting.setdefault(cell[0], []).append(cell)
    rows: list[_Row] = []
    bounds: list[tuple[float, float]] = []
    starts: list[tuple[int, list[_Cell]]] = []
    for r, cells in sorted(starting.items()):
        top, bottom = grid.rows[r], grid.rows[r + 1]
        starts.append((len(rows), cells))
        single: list[tuple[int, _Word]] = []
        tall: list[tuple[int, _Word]] = []  # cells that go on in the next row
        for cell in cells:
            (single if cell[1] == r else tall).extend(
                (cell[2], word) for word in held[cell]
            )
        single.sort(key=lambda item: order[id(item[1])])
        parts = _split_rows(single, room)
        edges = [top]
        for upper, lower in zip(parts, parts[1:]):
            low = min(word.box[1] for _, word in upper)
            edges.append((low + max(word.box[3] for _, word in lower)) / 2)
        bounds += zip([*edges[1:], bottom], edges)
        parts[0] = parts[0] + tall
        for part in parts:
            row: _Row = {}
            for column, word in part:
                row.setdefault(column, []).append(word)
            rows.append(row)
    alone = None
    if len(rows) < 2:  # noqa: PLR2004
        alone = "it has text in one row only"
    elif max(map(len, rows)) < 2:  # noqa: PLR2004
        alone = "no row of it has text in two columns"
    if not any(table.has_columns(column_bounds, turn * 90) for table in before):
        if alone:
            raise ValueError(alone)
        if not _has_labels(grid, held):
            raise ValueError("none of its first rows and columns has labels")
    return PageTable(
        rows=[
            [_text(row.get(c, ())) for c in range(len(column_bounds))] for row in rows
        ],
        bbox=_turned((x0, bounds[-1][0], x1, bounds[0][1]), back),
        row_bounds=[_turned((x0, a, x1, b), back)[1 - way :: 2] for a, b in bounds],
        column_bounds=column_bounds,
        rotation=turn * 90,
        chars=frozenset(
            id(char) for words in held.values() for word in words for char in word.chars
        ),
        n_header=_header_rows(grid, starts, rows),
        part=alone is not None,
    )


def find_tables(
    page: Any, word_margin: float = 0.1, before: Sequence[PageTable] = ()
) -> tuple[list[PageTable], list[str]]:
    """
    Return the tables with drawn lines of a page, from the top down.

    Parameters
    ----------
    page : pdfminer.layout.LTPage
        A page. Its ``drawn`` attribute, if it has one, holds its objects in
        the order the file draws them, before the layout analysis.
    word_margin : float, optional
        As in ``pdfminer.layout.LAParams``. Default: ``0.1``.
    before : sequence of PageTable, optional
        Tables that may go on here. A grid with the columns of one of them
        may have text in one row or one column only. Default: ``()``.

    Returns
    -------
    tables : list of PageTable
        The tables.
    refused : list of str
        Why each other grid of lines with at least two columns is not one.
    """
    tables, refused = _search(_View.of(page, word_margin), before)
    if refused:
        # A second look: an area can hide a grid of lines, and the words of a
        # table can speak against the grid around it.
        taken = {char for table in tables for char in table.chars}
        view = _View.of(page, word_margin, areas=False)
        words = [word for word in view.words if id(word.chars[0]) not in taken]
        more, _ = _search(view._replace(words=words), before)
        for (x0, y0, x1, y1), *_ in ((table.bbox,) for table in more):
            refused = {
                box: why
                for box, why in refused.items()
                if x1 <= box[0] or x0 >= box[2] or y1 <= box[1] or y0 >= box[3]
            }
        tables += more
    tables.sort(key=lambda table: (-table.bbox[3], table.bbox[0]))
    return tables, list(refused.values())


def _search(
    view: _View, before: Sequence[PageTable]
) -> tuple[list[PageTable], dict[_Box, str]]:
    """
    Look for tables in the lines of *view*.

    Returns
    -------
    tables : list of PageTable
        The tables, the largest first.
    refused : dict of tuple of float to str
        Why each other grid with at least two columns is not one, by its box.
    """
    if max(len(view.level), len(view.upright)) > _MAX_LINES:
        box = (float("-inf"), float("-inf"), float("inf"), float("inf"))
        return [], {box: f"the page has more than {_MAX_LINES} lines"}
    groups = [(group.box, group) for group in _groups(view.level, view.upright)]
    # The outer one first: a table in a cell is part of the text of that cell.
    groups.sort(key=lambda g: ((g[0][0] - g[0][2]) * (g[0][3] - g[0][1]), g[0]))
    view = view._replace(groups=[group for _, group in groups])
    tables: list[PageTable] = []
    refused: dict[_Box, str] = {}
    views = {0: view}
    for box, group in groups:
        try:
            table = _table_of(box, group, views, before)
        except ValueError as exc:
            refused[box] = str(exc)
            continue
        if table is not None:
            tables.append(table)
            free = [w for w in view.words if id(w.chars[0]) not in table.chars]
            view = view._replace(words=free)
            views = {0: view}
    return tables, refused


def _table_of(
    box: _Box, group: _Group, views: dict[int, _View], before: Sequence[PageTable]
) -> PageTable | None:
    """
    Return the table in one group of lines, or ``None`` if it has no columns.

    Parameters
    ----------
    box : tuple of float
        The box around the lines.
    group : _Group
        The lines.
    views : dict of int to _View
        The page as it is (0) and as seen after some turns; more are added.
    before : sequence of PageTable
        See :func:`find_tables`.

    Raises
    ------
    ValueError
        If it is not a table; the message says why.
    """
    turns = Counter(word.turn for word in _within(views[0].words, box))
    turns.pop(None, None)
    if not turns:
        return None
    # A turned table has no upright word; an upright one may have some that
    # are turned, in the header of a narrow column.
    turn = 0 if 0 in turns else max(sorted(turns), key=lambda t: turns[t])
    group = group.turned(turn) if turn else group
    if not group.has_columns():
        return None  # a frame
    level, upright = group
    if turn not in views:
        views[turn] = views[0].turned(turn)
    grid = _Grid(level + _open_rows(level, upright, views[turn]), upright)
    return _read(grid, views[turn], turn, before)


# ---------------------------------------------------------------------------
# From the tables of the pages to chunks
# ---------------------------------------------------------------------------


def _lines_outside(page: Any, inside: frozenset[int]) -> list[_TextLine]:
    """
    Return the box and the text of the lines of a page that are in no table.

    Parameters
    ----------
    page : pdfminer.layout.LTPage
        A page after its layout analysis.
    inside : frozenset of int
        ``id()`` of the characters that are in a table.
    """
    from pdfminer.layout import LTChar, LTTextLine  # type: ignore[] # noqa: PLC0415

    out: list[_TextLine] = []
    stack = [iter(page)]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
        elif isinstance(item, LTTextLine):
            rest = [c for c in item if id(c) not in inside]
            text = "".join(c.get_text() for c in rest).strip()
            if text:
                boxes = [_box(c, _turn(c)) for c in rest if isinstance(c, LTChar)]
                x0, y0, x1, y1 = zip(*boxes)
                out.append(((min(x0), min(y0), max(x1), max(y1)), text))
        elif hasattr(item, "__iter__"):
            stack.append(iter(item))
    return out


class _Open(NamedTuple):
    """
    A table of the last page: the next page may go on with it.

    ``header`` has the rows of the header, ``number`` is the number of the
    table in the file, and ``n_rows`` counts its rows so far.
    """

    page_number: int
    table: PageTable
    header: list[list[str]]
    number: int
    n_rows: int


class TableChunks:
    """
    Makes chunks of the tables of a file, page after page.

    Notes
    -----
    A table goes on over a page break if

    - it is the first one on its page, and the one before is the last one on
      the page before,
    - the columns of both stand in the same places, and
    - no text stands between them.

    Running heads and page numbers do not count: a line that one of the pages
    around has at the same height, digits aside, or a table that both pages
    have at the same place (:func:`_is_same`).

    Its chunks have the same ``table_index`` and the header of its first
    page, and their rows are counted on. Rows of the header that are repeated
    on the next page are not read as rows.
    """

    def __init__(self) -> None:
        self._n_tables = 0
        self._open: list[_Open] = []
        #: The lines outside of tables on the last pages, by page number.
        self._lines: deque[tuple[int, list[_TextLine]]] = deque(maxlen=3)

    def add(
        self, page: Any, page_number: int, word_margin: float = 0.1
    ) -> tuple[list[dict[str, Any]], frozenset[int], list[str]]:
        """
        Return the chunks of the tables on the next page.

        Parameters
        ----------
        page : pdfminer.layout.LTPage
            A page after its layout analysis; see :func:`find_tables`.
        page_number : int
            Its number.
        word_margin : float, optional
            See :func:`find_tables`. Default: ``0.1``.

        Returns
        -------
        chunks : list of dict
            One raw chunk for each table, without its page number.
        inside : frozenset of int
            ``id()`` of the characters of the page that are in a table.
        refused : list of str
            See :func:`find_tables`.
        """
        before = [one for one in self._open if one.page_number == page_number - 1]
        tables, refused = find_tables(page, word_margin, [one.table for one in before])
        inside = frozenset(c for table in tables for c in table.chars)
        lines = _lines_outside(page, inside)
        first = next(
            (t for t in tables if not any(_is_same(one.table, t) for one in before)),
            None,
        )
        last = next(
            (
                one
                for one in before[::-1]
                if not any(_is_same(one.table, t) for t in tables)
            ),
            None,
        )
        if first and last and not self._goes_on(last, first, lines):
            last = None
        whole = [t for t in tables if not t.part or (last is not None and t is first)]
        if len(whole) < len(tables):
            tables = whole
            inside = frozenset(c for table in tables for c in table.chars)
            lines = _lines_outside(page, inside)
        chunks = []
        self._open = []
        for table in tables:
            rows, bounds = table.rows, table.row_bounds
            header, number = rows[: table.n_header], self._n_tables
            start = len(header) + 1
            goes_on = last is not None and table is first
            if goes_on:
                header, number, start = last.header, last.number, last.n_rows + 1
            # How many rows of the header stand on this page.
            again = len(
                [*takewhile(lambda both: both[0] == both[1], zip(rows, header))]
            )
            shown = header
            if not goes_on and again == len(rows) > 1:
                # No row is below the header, so its first one stands for it.
                shown, again, start = header[:1], 1, 2
            if rows[again:]:
                chunks.append(
                    _table_chunk(
                        table,
                        shown,
                        rows[again:],
                        bounds[again:],
                        number=number,
                        start=start,
                    )
                )
                self._n_tables = max(self._n_tables, number + 1)
            else:
                inside -= table.chars  # a header alone: text of the page
            n_rows = start - 1 + len(rows) - again
            self._open.append(_Open(page_number, table, header, number, n_rows))
        self._lines.append((page_number, lines))
        return chunks, inside, refused

    def _goes_on(self, last: _Open, table: PageTable, lines: list[_TextLine]) -> bool:
        """Whether *table*, on a page with *lines* outside of tables, goes on."""
        if not last.table.has_columns(table.column_bounds, table.rotation):
            return False
        turn = table.rotation // 90
        _, _, _, top = _turned(table.bbox, turn)
        _, bottom, _, _ = _turned(last.table.bbox, turn)
        pages = dict(self._lines)
        before = pages.pop(last.page_number)
        return all(
            _is_repeated(line, [lines, *pages.values()])
            for line in before
            if _turned(line[0], turn)[3] <= bottom + _TOLERANCE
        ) and all(
            _is_repeated(line, [before, *pages.values()])
            for line in lines
            if _turned(line[0], turn)[1] >= top - _TOLERANCE
        )


def _is_same(one: PageTable, other: PageTable) -> bool:
    """
    Whether two tables stand at the same place and say the same.

    One cell may differ, by its digits only: the number of the page. A table
    that goes on differs in more cells, even if all of them are numbers.
    """
    if len(one.rows) != len(other.rows) or any(
        abs(a - b) > _TOLERANCE for a, b in zip(one.bbox, other.bbox)
    ):
        return False
    pairs = [
        (a, b)
        for row, its in zip(one.rows, other.rows)
        for a, b in zip(row, its)
        if a != b
    ]
    return len(pairs) <= 1 and all(
        re.sub(r"\d+", "0", a) == re.sub(r"\d+", "0", b) for a, b in pairs
    )


def _is_repeated(line: _TextLine, pages: Iterable[list[_TextLine]]) -> bool:
    """Whether one of *pages* has the same line at the same height, digits aside."""
    (_, y0, _, _), text = line
    text = re.sub(r"\d+", "0", text)
    return any(
        abs(box[1] - y0) <= 1 and re.sub(r"\d+", "0", other) == text
        for page in pages
        for box, other in page
    )


def _table_chunk(
    table: PageTable,
    header: list[list[str]],
    rows: list[list[str]],
    bounds: list[tuple[float, float]],
    *,
    number: int,
    start: int,
) -> dict[str, Any]:
    """
    Return the chunk of some rows of a table.

    Parameters
    ----------
    table : PageTable
        The table as it is on this page.
    header, rows : list of list of str
        The rows of the header, and those of this page below it.
    bounds : list of tuple of float
        Where each of *rows* begins and ends.
    number : int
        The number of the table in the file.
    start : int
        The number of the first of *rows* in the whole table.
    """
    everything = [*header, *rows]
    columns = [
        c for c in range(len(table.column_bounds)) if any(row[c] for row in everything)
    ]
    lines = ["\t".join(row[c] for c in columns).rstrip("\t") for row in everything]
    meta: dict[str, Any] = {
        "bbox": tuple(round(value, 2) for value in table.bbox),
        "table_index": number,
        "row_bounds": [[round(v, 2) for v in pair] for pair in bounds],
        "column_bounds": [
            [round(v, 2) for v in table.column_bounds[c]] for c in columns
        ],
    }
    if table.rotation:
        meta["rotation"] = table.rotation
    head = "\n".join(lines[: len(header)])
    return _chunk(list(enumerate(lines[len(header) :], start)), head, meta)
