# scikitplot/corpus/_readers/_rtf.py
#
# Flake8: noqa: D213
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Text of a Rich Text Format file (``.rtf``), for :class:`OfficeReader`.

An RTF file is one stream of plain text and control words such as ``\par``,
in groups between ``{`` and ``}``. A group keeps the settings that are made in
it to itself, and its first word can say that it holds something else than the
text of the page: the list of fonts, a picture, a footnote.

Notes
-----
**User note:** What is read, and what is not, stands in the Notes of
:class:`OfficeReader`.

**Developer notes:**

* The file is read block after block and never as a whole. Memory grows with
  the longest paragraph or table, and with the text of the notes, not with the
  pictures in the file.
* Nothing calls itself: the open groups are a list, so their depth cannot end
  the program.
* The settings of a group (:class:`_State`) are a tuple. A word that changes
  one makes a new tuple, and a closing brace takes the one before from the
  list.
* A paragraph is kept as bytes with their font until it ends. A character of
  two bytes can be written as two words, or as a word and a letter, so only the
  bytes together can be decoded.
* No byte of an embedded object is decoded and nothing in the file is run.

References
----------
.. [1] Microsoft, "Rich Text Format (RTF) Specification", version 1.9.1, 2008.
"""

from __future__ import annotations

import codecs
import io
import logging
import re
from typing import TYPE_CHECKING, Any, BinaryIO, Iterator, NamedTuple

from ._office import _MAX_COLUMNS, _Heading, _joined, _Text
from ._symbol_fonts import PRIVATE, symbol_table

if TYPE_CHECKING:
    from typing import Callable

logger = logging.getLogger(__name__)

__all__: list[str] = []


#: Bytes that are read at a time, and the most that one token can have.
_BLOCK = 1 << 18
_AHEAD = 300

#: What may stand after the end of a document.
_BLANK = b"\x00\t\n\r\x1a "

#: The most groups that can be open at one time.
_MAX_DEPTH = 100_000

_TOKEN = re.compile(
    rb"\\(?:([A-Za-z]{1,250})(-?\d{1,10})? ?|'([0-9A-Fa-f]{2})|(.))"
    rb"|([{}])"
    rb"|([^\\{}\x00-\x08\x0a-\x1f]+)"
    rb"|[\x00-\x08\x0a-\x1f]+",
    re.DOTALL,
)
_WORD, _NUMBER, _HEX, _SYMBOL, _BRACE, _PLAIN = range(1, 7)

#: What decides where a group ends; all else in it is passed over at once.
_LIMIT = re.compile(rb"[{}]|\\[{}\\]|\\bin(\d{1,10}) ?")

# What the text of a group is.
_TEXT = "text"
_FONTS = "fonts"
_STYLES = "styles"
_INSTRUCTION = "instruction"
#: The group holds other groups, some of them with text; its own is none.
_FRAME = "frame"

#: Words that open a group with another kind of text.
_KINDS = {
    b"fonttbl": _FONTS,
    b"stylesheet": _STYLES,
    b"fldinst": _INSTRUCTION,
    **dict.fromkeys(
        (
            b"do",  # a drawing as Word 95 wrote it
            b"field",
            b"nesttableprops",
            b"object",
            b"shp",
            b"shpgrp",
            b"shpinst",
            b"upr",
        ),
        _FRAME,
    ),
}

#: Words that open the text of a frame: what a field shows, the second of two
#: ways to write a text, and what stands for an object.
_INNER = frozenset({b"fldrslt", b"ud", b"result"})

#: Words that open a text of its own. Of the two for text boxes and for the
#: numbers of lists, one is that of Word 95.
_NOTE, _BOX, _LIST_NUMBER = "note", "box", "number"
_STORIES = {
    b"footnote": _NOTE,
    b"shptxt": _BOX,
    b"dptxbxtext": _BOX,
    b"listtext": _LIST_NUMBER,
    b"pntext": _LIST_NUMBER,
}

#: Groups of which nothing is read.
_SKIPPED = frozenset(
    {
        b"aftncn",
        b"aftnsep",
        b"aftnsepc",
        b"annotation",
        b"colortbl",
        b"filetbl",
        b"footer",
        b"footerf",
        b"footerl",
        b"footerr",
        b"ftncn",
        b"ftnsep",
        b"ftnsepc",
        b"header",
        b"headerf",
        b"headerl",
        b"info",
        b"mmath",
        b"nonesttables",
        b"pict",
        b"rxe",
        b"shprslt",
        b"tc",
        b"tcn",
        b"xe",
    }
)

#: Words that end a paragraph, a cell or a row. ``\nestcell`` ends a cell of a
#: table that is in a cell itself.
_ENDS = frozenset({b"par", b"sect", b"cell", b"nestcell", b"row"})

#: Words that stand for a character.
_CHARACTERS = {
    b"bullet": "\u2022",
    b"column": "\n",
    b"emdash": "\u2014",
    b"emspace": "\u2003",
    b"endash": "\u2013",
    b"enspace": "\u2002",
    b"ldblquote": "\u201c",
    b"line": "\n",
    b"lquote": "\u2018",
    b"ltrmark": "\u200e",
    b"page": "\n",
    b"qmspace": "\u2005",
    b"rdblquote": "\u201d",
    b"rquote": "\u2019",
    b"rtlmark": "\u200f",
    b"tab": "\t",
    b"zwbo": "\u200b",
    b"zwj": "\u200d",
    b"zwnbo": "\u2060",
    b"zwnj": "\u200c",
}

#: The same for a backslash and a sign. An optional hyphen is not shown.
_SIGNS = {
    b"~": "\u00a0",
    b"_": "-",
    b"-": "",
    b"\t": "\t",
}

#: Code pages of a whole document that have a word of their own.
_PAGES = {b"mac": 10000, b"pc": 437, b"pca": 850}

#: The character set of fonts that hold signs and no letters.
_SIGNS_ONLY = 2

#: Code page of each character set that a font can have.
_CHARSETS = {
    0: 1252,
    77: 10000,
    78: 10001,
    79: 10003,
    80: 10008,
    81: 10002,
    83: 10005,
    84: 10004,
    85: 10006,
    86: 10081,
    87: 10021,
    88: 10029,
    89: 10007,
    128: 932,
    129: 949,
    130: 1361,
    134: 936,
    136: 950,
    161: 1253,
    162: 1254,
    163: 1258,
    177: 1255,
    178: 1256,
    186: 1257,
    204: 1251,
    222: 874,
    238: 1250,
    254: 437,
    255: 850,
}

#: Code pages whose codec has another name than ``cp`` and the number.
_CODECS = {
    708: "iso8859_6",
    819: "latin_1",
    1361: "johab",
    10000: "mac_roman",
    10001: "shift_jis",
    10002: "big5",
    10003: "euc_kr",
    10004: "mac_arabic",
    10006: "mac_greek",
    10007: "mac_cyrillic",
    10008: "gb2312",
    10010: "mac_romanian",
    10021: "tis_620",
    10029: "mac_latin2",
    10079: "mac_iceland",
    10081: "mac_turkish",
    10082: "mac_croatian",
    20127: "ascii",
    20866: "koi8_r",
    21866: "koi8_u",
    54936: "gb18030",
    65001: "utf_8",
}

#: The words of a ``SYMBOL`` field: the code, then switches such as the font.
_SYMBOL_FIELD = re.compile(
    r"\s*SYMBOL\s+(0x[0-9A-F]+|\d+)(.*)", re.IGNORECASE | re.DOTALL
)
_FIELD_FONT = re.compile(r'\\f\s*(?:"([^"]*)"|(\S+))', re.IGNORECASE)


class _Font(NamedTuple):
    """How the bytes of a font become text."""

    codec: str
    #: The characters of a symbol font; empty if the font is not known.
    symbols: dict[int, str] | None = None


class _Entry:
    """A font or a style, as far as its entry in the list is read."""

    __slots__ = ("is_other", "level", "name", "number", "page", "parent")

    def __init__(self, number: int | None = None) -> None:
        self.number = number
        self.name = b""
        #: Of a font: its code page, or ``_SIGNS_ONLY``.
        self.page: int | None = None
        #: Of a style: its outline level and the style that it is based on.
        self.level: int | None = None
        self.parent: int | None = None
        #: Whether it is a style of characters, tables or sections.
        self.is_other = False


class _Story:
    """
    A text of its own: the body, a note, a text box or the number of a list.

    Parameters
    ----------
    kind : str, optional
        What it is, one of the values of ``_STORIES``. Default: ``""``, the
        body.

    Notes
    -----
    ``raw`` holds the bytes that are not decoded yet, in the font ``font``,
    and ``text`` what stands before them in the paragraph. ``lines``,
    ``cells`` and ``rows`` are what is read so far of a cell, a row and a
    table, ``boxes`` is what the text boxes in the paragraph hold, and
    ``blocks`` is what is finished.
    """

    __slots__ = (
        "blocks",
        "boxes",
        "cells",
        "font",
        "is_hidden",
        "kind",
        "lines",
        "raw",
        "rows",
        "text",
    )

    def __init__(self, kind: str = "") -> None:
        self.kind = kind
        self.raw = bytearray()
        self.font: int | None = None
        self.text = io.StringIO()
        self.is_hidden = False
        self.boxes: list[Any] = []
        self.lines: list[Any] = []
        self.cells: list[Any] = []
        self.rows: list[Any] = []
        self.blocks: list[Any] = []

    def has_text(self) -> bool:
        """Whether something stands in the paragraph already."""
        return bool(self.raw or self.boxes or self.text.tell())


class _State(NamedTuple):
    """What the words before have set, for the group that is open."""

    story: _Story
    kind: str = _TEXT
    #: The kind of text around a frame.
    around: str = _TEXT
    #: The number of the font; ``None`` for the one of the document.
    font: int | None = None
    #: How many characters stand in for a ``\u`` word.
    stand_in: int = 1
    hidden: bool = False
    #: Whether a tracked change removed the text, or moved it away.
    removed: bool = False
    in_table: bool = False
    style: int = 0
    #: The outline level: 1 is the top, 0 says that it is body text.
    level: int | None = None


#: What a word changes in the settings.
_SETTINGS: dict[bytes, dict[str, Any]] = {
    b"intbl": {"in_table": True},
    b"pard": {"in_table": False, "style": 0, "level": None},
    b"plain": {"font": None, "hidden": False, "removed": False},
}

#: The same, where it depends on the number of the word (``None`` without one).
_BY_NUMBER: dict[bytes, Callable[[int | None], dict[str, Any]]] = {
    b"deleted": lambda n: {"removed": n != 0},
    b"f": lambda n: {"font": n},
    b"itap": lambda n: {"in_table": bool(n)},
    b"mvf": lambda n: {"removed": n != 0},
    b"outlinelevel": lambda n: {"level": _level(n) or 0},
    b"s": lambda n: {"style": n or 0},
    b"uc": lambda n: {"stand_in": 1 if n is None else max(n, 0)},
    b"v": lambda n: {"hidden": n != 0},
}

#: Words that may stand after ``\*``: "pass over the group if you do not know
#: its word". ``\cs`` is a character style, and its text is text.
_KNOWN = frozenset({*_KINDS, *_INNER, *_STORIES, b"cs"})

#: All words that mean something here. The rest, nine of ten in the files that
#: Word writes, say how the text looks.
_ACTIVE = (
    _KNOWN
    | _SKIPPED
    | {*_CHARACTERS, *_SETTINGS, *_BY_NUMBER, *_PAGES}
    | _ENDS
    | {b"ansicpg", b"bin", b"deff", b"u"}
    | {b"cpg", b"ds", b"fcharset", b"sbasedon", b"ts"}  # in lists of fonts and styles
)

#: A sign of a font that the file does not name, in the number of a list.
_ANY_BULLET = re.compile("[\uf020-\uf0ff]")

#: The numbers of ``\outlinelevel`` that are headings; 9 is body text.
_OUTLINE = range(9)

#: The name that a built-in heading style has in every language; others that
#: the user gave it follow after a comma.
_HEADING = re.compile(rb"\s*heading ([1-9])\s*(?:,|$)", re.IGNORECASE)


def _text_of(block: Any) -> Any:
    """Return the text of a paragraph, or of a table."""
    return block[1] if isinstance(block, tuple) else block


def _level(number: int | None) -> int | None:
    """Return the level of the heading that an outline level gives, if it gives one."""
    return number + 1 if number in _OUTLINE else None


def _private(code: int) -> str:
    """Return the private character for a code of a symbol font; a space is one."""
    return chr(code if code <= 0x20 else PRIVATE + code)  # noqa: PLR2004


def _codec(page: int | None) -> str | None:
    """Return the name of the codec for a code page, or ``None`` if there is none."""
    name = _CODECS.get(page or 0) or f"cp{page}"
    try:
        return codecs.lookup(name).name
    except LookupError:
        return None


class RichText:
    r"""
    The text of one RTF file.

    Parameters
    ----------
    stream : typing.BinaryIO
        The file, open for reading at the ``{`` with which the document
        begins. It must be able to seek.
    name : str
        How messages call the file.
    keep_hidden : bool, optional
        Read text that is formatted as hidden (``\v``). Default: ``True``.
    keep_notes : bool, optional
        Read footnotes and endnotes. Default: ``True``.

    Attributes
    ----------
    notes : list of _Text
        The footnotes and endnotes, in the order of the text. It is complete
        when :meth:`blocks` has ended.

    Notes
    -----
    **Developer note:** An object reads its file once.
    """

    def __init__(
        self,
        stream: BinaryIO,
        name: str,
        *,
        keep_hidden: bool = True,
        keep_notes: bool = True,
    ) -> None:
        self._stream = stream
        self._name = name
        self._keep_hidden = keep_hidden
        self._keep_notes = keep_notes
        self._ended = False  # whether the last block is read
        self.notes: list[Any] = []
        self._body = _Story()
        # The document's code page and font, and the fonts by their number.
        self._codec = "cp1252"
        self._default_font: int | None = None
        self._fonts: dict[int, _Font] = {}
        # The styles: their level and their parent; and the levels found so far.
        self._styles: dict[int, tuple[int | None, int | None]] = {}
        self._levels: dict[int, int | None] = {}
        self._entry = _Entry()
        # The words of a field, and whether they gave a character already.
        self._instruction = io.BytesIO()
        self._is_symbol = False
        # Whether a character was written as two halves; undecodable bytes.
        self._has_halves = False
        self._n_unknown = 0

    # -- the bytes ----------------------------------------------------------

    def _more(self, data: bytes, at: int) -> tuple[bytes, int]:
        """Return what is left of *data* and the next block of the file."""
        block = self._stream.read(_BLOCK)
        self._ended = not block
        return data[at:] + block, 0

    def _pass(self, data: bytes, at: int, count: int) -> tuple[bytes, int]:
        """Pass over *count* bytes."""
        left = len(data) - at
        if count <= left:
            return data, at + count
        self._stream.seek(count - left, 1)
        return self._more(b"", 0)

    def _pass_group(self, data: bytes, at: int) -> tuple[bytes, int, bool]:
        """
        Pass over the rest of a group, whatever it holds.

        Returns
        -------
        tuple of (bytes, int, bool)
            The data and the place behind the closing brace, and whether
            there is one.
        """
        depth = 1
        while True:
            found = _LIMIT.search(data, at)
            if not self._ended and (
                found is None or len(data) - found.start() < _AHEAD
            ):
                # What was found may go on in the next block.
                start = max(at, len(data) - _AHEAD) if found is None else found.start()
                data, at = self._more(data, start)
                continue
            if found is None:
                return data, len(data), False
            at = found.end()
            what = found.group()
            if what == b"{":
                depth += 1
            elif what == b"}":
                depth -= 1
                if not depth:
                    return data, at, True
            elif found.group(1):
                data, at = self._pass(data, at, int(found.group(1)))

    def check(self) -> None:
        """
        Refuse a file that is cut off, before anything of it is read.

        Raises
        ------
        ValueError
            If the group of the document does not end.

        Notes
        -----
        A document ends with ``}``, so nearly every file is known by its last
        bytes. The groups are followed only if something else stands there.
        """
        start = self._stream.tell()
        size = self._stream.seek(0, 2)
        self._stream.seek(max(start, size - 1024))
        tail = self._stream.read().rstrip(_BLANK)
        self._stream.seek(start)
        if not tail.endswith(b"}"):
            data, _ = self._more(b"", 0)
            if not self._pass_group(data, 1)[2]:
                raise self._cut_off()
            self._stream.seek(start)
            self._ended = False

    def _cut_off(self) -> ValueError:
        return ValueError(
            f"OfficeReader: {self._name} is cut off or damaged: not every group of"
            " its RTF document is closed. Get the file again, or open it in a word"
            " processor and save it."
        )

    # -- the words ----------------------------------------------------------

    def blocks(self) -> Iterator[Any]:  # noqa: PLR0912, PLR0915
        """
        Yield the body: its paragraphs, headings and tables.

        Yields
        ------
        _Text, _Heading or tuple of (str, _Text)
            As :meth:`OfficeReader._sections` takes them.

        Raises
        ------
        ValueError
            If groups are still open at the end of the file, too many are open
            at one time, or a row of a table has too many cells.
        """
        data, at = b"", 0
        state = _State(self._body)
        states: list[_State] = []
        left_out = 0  # characters that still stand in for a ``\u`` word
        starred = False
        while True:
            if not self._ended and len(data) - at < _AHEAD:
                data, at = self._more(data, at)
            found = _TOKEN.match(data, at)
            if found is None:
                raise self._cut_off()
            at = found.end()
            what = found.lastindex
            if what is None:  # line breaks between the words
                continue

            if what == _PLAIN:
                raw = found.group(what)
                if left_out:
                    raw, left_out = raw[left_out:], max(left_out - len(raw), 0)
                self._add(raw, state)
                starred = False
                continue

            if what == _HEX:
                if left_out:
                    left_out -= 1
                else:
                    self._add(bytes((int(found.group(what), 16),)), state)
                continue

            is_over = False  # whether the group ends here
            if what == _BRACE:
                left_out, starred = 0, False
                if found.group(what) == b"{":
                    if len(states) >= _MAX_DEPTH:
                        raise ValueError(
                            f"OfficeReader: {self._name}: more than {_MAX_DEPTH:,}"
                            " RTF groups are open at one time."
                        )
                    states.append(state)
                    continue
                is_over = True
            elif what == _SYMBOL:
                sign = found.group(what)
                if sign == b"*":
                    starred = True
                elif left_out:
                    left_out -= 1
                elif sign in b"\r\n":
                    self._end(b"par", state)
                elif sign in b"\\{}":
                    # As bytes: one can be the second half of a character.
                    self._add(sign, state)
                else:
                    self._add_text(_SIGNS.get(sign, ""), state)
            else:
                word = found.group(_WORD)
                if word not in _ACTIVE and not starred and not left_out:
                    continue
                number = int(found.group(_NUMBER)) if what == _NUMBER else None
                if left_out:
                    # Any word counts as one character. A word that is none keeps
                    # its meaning: then the writer has left out the stand-in.
                    left_out -= 1
                    if word in _CHARACTERS:
                        continue
                if word == b"bin":
                    data, at = self._pass(data, at, max(number or 0, 0))
                elif word == b"u":
                    self._add_code(number or 0, state)
                    left_out = state.stand_in
                elif self._is_left_out(word, state, starred=starred):
                    data, at, is_over = self._pass_group(data, at)
                    if not is_over:
                        raise self._cut_off()
                elif word in _CHARACTERS:
                    self._add_text(_CHARACTERS[word], state)
                elif state.kind in (_FONTS, _STYLES):
                    self._entry_word(word, number, state.kind)
                elif word in _ENDS:
                    self._end(word, state)
                else:
                    state = self._word(word, number, state)
                starred = False

            if is_over:
                before = states.pop()
                self._leave(state, before, is_last=not states)
                state = before
            if self._body.blocks:
                yield from self._body.blocks
                self._body.blocks = []
            if is_over and not states:
                break
        self._tell(data[at:])

    def _tell(self, rest: bytes) -> None:
        """Log what could not be read; *rest* follows the end of the document."""
        while not rest.strip(_BLANK) and not self._ended:
            rest, _ = self._more(b"", 0)
        if rest.strip(_BLANK):
            logger.warning(
                "OfficeReader: %s goes on after the end of its RTF document; the"
                " rest is not read.",
                self._name,
            )
        if self._n_unknown:
            logger.warning(
                "OfficeReader: %d character(s) of %s do not exist in the code page"
                " of their font; they are read as U+FFFD.",
                self._n_unknown,
                self._name,
            )

    def _is_read(self, state: _State) -> bool:
        """Whether a person sees the text here, or hidden text is asked for."""
        return not state.removed and (self._keep_hidden or not state.hidden)

    def _is_left_out(self, word: bytes, state: _State, *, starred: bool) -> bool:
        """Whether *word* opens a group of which nothing is read."""
        if word in _SKIPPED:
            return True
        if starred and (word not in _KNOWN or state.kind in (_FONTS, _STYLES)):
            return True
        if word in _STORIES:
            around = state.around if state.kind == _FRAME else state.kind
            is_wanted = self._keep_notes or _STORIES[word] != _NOTE
            return around != _TEXT or not is_wanted or not self._is_read(state)
        # Of a SYMBOL field, the words have given the character already.
        return word == b"fldrslt" and self._is_symbol

    def _word(self, word: bytes, number: int | None, state: _State) -> _State:
        """Do what a control word says; return the settings after it."""
        change = _SETTINGS.get(word)
        if word in _BY_NUMBER:
            change = _BY_NUMBER[word](number)
        if change is not None:
            return state._replace(**change)
        if word in _INNER:
            return state._replace(kind=state.around) if state.kind == _FRAME else state
        kind = _KINDS.get(word)
        if kind is not None:
            if word in (b"field", b"fldinst"):
                self._is_symbol = False
                self._instruction = io.BytesIO()
            around = state.around if state.kind == _FRAME else state.kind
            return state._replace(kind=kind, around=around)
        if word in _STORIES:
            story = _Story(_STORIES[word])
            if story.kind == _LIST_NUMBER == state.story.kind:
                return state  # a number in a number is one of them
            return _State(
                story, font=state.font, stand_in=state.stand_in, hidden=state.hidden
            )
        if word in _PAGES or word == b"ansicpg":
            self._codec = _codec(_PAGES.get(word, number)) or self._codec
        elif word == b"deff":
            self._default_font = number
        return state

    def _end(self, word: bytes, state: _State) -> None:
        """End what *word* ends: a paragraph, a cell or a row."""
        if state.kind != _TEXT:
            return
        if word == b"cell":
            self._end_cell(state.story)
        elif word == b"row":
            self._end_row(state.story)
        else:
            # A table in a cell is text of the cell, one line for each of its own.
            self._end_paragraph(state)

    def _leave(self, state: _State, before: _State, *, is_last: bool) -> None:
        """Do what the end of a group asks for; *before* are the settings around it."""
        if state.kind in (_FONTS, _STYLES) and state.kind != before.kind:
            self._end_entry(state.kind)
        elif state.kind == _INSTRUCTION != before.kind:
            self._end_instruction(before)
        story = state.story
        if not is_last and story is before.story:
            return
        if story.kind == _LIST_NUMBER:
            # A list can say what its bullet is in another place, by a font.
            number = self._take(story).replace("\t", " ").strip()
            if number:
                self._add_text(_ANY_BULLET.sub("\u2022", number) + " ", before)
            return
        if story.has_text():
            self._end_paragraph(state)
        self._end_table(story)
        if is_last:
            return
        if story.kind == _NOTE:
            note = _joined([_text_of(block) for block in story.blocks])
            if note.strip():
                self.notes.append(note)
        else:
            before.story.boxes += story.blocks

    # -- the text -----------------------------------------------------------

    def _add(self, raw: bytes, state: _State) -> None:
        """Add bytes of the file to the text."""
        if state.kind == _TEXT:
            if not raw or not self._is_read(state):
                return
            story = state.story
            if story.font != state.font:
                self._decode(story)
                story.font = state.font
            story.raw += raw
            story.is_hidden |= state.hidden
        elif state.kind == _INSTRUCTION:
            if self._instruction.tell() < _BLOCK:
                self._instruction.write(raw)
        elif state.kind != _FRAME:
            name, end, _ = raw.partition(b";")
            if len(self._entry.name) < _AHEAD:
                self._entry.name += name[:_AHEAD]
            if end:
                self._end_entry(state.kind)

    def _add_text(self, text: str, state: _State) -> None:
        """Add characters to the text."""
        if state.kind == _INSTRUCTION:
            self._add(text.encode("latin_1", "replace"), state)
        elif state.kind == _TEXT and text and self._is_read(state):
            self._decode(state.story)
            state.story.text.write(text)
            state.story.is_hidden |= state.hidden

    def _add_code(self, number: int, state: _State) -> None:
        r"""Add the character of a ``\u`` word."""
        code = number + 0x10000 if number < 0 else number
        if not 0 <= code <= 0x10FFFF:  # noqa: PLR2004
            code = 0xFFFD
        text = "" if code < 0x20 else chr(code)  # noqa: PLR2004
        symbols = self._font(state.font).symbols
        sign = code - PRIVATE if PRIVATE < code <= PRIVATE + 0xFF else code
        if symbols is not None and sign <= 0xFF and text.strip():  # noqa: PLR2004
            text = symbols.get(sign) or _private(sign)
        self._has_halves |= 0xD800 <= code <= 0xDFFF  # noqa: PLR2004
        self._add_text(text, state)

    def _font(self, number: int | None) -> _Font:
        """Return the font with that number, or how text without one is read."""
        found = self._fonts.get(self._default_font if number is None else number)
        return _Font(self._codec) if found is None else found

    def _decode(self, story: _Story) -> None:
        """Turn the bytes that a paragraph has so far into characters."""
        if not story.raw:
            return
        codec, symbols = self._font(story.font)
        if symbols is None:
            text = story.raw.decode(codec, "replace")
            self._n_unknown += text.count("\ufffd")
        else:
            text = "".join(symbols.get(code) or _private(code) for code in story.raw)
        story.text.write(text)
        story.raw.clear()

    def _take(self, story: _Story) -> Any:
        """Return the text of the paragraph so far, and begin the next one."""
        self._decode(story)
        text = story.text.getvalue()
        if self._has_halves:  # one character, written as two words
            text = text.encode("utf_16_le", "surrogatepass").decode(
                "utf_16_le", "replace"
            )
        made = _Text(text, story.is_hidden)
        story.text = io.StringIO()
        story.is_hidden = False
        return made

    # -- paragraphs and tables ----------------------------------------------

    def _end_paragraph(self, state: _State) -> None:
        story = state.story
        if state.in_table or story.cells:
            self._end_line(story)
            return
        self._end_table(story)
        text = self._take(story)
        level = self._level(state) if story is self._body else None
        story.blocks.append(_Heading(text, level, text.hidden) if level else text)
        story.blocks += story.boxes
        story.boxes = []

    def _end_line(self, story: _Story) -> None:
        """End a paragraph in a cell."""
        story.lines.append(self._take(story))
        story.lines += [_text_of(block) for block in story.boxes]
        story.boxes = []

    def _end_cell(self, story: _Story) -> None:
        self._end_line(story)
        cell = _joined(story.lines)
        story.lines = []
        story.cells.append(_Text(cell.strip(), cell.hidden))
        if len(story.cells) > _MAX_COLUMNS:
            raise ValueError(
                f"OfficeReader: {self._name}: a row of a table has more than"
                f" {_MAX_COLUMNS:,} cells."
            )

    def _end_row(self, story: _Story) -> None:
        if story.lines or story.has_text():
            self._end_cell(story)  # the last cell has no ``\cell``
        if any(story.cells):
            story.rows.append(_joined(story.cells, "\t"))
        story.cells = []

    def _end_table(self, story: _Story) -> None:
        if story.lines or story.cells:
            self._end_row(story)
        if story.rows:
            story.blocks.append(("table", _joined(story.rows)))
            story.rows = []

    def _level(self, state: _State) -> int | None:
        """Return the level of the heading that a paragraph is, if it is one."""
        if state.level is not None:
            return state.level
        # A style without a level has that of the style that it is based on.
        level: int | None = None
        number: int | None = state.style
        passed = []
        while level is None and number in self._styles and number not in self._levels:
            passed.append(number)
            self._levels[number] = None  # ends a circle
            level, number = self._styles[number]
        if level is None:
            level = self._levels.get(number)
        self._levels.update(dict.fromkeys(passed, level))
        return level

    # -- lists of fonts and styles, and fields ------------------------------

    def _entry_word(self, word: bytes, number: int | None, kind: str) -> None:
        """Read a word of the list of fonts or styles."""
        entry = self._entry
        if kind == _FONTS:
            if word == b"f":
                self._end_entry(kind)  # nothing need stand between two
                self._entry = _Entry(number)
            elif word == b"fcharset":
                entry.page = (
                    _SIGNS_ONLY if number == _SIGNS_ONLY else _CHARSETS.get(number or 0)
                )
            elif word == b"cpg":
                entry.page = number
        elif word == b"s":
            entry.number = number
        elif word == b"outlinelevel":
            entry.level = _level(number) or 0
        elif word == b"sbasedon":
            entry.parent = number
        elif word in (b"cs", b"ds", b"ts"):
            entry.is_other = True

    def _end_entry(self, kind: str) -> None:
        """Keep the font or style whose entry ends here."""
        entry, self._entry = self._entry, _Entry()
        if kind == _FONTS:
            if entry.number is None:
                return
            symbols = symbol_table(entry.name.decode("latin_1"))
            if symbols is None and entry.page == _SIGNS_ONLY:
                symbols = {}
            codec = _codec(entry.page) if entry.page else None
            self._fonts[entry.number] = _Font(codec or self._codec, symbols)
        elif not entry.is_other and (entry.name.strip() or entry.number is not None):
            named = _HEADING.match(entry.name)
            if entry.level is None and named:
                entry.level = int(named[1])
            self._styles[entry.number or 0] = entry.level, entry.parent

    def _end_instruction(self, around: _State) -> None:
        """Read the words of a field: SYMBOL holds a character, and shows it."""
        found = _SYMBOL_FIELD.match(self._instruction.getvalue().decode("latin_1"))
        if found is None:
            return
        digits, switches = found.groups()
        code = int(digits, 16 if digits[:2] in ("0x", "0X") else 10)
        font = _FIELD_FONT.search(switches)
        symbols = symbol_table((font[1] or font[2] or "") if font else "")
        if symbols is not None:
            text = symbols.get(code & 0xFF) or _private(code & 0xFF)
        elif code <= 0xFF:  # noqa: PLR2004
            text = bytes((code,)).decode("cp1252", "replace")
        else:
            text = chr(code) if code <= 0x10FFFF else "\ufffd"  # noqa: PLR2004
        self._is_symbol = True
        kind = around.around if around.kind == _FRAME else around.kind
        self._add_text(text, around._replace(kind=kind))
