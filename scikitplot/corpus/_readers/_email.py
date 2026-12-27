# scikitplot/corpus/_readers/_email.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Reader for e-mail messages (``.eml``) and mailboxes (``.mbox``).

:class:`EmailReader` gives one record per message, parsed with the standard
library :mod:`email` package: the subject and the body as text, the other
headers as fields. A forwarded message is a record of its own. Attachments
are read by the reader registered for their extension, under the limits of
:class:`~scikitplot.corpus._readers.ZipReader`, which this reader is.

What decides the format:

A ``.mbox`` file is a mailbox. Any other file is a mailbox when it begins as
one does (below), else one message.

Where a message begins in a mailbox:

At a line that begins with ``From`` and a space, holds a time (``16:39``)
and a year (``2001``), and is followed by a header line (``Name: value``). A
sentence of a body that begins with "From" does not match. One ``>`` is taken
off a line that begins with ``>From``, ``>>From`` and so on, as programs that
write mailboxes put one there.

Which text is the body:

* The unnamed ``text/plain`` and ``text/html`` parts that are not
  attachments, in their order.
* Of the versions of one text (``multipart/alternative``): the plain one if
  it is not blank, else the last one that is not blank.
* Lines that the sending program broke only for display (``format=flowed``)
  are joined again.
* HTML is reduced to its visible text here, not by
  :class:`~scikitplot.corpus._readers.HTMLReader`: that reader takes the
  text of paragraphs, lists and tables, and most mail programs write a line
  as a bare ``<div>``.

Python compatibility:

Python 3.8-3.15. Standard library only.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import io
import logging
import math
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from email import message_from_bytes
from email.message import Message
from email.policy import Compat32
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generator, Optional  # noqa: F401

from .._base import _TEXT_RATIO_FLOOR, ReadCoverage
from .._schema import SectionType, SourceType
from ._html import _declared_charset
from ._mhtml import _root_first
from ._text import _bom_encoding, _decodes
from ._zip import (
    _MAX_BYTES_PER_CHAR,
    ArchiveBudgetError,
    ArchiveNestingError,
    ZipReader,
    _archive_ctx,
    _ExtractBudget,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._zip import _Selected

logger = logging.getLogger(__name__)

__all__ = ["EmailReader"]

_DEFAULT_MAX_MESSAGE_BYTES = 50 * 1024 * 1024
#: Deepest nesting of parts and forwarded messages accepted in one message.
_MAX_DEPTH = 32
#: Longest ``Content-*`` header accepted. The standard library reads these
#: several times for each part, with a cost that grows faster than their
#: length on older Pythons; real ones take a few hundred bytes.
_MAX_CONTENT_HEADER_CHARS = 16 * 1024
#: Most characters kept of one header; the names of cut ones are recorded.
_MAX_HEADER_CHARS = 64 * 1024
#: Most bytes of a mailbox read as one line.
_MAX_LINE_BYTES = 1024 * 1024
#: Messages of one mailbox that log a warning when something is left out;
#: ``coverage`` counts all of them.
_MAX_WARNINGS = 20
#: Codecs of Python that are not charsets of mail.
_NOT_CHARSETS = frozenset(
    {"idna", "punycode", "raw-unicode-escape", "undefined", "unicode-escape"}
)
#: Charsets that mail names while it is written in a larger one of the same
#: family, by the name Python gives them. The Encoding Standard of the web
#: (WHATWG) reads them so.
_WIDER_CHARSETS = {
    "iso8859-1": "cp1252",
    "iso8859-9": "cp1254",
    "tis-620": "cp874",
    "gb2312": "gb18030",
    "gbk": "gb18030",
    "big5": "big5hkscs",
    "euc_kr": "cp949",
    "shift_jis": "cp932",
}
_FORWARDED_TYPES = ("message/rfc822", "message/global")
_TEXT_TYPES = ("text/plain", "text/html")
#: Metadata key of each header kept beside sender, date and subject.
_HEADER_KEYS = (
    ("message_id", "Message-ID"),
    ("in_reply_to", "In-Reply-To"),
    ("email_to", "To"),
    ("email_cc", "Cc"),
    ("email_date", "Date"),
    ("references", "References"),
)

_TIME_RE = re.compile(rb"\d\d:\d\d")
_YEAR_RE = re.compile(rb"\b(?:19|20)\d\d\b")
#: A header line; ``http://...`` is not one.
_HEADER_LINE_RE = re.compile(rb">?From |[!-9;-~]+[ \t]*:(?!//)")
_QUOTED_FROM_RE = re.compile(rb">+From ")
#: An encoded word (RFC 2047): ``=?charset?B or Q?text?=``.
_WORD_RE = re.compile(r"=\?([^?\s]+)\?([bBqQ])\?([^?]*)\?=")
_CONTROLS = dict.fromkeys((*range(32), 127))


class _MessageRefusedError(ValueError):
    """One message exceeds a limit or is none; ``reason`` is its coverage key."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


# ===========================================================================
# Parsing one message within bounds
# ===========================================================================


class _Part(Message):
    """A message part that knows its depth and refuses to nest or grow past the limits."""

    def __init__(self, policy: Any = None) -> None:
        super().__init__(policy=policy)
        self._depth = 0
        self._tally = [0]  # shared by every part of one message
        self._top = True  # a message itself, not a part of one

    def attach(self, payload: _Part) -> None:
        """Add a part below this one; the parser calls it as each part begins."""
        payload._depth = self._depth + 1
        payload._tally = self._tally
        payload._top = self.get_content_maintype() == "message"
        self._tally[0] += 1
        if payload._depth > _MAX_DEPTH:
            raise _MessageRefusedError(
                "too-deep", f"parts nested deeper than {_MAX_DEPTH} levels"
            )
        if self._tally[0] > self.policy.max_parts:
            raise _MessageRefusedError(
                "too-many-parts", f"more than max_files={self.policy.max_parts:,} parts"
            )
        super().attach(payload)


class _MailPolicy(Compat32):
    """The parser's default policy with bounded parts and headers as they were sent."""

    message_factory = _Part
    max_parts = 10_000

    def header_source_parse(self, sourcelines: list[str]) -> tuple[str, str]:
        """Return a header's name and value, refusing an oversized ``Content-*`` one."""
        name, value = super().header_source_parse(sourcelines)
        if len(value) > _MAX_CONTENT_HEADER_CHARS and name.lower().startswith(
            "content-"
        ):
            raise _MessageRefusedError(
                "header-too-large",
                f"a {name.strip()} header of {len(value):,} characters"
                f" (at most {_MAX_CONTENT_HEADER_CHARS:,})",
            )
        return name, value

    def header_fetch_parse(self, name: str, value: Any) -> Any:  # noqa: ARG002
        """Return the value unchanged: :func:`_header_text` decodes it."""
        return value


# ===========================================================================
# Text of headers and bodies
# ===========================================================================


def _charset(name: str | None) -> str | None:
    """
    Return *name* when it is a codec that mail text can be written in, else ``None``.

    Examples
    --------
    >>> _charset("ISO-8859-9"), _charset("x-unknown"), _charset("hex")
    ('ISO-8859-9', None, None)
    """
    if not name:
        return None
    try:
        info = codecs.lookup(name)
    except (LookupError, ValueError):  # ValueError: a NUL in the name
        return None
    if info.name in _NOT_CHARSETS or not getattr(info, "_is_text_encoding", True):
        return None
    return name


def _mostly_decodes(raw: bytes, codec: str) -> bool:
    r"""
    Return whether *raw* is text in *codec* that was damaged on its way.

    It is when more letters outside ASCII are whole than broken. Text in
    another charset has hardly a whole one.

    Examples
    --------
    >>> _mostly_decodes(b"caf\xc3\xa9 cr\xc3\xa8me \xc3", "utf-8")
    True
    >>> _mostly_decodes(b"caf\xe9 cr\xe8me", "utf-8")
    False
    """
    text = raw.decode(codec, "replace")
    beyond_ascii = len(text) - len(text.encode("ascii", "ignore"))
    return beyond_ascii > 2 * text.count("\ufffd")


def _codec(raw: bytes, declared: str | None = None, *, html: bool = False) -> str:
    r"""
    Return the codec for the text *raw*, to decode it with ``"replace"``.

    The first of these that decodes all of it: a byte-order mark, the
    *declared* charset, UTF-8, the charset an HTML text names itself,
    ``cp1252``, ``latin-1``. The order is that of
    :func:`~scikitplot.corpus._readers._html.page_codec`; a declared charset
    of :data:`_WIDER_CHARSETS` gives way to its larger one. The first four
    also count when the text is damaged (:func:`_mostly_decodes`): a letter
    cut in two costs that letter, not the whole text.

    Examples
    --------
    >>> _codec(b"\xfe", "iso-8859-9"), _codec(b"\xfe", "x-unknown"), _codec(b"ok")
    ('cp1254', 'cp1252', 'utf-8')
    """
    bom = _bom_encoding(raw)
    if bom is not None:
        return bom
    declared = _charset(declared)
    wider = _WIDER_CHARSETS.get(codecs.lookup(declared).name) if declared else None
    named = _charset(_declared_charset(raw)) if html else None
    order = (
        (wider, _decodes),
        (declared, _decodes),
        # Bytes that are ASCII alone are UTF-8 too, so they say nothing yet:
        # Japanese mail can be written in them.
        (None if raw.isascii() else "utf-8", _decodes),
        (wider or declared, _mostly_decodes),
        ("utf-8", _decodes),
        ("utf-8", _mostly_decodes),
        (named, _decodes),
        (named, _mostly_decodes),
        ("cp1252", _decodes),
    )
    for codec, fits in order:
        if codec is not None and fits(raw, codec):
            return codec
    return "latin-1"


def _decode_word(encoding: str, text: str) -> bytes | None:
    """Return the bytes of one encoded word's *text*, or ``None`` when it is damaged."""
    try:
        raw = text.encode("ascii", "surrogateescape")
        if encoding in "qQ":
            return binascii.a2b_qp(raw, header=True)
        return base64.b64decode(raw + b"=" * (-len(raw) % 4))
    except ValueError:  # binascii.Error and UnicodeError are ValueErrors
        return None


def _header_text(value: str, charset: str | None = None) -> str:
    r"""
    Return a header's value as one line of text, its encoded words decoded.

    Neighbouring encoded words with one charset are joined before they are
    decoded, since some programs split a character between two of them. Raw
    8-bit text is UTF-8, else in *charset*, the one the message names for its
    body. A damaged word stays as it was sent.

    Examples
    --------
    >>> _header_text("=?utf-8?q?Caf=C3=A9?=\r\n =?utf-8?b?IG1lbnU=?= (new)")
    'Caf\xe9 menu (new)'
    """
    value = value.replace("\r", "").replace("\n", "")
    out: list[str] = []
    run: list[bytes] = []
    run_charset = ""

    def flush() -> None:
        if run:
            raw = b"".join(run)
            out.append(raw.decode(_codec(raw, run_charset), "replace"))
            run.clear()

    def plain(text: str) -> None:
        if text:
            raw = text.encode("utf-8", "surrogateescape")
            utf8 = _decodes(raw, "utf-8")
            codec = "utf-8" if utf8 else _codec(raw, charset)
            out.append(raw.decode(codec, "replace"))

    end = 0
    for match in _WORD_RE.finditer(value):
        name, encoding, text = match.groups()
        decoded = _decode_word(encoding, text)
        gap = value[end : match.start()]
        if decoded is None:
            continue
        name = name.partition("*")[0].lower()  # RFC 2231: charset*language
        if gap.strip() or not end:
            flush()
            plain(gap)
        elif name != run_charset:
            flush()
        run_charset = name
        run.append(decoded)
        end = match.end()
    flush()
    plain(value[end:])
    return " ".join("".join(out).split()).translate(_CONTROLS)


def _iso_date(value: str) -> str | None:
    """
    Return a ``Date`` header in ISO 8601 form, or ``None`` when it is not a date.

    Examples
    --------
    >>> _iso_date("Mon, 14 May 2001 16:39:00 -0700")
    '2001-05-14T16:39:00-07:00'
    >>> _iso_date("yesterday") is None
    True
    """
    try:
        return parsedate_to_datetime(value).isoformat()
    except (TypeError, ValueError, IndexError, OverflowError):
        # The type depends on the Python version and on what is wrong.
        return None


class _VisibleText(HTMLParser):
    """Collect the text of an HTML body: a line for each block, no scripts or styles."""

    _BLOCKS = frozenset(
        "address article aside blockquote body br center dd div dl dt fieldset"  # noqa: SIM905
        " figcaption figure footer form h1 h2 h3 h4 h5 h6 header hr li main nav ol"
        " p pre section table tr ul".split()
    )
    _HIDDEN = frozenset({"script", "style", "title"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._pieces: list[str] = []
        self._hidden: str | None = None

    def handle_starttag(self, tag: str, attrs: Any) -> None:  # noqa: ARG002
        """Begin a line at a block and a word at a table cell."""
        if self._hidden is None and tag in self._HIDDEN:
            self._hidden = tag
        if tag in self._BLOCKS:
            self._pieces.append("\n")
        elif tag in ("td", "th"):
            self._pieces.append(" ")

    def handle_endtag(self, tag: str) -> None:
        """End a line at a block, and the hidden element at its end tag."""
        if tag == self._hidden:
            self._hidden = None
        elif tag in self._BLOCKS:
            self._pieces.append("\n")

    def handle_data(self, data: str) -> None:
        """Keep text; a line break in the source is a space."""
        if self._hidden is None:
            self._pieces.append(data.replace("\n", " ").replace("\r", " "))

    def text(self) -> str:
        """Return the lines that hold text, each with single spaces."""
        lines = (" ".join(line.split()) for line in "".join(self._pieces).split("\n"))
        return "\n".join(line for line in lines if line)


def _param(part: Message, name: str, header: str = "Content-Type") -> Any:
    """
    Return a parameter of a part's header, as :meth:`Message.get_param` does.

    ``None`` also where the standard library fails on a damaged header
    (parameters numbered in part, on older Pythons).
    """
    try:
        return part.get_param(name, header=header)
    except TypeError:
        return None


def _header(message: Message, name: str) -> str:
    """Return the header *name* of a message as text, ``""`` without one."""
    value = message.get(name, "")
    charset = None
    if not value.isascii():
        named = (_param(part, "charset") for part in message.walk())
        charset = next((c for c in named if isinstance(c, str) and c), None)
    return _header_text(value, charset)


def _payload(part: Message) -> bytes:
    """Return the decoded bytes of a leaf *part*; damaged encodings give what is readable."""
    # Only bytes are asked for: the declared charset is for _part_text, which
    # checks it, and not for get_payload, which would use it as it is.
    content_type = part["Content-Type"]
    del part["Content-Type"]
    try:
        raw = part.get_payload(decode=True)
    except ValueError:  # damaged uuencoded text, on older Pythons
        raw = part.get_payload().encode("utf-8", "replace")
    finally:
        if content_type is not None:
            part["Content-Type"] = content_type
    return raw or b""


def _unflow(text: str, *, delsp: bool) -> str:
    r"""
    Join the lines of ``format=flowed`` text (RFC 3676) into its paragraphs.

    A line that ends with a space goes on in the next one, if that is quoted
    as deeply (``>``) and is not the line ``"-- "`` before a signature.

    Parameters
    ----------
    text : str
        The text, its lines ended by ``\n``.
    delsp : bool
        Whether that space only marks the break (``delsp=yes``) and goes.

    Examples
    --------
    >>> _unflow("a build \ning \n> quoted \n> text\n", delsp=True)
    'a building\n> quotedtext\n'
    """
    pieces: list[str] = []
    open_depth = -1  # quote depth of a line that goes on; -1: none does
    for line in text.split("\n"):
        content = line.lstrip(">")
        depth = len(line) - len(content)
        content = content[1:] if content.startswith(" ") else content
        signature = content == "-- "
        if depth != open_depth or signature:
            pieces.append("\n" + ">" * depth + (" " if depth and content else ""))
        flows = content.endswith(" ") and not signature
        pieces.append(content[:-1] if flows and delsp else content)
        open_depth = depth if flows else -1
    return "".join(pieces)[1:]


def _part_text(part: Message) -> str:
    """Return the text of a ``text/plain`` or ``text/html`` part, blank ends taken off."""
    raw = _payload(part)
    html = part.get_content_type() == "text/html"
    declared = _param(part, "charset")
    if isinstance(declared, tuple):  # RFC 2231: (charset, language, text)
        declared = declared[2]
    text = raw.decode(_codec(raw, declared, html=html), "replace")
    if html:
        parser = _VisibleText()
        parser.feed(text)
        parser.close()
        return parser.text()
    text = text.replace("\r\n", "\n")
    if str(_param(part, "format")).lower() == "flowed":
        text = _unflow(text, delsp=str(_param(part, "delsp")).lower() == "yes")
    return text.strip()


def _file_name(part: Message) -> str:
    """
    Return the name a part gives its content, without folders; ``""`` for none.

    ``filename`` of ``Content-Disposition``, else ``name`` of
    ``Content-Type``; RFC 2231 and RFC 2047 forms are decoded.
    """
    for param, header in (
        ("filename", "Content-Disposition"),
        ("name", "Content-Type"),
    ):
        value = _param(part, param, header)
        if isinstance(value, tuple):  # RFC 2231: (charset, language, text)
            raw = value[2].encode("latin-1", "replace")
            value = raw.decode(_codec(raw, value[0]), "replace")
        elif value:
            value = _header_text(value)
        if value:
            name = re.split(r"[/\\]", value)[-1].translate(_CONTROLS).strip()
            if name:
                return name
    return ""


def _is_body(part: _Part) -> bool:
    """
    Return whether a leaf *part* is text of the message itself, not a file.

    The one part of a simple message is, also when it has a name.
    """
    return (
        part.get_content_type() in _TEXT_TYPES
        and part.get_content_disposition() != "attachment"
        and (part._top or not _file_name(part))
    )


def _children(part: _Part) -> list[_Part]:
    """Return the parts below *part* that can hold its text, the root of a page first."""
    children = part.get_payload()
    if part.get_content_type() == "multipart/related":
        start = _param(part, "start")
        return _root_first(children, start if isinstance(start, str) else None)
    return children


def _body_texts(part: _Part) -> list[str]:
    """
    Return the texts that make up the body below *part*, in order, none blank.

    Of a ``multipart/alternative``, one version (see the module's notes).
    Each part is decoded once.
    """
    if part.get_content_maintype() == "message":
        return []
    if not part.is_multipart():
        text = _part_text(part) if _is_body(part) else ""
        return [text] if text else []
    children = _children(part)
    kind = part.get_content_type()
    if kind == "multipart/alternative":
        plain = [c for c in children if c.get_content_type() == "text/plain"]
        others = [c for c in children if c.get_content_type() != "text/plain"]
        for child in (*plain, *reversed(others)):
            texts = _body_texts(child)
            if texts:
                return texts
        return []
    if kind == "multipart/related":
        children = children[:1]
    return [text for child in children for text in _body_texts(child)]


@dataclass
class _Enclosed:
    """What a message carries besides its body, in order."""

    files: list[tuple[str, Message]] = field(default_factory=list)
    forwarded: list[Message] = field(default_factory=list)
    #: Parts without a name, or notices such as a delivery report.
    unnamed: int = 0
    #: Pictures and styles of an HTML body.
    page_parts: int = 0
    #: What the parser found wrong, by the names :mod:`email.errors` has.
    defects: set[str] = field(default_factory=set)


def _collect_enclosed(part: _Part, found: _Enclosed) -> None:
    """Add the files, forwarded messages and other parts below *part* to *found*."""
    found.defects.update(type(defect).__name__ for defect in part.defects)
    kind = part.get_content_type()
    if part.is_multipart() and part.get_content_maintype() != "message":
        children = _children(part)
        for position, child in enumerate(children):
            if (
                kind == "multipart/related"
                and position > 0
                and not child.is_multipart()
                and child.get_content_disposition() != "attachment"
            ):
                found.page_parts += 1
            else:
                _collect_enclosed(child, found)
    elif part.is_multipart() and kind in _FORWARDED_TYPES:
        found.forwarded.extend(part.get_payload())
    elif not _is_body(part):
        name = "" if part.is_multipart() else _file_name(part)
        if name:
            found.files.append((name, part))
        else:
            found.unnamed += 1


# ===========================================================================
# Splitting a mailbox
# ===========================================================================


def _begins_message(line: bytes, following: bytes) -> bool:
    r"""
    Return whether *line* of a mailbox begins a message, given the line after it.

    Examples
    --------
    >>> _begins_message(b"From a@b.org Mon May 14 16:39:00 2001\n", b"To: c@d.org\n")
    True
    >>> _begins_message(b"From 16:39 we were late.\n", b"See http://b.org\n")
    False
    """
    return (
        line.startswith(b"From ")
        and _TIME_RE.search(line) is not None
        and _YEAR_RE.search(line) is not None
        and _HEADER_LINE_RE.match(following) is not None
    )


def _is_deleted(message: Message) -> bool:
    """
    Return whether a mail program marked this message of a mailbox as deleted.

    The message stays in the file until the program compacts it. Thunderbird
    sets bit 8 of ``X-Mozilla-Status``, a hexadecimal number; others write
    ``D`` in ``X-Status``, as :class:`mailbox.mboxMessage` does.
    """
    try:
        expunged = int(message.get("X-Mozilla-Status", "0"), 16) & 8
    except ValueError:
        expunged = 0
    return bool(expunged) or "D" in message.get("X-Status", "")


def _split_mailbox(
    fh: Any, max_message_bytes: int
) -> Generator[bytes | None, None, None]:
    """
    Yield each message of a mailbox, or ``None`` for one past *max_message_bytes*.

    One message is in memory at a time.

    Parameters
    ----------
    fh : file-like
        The mailbox, open for reading bytes.
    max_message_bytes : int
        Larger messages are passed over.

    Raises
    ------
    ValueError
        If the first line that is not blank does not begin a message.
    """
    lines: list[bytes] | None = None  # None: no message has begun
    size = 0
    line_start = True
    line = fh.readline(_MAX_LINE_BYTES)
    while line:
        following = fh.readline(_MAX_LINE_BYTES)
        if line_start and _begins_message(line, following):
            if lines is not None:
                yield b"".join(lines) if size <= max_message_bytes else None
            lines, size = [], 0
        elif lines is None:
            if line.strip():
                raise ValueError("it does not begin with a mailbox's 'From ' line")
        else:
            if line_start and _QUOTED_FROM_RE.match(line):
                line = line[1:]
            size += len(line)
            if size <= max_message_bytes:
                lines.append(line)
            else:
                lines.clear()
        line_start = line.endswith(b"\n")
        line = following
    if lines is not None:
        yield b"".join(lines) if size <= max_message_bytes else None


# ===========================================================================
# EmailReader
# ===========================================================================


@dataclass
class EmailReader(ZipReader):
    r"""
    Read an e-mail message (``.eml``) or a mailbox (``.mbox``), one record per message.

    The text of a record is the subject, a blank line and the body. A
    forwarded message is a record of its own, and each attachment is read by
    the reader registered for its extension, as a member of an archive is.

    Parameters
    ----------
    input_path : pathlib.Path
        The ``.eml`` or ``.mbox`` file. A mailbox without an extension (such
        as Thunderbird's ``Inbox``) can be given to this class directly.
    attachments : bool, optional
        Read attached files. With ``False`` only their names are recorded.
        Default: ``True``.
    max_message_bytes : int, optional
        A larger message is refused; in a mailbox it is skipped and counted
        (``"too-large"``). Reading takes about eight times a message's size
        in memory. Default: 50 MiB.
    max_files : int, optional
        MIME parts accepted in one message. Default: 10 000.
    max_text_chars : int or None, optional
        Most characters of text the whole file may yield. Default: ``None``:
        the text of mail cannot outgrow the file, and attached files are
        bounded by ``max_text_chars_per_byte`` and their own readers.

    Attributes
    ----------
    file_types : list of str
        Class variable. ``[".eml", ".mbox"]``.
    coverage : ReadCoverage
        After a read: messages and attachments read, empty and skipped.

    Raises
    ------
    ValueError
        If a file holds neither a message nor a mailbox, or a single message
        exceeds a limit.

    See Also
    --------
    scikitplot.corpus._readers.ZipReader : The limits and the options for
        attachments: ``max_total_bytes``, ``max_depth``, ``reader_kwargs``,
        ``skip_unsupported`` and the text limits.
    scikitplot.corpus._readers.MHTMLReader : A saved web page, also a MIME
        message.

    Notes
    -----
    **User note.** A record's ``source_title`` is the subject,
    ``source_author`` the sender and ``source_date`` the date in ISO 8601
    form (``None`` when it is not a date; ``email_date`` holds it as it was
    sent). Its metadata holds ``message_index`` (place in the mailbox, from
    0), ``message_id``, ``in_reply_to``, ``references``, ``email_to``,
    ``email_cc``, ``body_start`` (where the body begins in the text) and
    ``attachments`` (names of the attached files). The metadata names
    people: leave out what an export must not show. Blind copies (``Bcc``)
    are never recorded.

    A forwarded message also has ``forwarded_depth`` and ``forwarded_in``
    (the outer message's id). The text of an attachment is labelled
    ``<file>/<name>``, in a mailbox ``<file>/<message_index>/<name>``, and
    has ``message_index`` and ``message_id``.

    **What is not read.** Pictures inside an HTML body (``page_parts``
    counts them), encrypted text, and files without a reader or a name,
    which ``coverage`` counts. So does it count the messages of a mailbox
    that are marked as deleted (``"deleted"``): mail programs keep them in
    the file until they compact it. A message with neither subject nor text
    counts as empty.

    **Limits.** Each message has an extraction limit of its own, from its
    own size, and the whole file has one for the text of its attachments. A
    message whose attachments exceed either keeps its text; the rest of its
    attachments are left out with a warning and counted (``"over-budget"``,
    ``"too-deep"``), so a hostile attachment does not end a mailbox. Inside
    an archive the archive's limit applies, and exceeding it ends the
    archive. A ``max_text_chars`` you set counts all text and refuses.

    **Developer note.** The parser is bounded while it runs: ``_Part.attach``
    counts parts and depth, and ``_MailPolicy`` bounds the headers it reads
    again and again. Both are extension points :mod:`email` documents.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import scikitplot.corpus._readers
    >>> from scikitplot.corpus._base import DocumentReader
    >>> path = Path(tempfile.mkdtemp()) / "letter.eml"
    >>> _ = path.write_bytes(
    ...     b"From: Ana <ana@example.org>\nSubject: The contract\n"
    ...     b"Date: Mon, 14 May 2001 16:39:00 -0700\n\nPlease sign it by Friday.\n"
    ... )
    >>> doc = next(DocumentReader.create(path).get_documents())
    >>> doc.text
    'The contract\n\nPlease sign it by Friday.'
    >>> doc.source_author, doc.source_date
    ('Ana <ana@example.org>', '2001-05-14T16:39:00-07:00')
    """

    file_types: ClassVar[list[str] | None] = [".eml", ".mbox"]
    _BOMB: ClassVar[str] = "attachment"

    attachments: bool = field(default=True)
    """Read attached files; ``False`` records only their names."""

    max_message_bytes: int = field(default=_DEFAULT_MAX_MESSAGE_BYTES)
    """Larger messages are refused, or skipped in a mailbox. Default: 50 MiB."""

    max_text_chars: int | None = field(default=None)
    """Most characters of text the whole file yields. Default: ``None``."""

    def __post_init__(self) -> None:
        """Validate the options."""
        super().__post_init__()
        if not isinstance(self.attachments, bool):
            raise TypeError(
                f"EmailReader: attachments must be a bool; got {self.attachments!r}."
            )
        limit = self.max_message_bytes
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(
                f"EmailReader: max_message_bytes must be an int > 0; got {limit!r}."
            )

    def _iter_members(
        self, budget: _ExtractBudget
    ) -> Generator[dict[str, Any], None, None]:
        """
        Yield the chunks of every message and its attachments.

        Raises
        ------
        ValueError
            If the file holds neither a message nor a mailbox, or a single
            message exceeds a limit.
        """
        coverage = ReadCoverage(unit="part")
        self.coverage = coverage
        self._reported = 0
        ctx = _archive_ctx.get()
        outermost = ctx is None or ctx[0] <= 1
        allowance = self._file_allowance()
        # What the text limit leaves for attached files: the messages' own
        # text is at most the file's size. An archive around keeps its limit.
        self._attached_chars_left = (
            allowance // _MAX_BYTES_PER_CHAR - self.input_path.stat().st_size
            if outermost
            else math.inf
        )
        count = 0
        with open(self.input_path, "rb") as fh:
            mailbox = self._is_mailbox(fh)
            for index, raw in enumerate(self._messages(fh, mailbox)):
                count += 1
                try:
                    message = self._parse(raw)
                except _MessageRefusedError as exc:
                    if not mailbox:
                        raise ValueError(
                            f"EmailReader: {self.file_name}: {exc}."
                        ) from exc
                    coverage.skip(exc.reason)
                    self._report(f"message {index} is skipped", exc)
                    continue
                if mailbox and _is_deleted(message):
                    coverage.skip("deleted")
                    continue
                size, given = len(raw or b""), 0
                if outermost:
                    # This message's own budget; archives nested in its
                    # attachments draw from the same object.
                    limit, budget.described = self._extract_limit(size)
                    given = budget.remaining = min(limit, allowance)
                yield from self._read_message(
                    message,
                    size=size,
                    fields={"message_index": index},
                    folder=f"{index}/" if mailbox else "",
                    budget=budget,
                    contained=outermost,
                )
                if outermost:
                    allowance -= given - budget.remaining
        self._finish_read(count, coverage)

    def _report(self, what: str, why: Exception) -> None:
        """Log what one message lost: as a warning, or past the first ones at debug level."""
        self._reported += 1
        level = logging.WARNING if self._reported <= _MAX_WARNINGS else logging.DEBUG
        logger.log(level, "EmailReader: %s: %s: %s", self.file_name, what, why)

    def _file_allowance(self) -> int:
        """
        Return the bytes the attachments of the whole file may take together.

        The ratio limit of the file's size, without ``max_total_bytes``,
        which bounds each message: many small messages cannot extract more
        than one message of their size could.
        """
        size = self.input_path.stat().st_size
        ratio = self.max_text_chars_per_byte
        if ratio is None:
            return self.max_total_bytes * (size + 1)  # more than all messages may
        return _MAX_BYTES_PER_CHAR * max(math.ceil(ratio * size), _TEXT_RATIO_FLOOR)

    def _is_mailbox(self, fh: Any) -> bool:
        """Return whether the open file is a mailbox; leaves it at its start."""
        if self.input_path.suffix.lower() == ".mbox":
            return True
        first = fh.readline(_MAX_LINE_BYTES)
        following = fh.readline(_MAX_LINE_BYTES)
        fh.seek(0)
        return _begins_message(first, following)

    def _messages(self, fh: Any, mailbox: bool) -> Iterator[bytes | None]:
        """Yield the raw messages of the open file; ``None`` for one past the size limit."""
        if not mailbox:
            size = self.input_path.stat().st_size
            yield fh.read() if size <= self.max_message_bytes else None
            return
        try:
            yield from _split_mailbox(fh, self.max_message_bytes)
        except ValueError as exc:
            raise ValueError(
                f"EmailReader: {self.file_name} is not a mailbox: {exc}."
            ) from exc

    def _parse(self, raw: bytes | None) -> Message:
        """
        Parse one message within the limits.

        Raises
        ------
        _MessageRefusedError
            If the message is too large, has no header, nests too deeply, or
            has too many parts or an oversized ``Content-*`` header.
        """
        if raw is None:
            raise _MessageRefusedError(
                "too-large",
                f"the message exceeds max_message_bytes={self.max_message_bytes:,}",
            )
        if raw.startswith(codecs.BOM_UTF8):
            raw = raw[len(codecs.BOM_UTF8) :]
        policy = _MailPolicy(max_parts=self.max_files)
        try:
            message = message_from_bytes(raw.lstrip(b"\r\n"), policy=policy)
        except _MessageRefusedError:
            raise
        except Exception as exc:  # noqa: BLE001
            # Older Pythons fail on some damaged headers; one message must
            # not end a mailbox.
            raise _MessageRefusedError(
                "malformed", f"the parser fails on it ({type(exc).__name__}: {exc})"
            ) from exc
        if not message.keys():
            raise _MessageRefusedError("malformed", "it holds no e-mail header")
        return message

    def _read_message(
        self,
        message: _Part,
        *,
        size: int,
        fields: dict[str, Any],
        folder: str,
        budget: _ExtractBudget,
        contained: bool,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Yield a message's record, then its forwarded messages and attachments.

        Parameters
        ----------
        message : email.message.Message
            The parsed message.
        size : int
            Bytes of the whole message, for its extraction limit.
        fields : dict
            Metadata of the record: its place in the mailbox and, for a
            forwarded message, where it was found.
        folder : str
            Prefix of its attachments' labels.
        budget : _ExtractBudget
            Bytes its attachments may still take.
        contained : bool
            Whether a limit its attachments exceed ends only this message.
        """
        coverage = self.coverage
        body = "\n\n".join(_body_texts(message))
        enclosed = _Enclosed()
        _collect_enclosed(message, enclosed)
        record = self._record(message, body, enclosed, fields)
        if record is None:
            coverage.empty += 1
        else:
            coverage.read += 1
            yield record
        if enclosed.unnamed:
            coverage.skip("unnamed", enclosed.unnamed)
        origin = {"message_index": fields["message_index"]}
        message_id = _header(message, "Message-ID")[:_MAX_HEADER_CHARS]
        for position, inner in enumerate(enclosed.forwarded, start=1):
            if not inner.keys():
                coverage.skip("malformed")
                continue
            depth = fields.get("forwarded_depth", 0) + 1
            yield from self._read_message(
                inner,
                size=size,
                fields={
                    **origin,
                    "forwarded_depth": depth,
                    "forwarded_in": message_id,
                },
                folder=f"{folder}forwarded_{position}/",
                budget=budget,
                contained=contained,
            )
        if self.attachments and enclosed.files:
            origin["message_id"] = message_id
            chunks = self._read_files(
                enclosed.files,
                index=fields["message_index"],
                size=size,
                folder=folder,
                budget=budget,
                contained=contained,
            )
            for chunk in chunks:
                yield {**origin, **chunk}

    def _record(
        self, message: _Part, body: str, enclosed: _Enclosed, fields: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Return the chunk of one message, or ``None`` when it has no subject or text."""
        subject = _header(message, "Subject")
        text = "\n\n".join(piece for piece in (subject, body) if piece)
        if not text:
            return None
        record: dict[str, Any] = {
            "text": text,
            "section_type": SectionType.TEXT.value,
            "source_type": SourceType.EMAIL.value,
            "source_title": subject or None,
            "source_author": _header(message, "From") or None,
            "source_date": _iso_date(_header(message, "Date")),
            "body_start": len(text) - len(body),
            **fields,
        }
        cut = []
        for key, header in _HEADER_KEYS:
            value = _header(message, header)
            if len(value) > _MAX_HEADER_CHARS:
                value = value[:_MAX_HEADER_CHARS]
                cut.append(key)
            if value:
                record[key] = value.split() if key == "references" else value
        if cut:
            record["headers_cut"] = cut
        if enclosed.files:
            record["attachments"] = [name for name, _part in enclosed.files]
        if enclosed.page_parts:
            record["page_parts"] = enclosed.page_parts
        if enclosed.defects:
            record["mime_defects"] = sorted(enclosed.defects)
        return record

    def _read_files(
        self,
        files: list[tuple[str, _Part]],
        *,
        index: int,
        size: int,
        folder: str,
        budget: _ExtractBudget,
        contained: bool,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Yield the chunks of the attached *files* through their own readers.

        Raises
        ------
        ArchiveBudgetError, ArchiveNestingError
            If a file exceeds a limit and *contained* is ``False``;
            otherwise it and the files after it are skipped and counted.
        """
        coverage = self.coverage
        supported = set(self.supported_types())
        limit, described = self._extract_limit(size)
        tmp_dir = Path(tempfile.mkdtemp(prefix="skplt_eml_")).resolve()
        unread: list[_Selected] = []
        try:
            seen: dict[str, int] = {}
            for name, part in files:
                copy = seen[name.casefold()] = seen.get(name.casefold(), 0) + 1
                # Two files of one name are two files: a later one goes into
                # a numbered folder.
                member = f"{folder}{copy}/{name}" if copy > 1 else f"{folder}{name}"
                placed = self._member_target(
                    member, tmp_dir, supported, coverage, self.file_name
                )
                if placed is not None:
                    unread.append((member, 0, *placed, part))
            extracted, stopped = self._extract_selected(
                unread,
                open_source=lambda part: io.BytesIO(_payload(part)),
                damaged=(),
                own_limit=limit,
                own_described=described,
                budget=budget,
                coverage=coverage,
            )
            unread = [chosen for chosen in unread if chosen[0] in extracted]
            while unread:
                member, _size, target, ext, _part = unread[0]
                for chunk in self._read_member(target, member, ext, tmp_dir, coverage):
                    self._attached_chars_left -= len(chunk["text"])
                    if self._attached_chars_left < 0:
                        raise ArchiveBudgetError(
                            "EmailReader: the attached files yield more text than"
                            f" max_text_chars_per_byte={self.max_text_chars_per_byte}"
                            " allows."
                        )
                    yield chunk
                del unread[0]
            if stopped is not None:
                raise stopped
        except (ArchiveBudgetError, ArchiveNestingError) as exc:
            if not contained:
                raise
            # What the refused file took is not known: this message is done.
            budget.remaining = 0
            if unread:
                nested = isinstance(exc, ArchiveNestingError)
                coverage.skip("too-deep" if nested else "over-budget", len(unread))
            self._report(f"attachments of message {index} are not read", exc)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
