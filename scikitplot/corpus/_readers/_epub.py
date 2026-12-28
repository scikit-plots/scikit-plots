# scikitplot/corpus/_readers/_epub.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Reader for EPUB books (``.epub``).

An EPUB is a ZIP archive with a map: ``META-INF/container.xml`` names the
package file, and the package file lists the parts of the book (its
``manifest``) and their reading order (its ``spine``). :class:`EPUBReader`
follows that map, reads each part through the same path
:class:`~scikitplot.corpus._readers.HTMLReader` uses, and says which parts
of the reading order gave no text.
"""

from __future__ import annotations

import io
import logging
import math
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generator, NamedTuple
from urllib.parse import unquote
from xml.parsers.expat import ExpatError

from .._archive_handler import zip_members
from .._base import _TEXT_RATIO_FLOOR, ReadCoverage
from .._schema import SectionType, SourceType
from ._html import (
    _BODY_TAGS,
    _HEADING_TAGS,
    HTMLPageOptions,
    _html_chunks,
    _load_beautifulsoup,
    _outermost,
    page_codec,
)
from ._tar import _codec_errors
from ._xml_safety import parse_stdlib_secure
from ._zip import ArchiveBudgetError, ZipReader

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ._zip import _ExtractBudget

logger = logging.getLogger(__name__)

__all__ = ["EPUBReader"]

_CONTAINER = "META-INF/container.xml"
_ENCRYPTION = "META-INF/encryption.xml"
_PACKAGE_TYPE = "application/oebps-package+xml"
_NCX_TYPE = "application/x-dtbncx+xml"
#: Media types of a part that is a page of text: EPUB 3, EPUB 2 and the
#: Open eBook format before it.
_PAGE_TYPES = frozenset(
    {
        "application/xhtml+xml",
        "text/html",
        "application/x-dtbook+xml",
        "text/x-oeb1-document",
    }
)
_PAGE_SUFFIXES = (".xhtml", ".html", ".htm")
#: What a page gives by default. Unlike a web page's, the ``title`` of a
#: part is not read: no reading program shows it, and it is often the name
#: of the book, once for each part.
_READ_TAGS = [*_HEADING_TAGS, *_BODY_TAGS]
#: ``epub:type`` words of a single note, and of a list of notes.
_NOTE = frozenset({"footnote", "endnote", "rearnote"})
_NOTES = frozenset({"footnotes", "endnotes", "rearnotes"})

#: Characters that ``max_text_chars_per_byte`` allows for each sign of markup
#: (``<``, ``=``, ``&``). A parsed tag takes hundreds of times the memory of
#: its bytes, so the limit on bytes alone does not bound it.
_CHARS_PER_MARK = 24
#: Most characters kept of a title or an author, and most levels of a
#: heading path; every piece of a chapter repeats them.
_MAX_LABEL_CHARS = 1_000
_MAX_LEVELS = 32
#: Most parts one message names.
_MAX_NAMED = 10

_REMOTE_RE = re.compile(r"[a-z][a-z0-9+.-]*://|data:|//", re.IGNORECASE)
_XML_ENCODING_RE = re.compile(
    rb"""\A\s*<\?xml[^>]*?\sencoding\s*=\s*["']([A-Za-z0-9._-]+)["']"""
)


_XML_DECLARATION_RE = re.compile(r"\A\s*<\?xml[^>]*>")


class _LeftOutError(Exception):
    """A part that is not read; ``args[0]`` is the reason ``coverage`` counts."""


class _Place(NamedTuple):
    """One place of the reading order: a part, or the reason it is not read."""

    name: str
    linear: bool
    reason: str | None


class _Chapter(NamedTuple):
    """The chapter a piece belongs to: its titles from the top down, and their origin."""

    path: tuple[str, ...]
    level: int
    source: str


def _local(name: str) -> str:
    """Return an XML *name* without its namespace, in lower case."""
    return name.rsplit("}", 1)[-1].lower()


def _named(root: Any, name: str) -> Iterator[Any]:
    """Yield the elements below *root* with the local *name*, in document order."""
    return (element for element in root.iter() if _local(element.tag) == name)


def _first(root: Any, name: str) -> Any:
    """Return the first element with the local *name*, or an empty sequence.

    A map has one manifest, one spine and so on. Taking only the first keeps
    a file that nests thousands of them from being read once for each.
    """
    return next(_named(root, name), ())


def _attributes(element: Any) -> dict[str, str]:
    """Return an XML element's attributes by local name."""
    return {_local(key): value for key, value in element.attrib.items()}


def _label(text: str | None) -> str:
    """Return *text* on one line, cut to :data:`_MAX_LABEL_CHARS`."""
    # Cut before it is split too: the text can be as long as the file.
    words = (text or "").lstrip()[: 4 * _MAX_LABEL_CHARS].split()
    return " ".join(words)[:_MAX_LABEL_CHARS]


def _words(text: Any) -> list[str]:
    """Return the first :data:`_MAX_LEVELS` words of an attribute, in lower case."""
    return str(text or "").lower().split(None, _MAX_LEVELS)[:_MAX_LEVELS]


def _types(tag: Any) -> list[str]:
    """Return what a page says an element is: ``epub:type``, or a ``doc-`` role."""
    roles = [w[len("doc-") :] for w in _words(tag.get("role")) if w.startswith("doc-")]
    return _words(tag.get("epub:type")) + roles


def _anchors(tag: Any) -> list[str]:
    """Return the names a link can point to an element by."""
    names = (tag.get("id"), tag.get("name") if tag.name == "a" else None)
    return [name for name in names if name]


def _list_names(parts: Iterable[str]) -> str:
    """Return the first :data:`_MAX_NAMED` of *parts* for a message, and how many follow."""
    names = [repr(part[:200]) for part in parts]
    more = len(names) - _MAX_NAMED
    return ", ".join(names[:_MAX_NAMED]) + (f" and {more} more" if more > 0 else "")


class _Files:
    """
    The files of one book, read into memory within the archive's limits.

    Nothing is written to disk, and a name is only looked up among the names
    in the archive, so no path can lead out of the book.
    """

    def __init__(
        self, reader: EPUBReader, archive: zipfile.ZipFile, budget: _ExtractBudget
    ) -> None:
        self._reader = reader
        self._archive = archive
        self._budget = budget
        size = reader.input_path.stat().st_size
        self._limit, self._described = reader._extract_limit(size)
        ratio = reader.max_text_chars_per_byte
        self._most_marks = (
            math.inf
            if ratio is None
            else max(math.ceil(ratio * size), _TEXT_RATIO_FLOOR) // _CHARS_PER_MARK
        )
        self._used = 0
        self._marks = 0
        # Two files of one name: the last one counts, as for ZipReader.
        self.infos = {i.filename: i for i in archive.infolist() if not i.is_dir()}
        if len(self.infos) > reader.max_files:
            raise ValueError(
                f"EPUBReader: {reader.file_name} holds {len(self.infos):,} files,"
                f" more than max_files={reader.max_files:,}."
            )

    def find(self, folder: str, href: str) -> tuple[str, str]:
        """
        Return the file and the fragment that *href* names, seen from *folder*.

        An ``href`` is a URL, so ``%20`` is a space; a name that holds a
        percent sign as it is written is found too.

        Raises
        ------
        _LeftOutError
            ``"remote"``, ``"unsafe-path"`` (it leads out of the book) or
            ``"missing"``.
        """
        written, _, fragment = href.strip().partition("#")
        if _REMOTE_RE.match(written):
            raise _LeftOutError("remote")
        for path in (unquote(written), written):
            name = posixpath.normpath(posixpath.join(folder, path)).lstrip("/")
            if name == ".." or name.startswith("../"):
                raise _LeftOutError("unsafe-path")
            if name in self.infos:
                return name, unquote(fragment)
        raise _LeftOutError("missing")

    def read(self, name: str) -> bytes:
        """
        Return the bytes of a file of markup.

        Raises
        ------
        ArchiveBudgetError
            If the extraction limit is reached, by bytes or by markup.
        ValueError
            If the file is damaged or has a password.
        """
        reader = self._reader
        allowed, described = reader._allowance(
            self._limit, self._described, self._used, self._budget
        )
        content = io.BytesIO()
        try:
            with self._archive.open(self.infos[name]) as source:
                size = reader._copy_into(source, content, allowed, described, name)
        except (zipfile.BadZipFile, *_codec_errors()) as exc:
            raise ValueError(
                f"EPUBReader: {reader.file_name} is damaged: its part {name!r}"
                f" cannot be unpacked ({exc})."
            ) from exc
        except RuntimeError as exc:  # a password, or a compression EPUB forbids
            raise ValueError(
                f"EPUBReader: {reader.file_name}: its part {name!r} cannot be"
                f" opened ({exc})."
            ) from exc
        self._used += size
        self._budget.remaining -= size
        raw = content.getvalue()
        self._marks += sum(map(raw.count, (b"<", b"=", b"&")))
        if self._marks > self._most_marks:
            raise ArchiveBudgetError(
                f"EPUBReader: {reader.file_name} holds more than"
                f" {self._most_marks:,} signs of markup, one for"
                f" {_CHARS_PER_MARK} characters that max_text_chars_per_byte="
                f"{reader.max_text_chars_per_byte} allows; pass a larger"
                " max_text_chars_per_byte (or None) for a book that is mostly"
                " markup."
            )
        return raw

    def xml(self, name: str) -> Any:
        """Return the root of an XML file; ``ValueError`` when it cannot be parsed."""
        raw = self.read(name)
        try:
            return parse_stdlib_secure(raw)
        except (ExpatError, LookupError, ValueError) as exc:
            raise ValueError(
                f"EPUBReader: {self._reader.file_name}: {name!r} is not readable"
                f" XML ({exc})."
            ) from exc

    def page(self, name: str) -> tuple[str, str]:
        """Return the text of an (X)HTML file and the codec it was decoded with."""
        raw = self.read(name)
        stated = _XML_ENCODING_RE.match(raw[:1024])
        codec = page_codec(raw, declared=stated and stated.group(1).decode("ascii"))
        text = raw.decode(codec, errors="replace").replace("\r\n", "\n")
        # Without its declaration, or BeautifulSoup advises another parser.
        return _XML_DECLARATION_RE.sub("", text.lstrip("\ufeff"), count=1), codec


class _Page:
    """
    What the elements of one part mean, gathered in one walk over its tree.

    Given to :func:`_html_chunks` twice: :meth:`parse` as the factory of the
    tree, :meth:`describe` for each element that is read. Both see each node
    a fixed number of times, however deep it is nested.

    Parameters
    ----------
    soup : type
        ``bs4.BeautifulSoup``.
    entries : list of tuple of (str, _Chapter)
        The table of contents' entries for this part: fragment and chapter.
    before : _Chapter or None
        The chapter that goes on until the first entry.
    types : tuple of str
        What the book says the whole part is.
    """

    def __init__(
        self,
        soup: Any,
        entries: list[tuple[str, _Chapter]],
        before: _Chapter | None,
        types: tuple[str, ...],
    ) -> None:
        from bs4.element import PreformattedString  # noqa: PLC0415

        self._soup = soup
        self._entries = entries
        self._not_text = PreformattedString  # comments, declarations
        self._waiting: dict[str, _Chapter] = {}
        # id of a tag: its own and its ancestors' types, where they are more
        # than the part's
        self._known: dict[int, tuple[str, ...]] = {}
        self._part_types = types
        self._walk: Iterator[Any] = iter(())
        self.chapter = before
        self.left_out = False

    def parse(self, html: str, parser: str) -> Any:
        """Return the tree of *html*, and find where the chapters begin in it."""
        tree = self._soup(html, parser)
        anchors = {fragment for fragment, _ in self._entries if fragment}
        if anchors:
            anchors &= {a for tag in tree.find_all(True) for a in _anchors(tag)}
        for fragment, chapter in self._entries:
            if fragment in anchors:
                self._waiting[fragment] = chapter
            else:  # the part itself, or an anchor it does not have
                self.chapter = chapter
        if not self._entries:
            self.chapter = self._first_heading(tree) or self.chapter
        # Begins at the first step, when _html_chunks has dropped the scripts.
        self._walk = iter(tree.descendants)
        return tree

    @staticmethod
    def _first_heading(tree: Any) -> _Chapter | None:
        """Return the first heading with text as a chapter."""
        for tag in _outermost(tree, frozenset(_HEADING_TAGS)):
            text = _label(tag.get_text(" "))
            if text:
                return _Chapter((text,), int(tag.name[1]), "heading")
        return None

    def _see(self, node: Any, inside: bool) -> None:
        """Take in one node: a chapter's anchor, a type, or text that is left out."""
        if getattr(node, "name", None) is None:
            if not (inside or self.left_out or isinstance(node, self._not_text)):
                self.left_out = node.parent.name != "title" and bool(node.strip())
            return
        for anchor in _anchors(node):
            if anchor in self._waiting:
                self.chapter = self._waiting.pop(anchor)
        known = self._known.get(id(node.parent), self._part_types)
        new = [word for word in _types(node) if word not in known]
        if new:
            known = (*known, *new)[:_MAX_LEVELS]
        if known != self._part_types:  # most tags say nothing: keep no entry
            self._known[id(node)] = known

    def describe(self, element: Any) -> dict[str, Any]:
        """Return the chapter and the types of an element that is read."""
        for node in self._walk:
            if node is element:
                break
            self._see(node, inside=False)
        self._see(element, inside=True)
        for node in element.descendants:
            next(self._walk)
            self._see(node, inside=True)
        types = self._known.get(id(element), self._part_types)
        found: dict[str, Any] = {"epub_types": list(types)}
        heading = element.name in _HEADING_TAGS
        if _NOTE.intersection(types) or (_NOTES.intersection(types) and not heading):
            found["section_type"] = SectionType.FOOTNOTE.value
        if self.chapter is not None:
            found["heading"] = self.chapter.path[-1]
            found["heading_level"] = self.chapter.level
            found["heading_path"] = list(self.chapter.path)
            found["heading_source"] = self.chapter.source
        return found

    def finish(self) -> None:
        """Take in what follows the last element that was read."""
        for node in self._walk:
            self._see(node, inside=False)


class _Book:
    """The map of one book: its package file, read once."""

    def __init__(self, files: _Files, soup: Any, label: str) -> None:
        self._files = files
        self._soup = soup
        self._label = label
        package = self._package()
        self._folder = posixpath.dirname(package)
        self._root = files.xml(package)
        self._items: dict[str, dict[str, str]] = {}
        for item in _first(self._root, "manifest"):
            if _local(item.tag) == "item":
                fields = _attributes(item)
                self._items.setdefault(fields.get("id", ""), fields)
        # The page of each manifest entry, or the reason there is none. Kept,
        # as a spine may name one entry, or one chain of them, many times.
        self._pages: dict[str, tuple[str, str | None]] = {}
        self.places = list(self._places())
        if not self.places:
            raise ValueError(
                f"EPUBReader: {label} names no reading order: {package!r} has no"
                " spine with parts."
            )
        self._refuse_locked()
        self.chapters: dict[str, list[tuple[str, _Chapter]]] = {}
        self.types: dict[str, tuple[str, ...]] = {}
        self._read_contents()

    def _package(self) -> str:
        """Return the name of the package file."""
        files = self._files
        if _CONTAINER not in files.infos:
            found = [name for name in files.infos if name.lower().endswith(".opf")]
            if len(found) == 1:  # the only one it can be
                return found[0]
            raise ValueError(
                f"EPUBReader: {self._label} is not an EPUB book: it has no"
                f" {_CONTAINER}, which names its package file."
            )
        roots = [_attributes(e) for e in _named(files.xml(_CONTAINER), "rootfile")]
        roots.sort(key=lambda fields: fields.get("media-type") != _PACKAGE_TYPE)
        path = roots[0].get("full-path", "") if roots else ""
        try:
            return files.find("", path)[0]
        except _LeftOutError:
            raise ValueError(
                f"EPUBReader: {self._label}: {_CONTAINER} names the package file"
                f" {path[:200]!r}, which is not in the book."
            ) from None

    def _places(self) -> Iterator[_Place]:
        """Yield the places of the spine, in reading order."""
        for itemref in _first(self._root, "spine"):
            if _local(itemref.tag) != "itemref":
                continue
            fields = _attributes(itemref)
            linear = fields.get("linear", "yes").strip().lower() != "no"
            idref = fields.get("idref", "")
            name, reason = self._page_of(idref)
            if reason:
                shown = self._items.get(idref, {}).get("href") or idref
                name = unquote(shown[: 4 * _MAX_LABEL_CHARS])
            yield _Place(name, linear, reason)

    def _page_of(self, idref: str) -> tuple[str, str | None]:
        """
        Return the page a spine entry stands for, or ``""`` and the reason for none.

        A part that is not a page, such as a picture, gives way to the
        ``fallback`` the manifest names for it, and that one to its own.
        """
        pages, passed, at = self._pages, [], idref
        while at not in pages:
            item = self._items.get(at)
            if item is None:
                pages[at] = "", "missing"
                break
            try:
                name, _ = self._files.find(self._folder, item.get("href", ""))
            except _LeftOutError as exc:
                pages[at] = "", exc.args[0]
                break
            kind = item.get("media-type", "").strip().lower()
            if kind in _PAGE_TYPES or name.lower().endswith(_PAGE_SUFFIXES):
                pages[at] = name, None
                break
            pages[at] = "", "unsupported"  # stands when the chain is a circle
            passed.append(at)
            at = item.get("fallback", "")
        if pages[at][0]:
            pages.update(dict.fromkeys(passed, pages[at]))
        return pages[idref]

    def _refuse_locked(self) -> None:
        """
        Refuse a book of which a part in the reading order is encrypted.

        The list of encrypted files alone says nothing: it is also there
        when only the fonts are changed, which many shops and tools do.
        """
        if _ENCRYPTION not in self._files.infos:
            return
        locked = {
            self._look_up("", _attributes(reference).get("uri", ""))[0]
            for reference in _named(self._files.xml(_ENCRYPTION), "cipherreference")
        }
        parts = {place.name for place in self.places if place.reason is None}
        if parts & locked:
            raise ValueError(
                f"EPUBReader: {self._label} is locked: {len(parts & locked)} of the"
                f" {len(parts)} parts in its reading order are encrypted (DRM), so"
                " it is not read."
            )

    def fields(self) -> dict[str, str]:
        """Return the book's title and author, those that it states."""
        refined: dict[tuple[str, str], str] = {}
        titles, authors = [], []
        metadata = next(_named(self._root, "metadata"), None)
        # Open eBook files put the fields one level deeper, so: all below.
        for element in () if metadata is None else metadata.iter():
            fields, text = _attributes(element), _label(element.text)
            kind = _local(element.tag)
            if kind == "meta" and "refines" in fields:
                key = (fields["refines"].lstrip("#"), fields.get("property", ""))
                refined.setdefault(key, text)
            elif kind == "title" and text:
                titles.append((text, fields.get("id", "")))
            elif kind == "creator" and text:
                authors.append((text, fields.get("id", ""), fields.get("role")))
        main = [t for t, key in titles if refined.get((key, "title-type")) == "main"]
        # A creator can be a translator or an artist, when a role says so.
        writers = [
            name
            for name, key, role in authors
            if (role or refined.get((key, "role")) or "aut") == "aut"
        ]
        names = writers or [name for name, _, _ in authors]
        found = {
            "source_title": (main or [t for t, _ in titles] or [""])[0],
            "source_author": _label("; ".join(names)),
        }
        return {key: value for key, value in found.items() if value}

    @property
    def fixed_layout(self) -> bool:
        """Whether the book says that its pages have a fixed layout."""
        return any(
            _attributes(meta).get("property") == "rendition:layout"
            and _label(meta.text) == "pre-paginated"
            for meta in _named(self._root, "meta")
        )

    def _read_contents(self) -> None:
        """Fill :attr:`chapters` and :attr:`types` from the table of contents."""
        for reference in _first(self._root, "guide"):
            fields = _attributes(reference)
            self._mark(self._folder, fields.get("href", ""), fields.get("type", ""))
        listed = [
            (self._read_nav, item)
            for item in self._items.values()
            if "nav" in item.get("properties", "").split()
        ] + [
            (self._read_ncx, item)
            for item in self._items.values()
            if item.get("media-type", "").strip().lower() == _NCX_TYPE
        ]
        for read, item in listed:
            try:
                name, _ = self._files.find(self._folder, item.get("href", ""))
                read(name)
            except ArchiveBudgetError:
                raise
            except (_LeftOutError, ValueError) as exc:
                logger.warning(
                    "EPUBReader: %s: its table of contents %r is not used: %s",
                    self._label,
                    item.get("href", "")[:200],
                    exc,
                )
            if self.chapters:
                return

    def _look_up(self, folder: str, href: str) -> tuple[str, str]:
        """Return the file and the fragment of a link; empty when it leads nowhere."""
        try:
            return self._files.find(folder, href)
        except _LeftOutError:
            return "", ""

    def _mark(self, folder: str, href: str, words: str) -> None:
        """Record what the book says a whole part is; a place inside one is not."""
        name, fragment = self._look_up(folder, href)
        if name and not fragment:
            types = dict.fromkeys((*self.types.get(name, ()), *_words(words)))
            self.types[name] = tuple(types)[:_MAX_LEVELS]

    def _enter(self, folder: str, href: str, path: tuple[str, ...]) -> None:
        """Record one entry of the table of contents."""
        name, fragment = self._look_up(folder, href)
        if name:
            chapter = _Chapter(path, len(path), "contents")
            self.chapters.setdefault(name, []).append((fragment, chapter))

    def _read_nav(self, name: str) -> None:
        """Read the navigation page of an EPUB 3 book."""
        folder = posixpath.dirname(name)
        tree = self._soup(self._files.page(name)[0], "html.parser")
        lists: dict[str, Any] = {}  # the first of each kind
        for nav in tree.find_all("nav"):
            for kind in _types(nav):
                lists.setdefault(kind, nav)
        if "landmarks" in lists:
            for link in lists["landmarks"].find_all("a", href=True):
                self._mark(folder, link["href"], " ".join(_types(link)))
        if "toc" in lists:
            self._walk_nav(lists["toc"], folder)

    def _walk_nav(self, nav: Any, folder: str) -> None:
        """Take the nested lists of *nav*, without recursion."""
        # A frame: the nodes left, the titles above, and the title of this
        # item (a list of one, shared with the elements inside the item).
        # Outside an item there is none: the list's own heading is no title.
        stack: list[tuple[Any, tuple[str, ...], list[str] | None]] = [
            (iter(nav.children), (), None)
        ]
        while stack:
            nodes, above, title = stack[-1]
            node = next(nodes, None)
            if node is None:
                stack.pop()
                continue
            kind = getattr(node, "name", None)
            if kind in ("a", "span"):
                text = _label(node.get_text(" "))
                if text and title is not None:
                    title[:] = [text]
                    if node.get("href"):
                        self._enter(folder, node["href"], (*above, text)[:_MAX_LEVELS])
            elif kind == "li":
                path = (*above, *(title or ()))[:_MAX_LEVELS]
                stack.append((iter(node.children), path, []))
            elif kind is not None:
                stack.append((iter(node.children), above, title))

    def _read_ncx(self, name: str) -> None:
        """Read the table of contents of an EPUB 2 book."""
        folder = posixpath.dirname(name)
        start = next(_named(self._files.xml(name), "navmap"), None)
        stack = [] if start is None else [(iter(start), ())]
        while stack:
            points, above = stack[-1]
            point = next(points, None)
            if point is None:
                stack.pop()
            elif _local(point.tag) == "navpoint":
                text = href = ""
                for child in point:
                    kind = _local(child.tag)
                    if kind == "navlabel" and not text:
                        text = _label("".join(child.itertext()))
                    elif kind == "content":
                        href = _attributes(child).get("src", "")
                path = (*above, text)[:_MAX_LEVELS] if text else above
                if text and href:
                    self._enter(folder, href, path)
                stack.append((iter(point), path))


@dataclass
class EPUBReader(HTMLPageOptions, ZipReader):
    r"""
    Read an EPUB book (``.epub``), chapter by chapter in its reading order.

    Every heading, paragraph, list item and table cell is one piece, as
    :class:`~scikitplot.corpus._readers.HTMLReader` cuts a page, and each
    piece carries the book's title and author and the title of its chapter.
    EPUB 2 and 3 are read; the chapters come from the book's own map, never
    from the names of the files in it.

    Parameters
    ----------
    input_path : pathlib.Path
        The ``.epub`` file.
    extract_tags : list of str or None, optional
        HTML elements to read. Default: ``None``: the headings and ``p``,
        ``li``, ``td``, ``blockquote``, ``pre`` and ``code``.
    max_files : int, optional
        Most files the book may hold. Default: 10 000.

    Attributes
    ----------
    file_types : list of str
        Class variable. ``[".epub"]``.
    coverage : ReadCoverage
        After a read: the parts of the reading order that were read, gave no
        text (``empty``) or were skipped: ``"missing"`` (the book names it
        and does not hold it), ``"unsafe-path"`` (its path leads out of the
        book), ``"remote"``, ``"unsupported"`` (not a page, such as a
        picture), ``"duplicate"`` (named twice; read once, at its first
        place) or ``"over-budget"``.
    part_problems : dict of str to str
        After a read: which parts are not whole in the result, and why: the
        reasons above without ``"duplicate"``, for a part named as the book
        names it, and ``"text-left-out"`` for a part (named as
        ``epub_part``) with text outside the elements that are read.

    Raises
    ------
    ImportError
        If ``beautifulsoup4`` is not installed.
    ValueError
        If the file is not an EPUB book, is damaged, is locked (a part of
        its reading order is encrypted), or exceeds a limit.

    See Also
    --------
    scikitplot.corpus._readers.ZipReader : The limits: ``max_total_bytes``,
        ``max_depth`` and the text limits.
    scikitplot.corpus._readers.HTMLReader : Reads one page.
    scikitplot.corpus._readers.CHMReader : Reads a compiled help file, the
        older format of electronic books.

    Notes
    -----
    **User note.** The metadata of a piece holds ``epub_part`` (the name of
    the part in the book), ``spine_index`` (its place in the reading order,
    from 0), ``linear`` (``False`` for a part beside the main text, such as
    notes or answers; it is read where it stands) and ``epub_types``: what
    the book says the piece is, such as ``["cover"]``, ``["toc"]``,
    ``["index"]`` or ``["bodymatter", "chapter"]``. Nothing is left out for
    its type; filter by it. A footnote has the section type ``footnote``
    when the book marks it as one.

    **Chapter titles.** ``heading`` is the title, ``heading_path`` the
    titles from the top down (``["Part I", "Chapter 3"]``) and
    ``heading_source`` where they come from: ``"contents"``, the last entry
    of the table of contents at or before the piece in its part;
    ``"heading"``, the first heading of a part the contents do not name; or
    ``"before"``, the chapter that goes on from the part before.

    **What is not read.** Pictures (a book of pictures gives "0 read, 40
    empty of 40 part(s)" and a warning), the readings set above characters
    (ruby), and text that stands outside the elements above, such as
    directly in a ``div``. Some books are written that way and lose most of
    their text: ``part_problems`` names those parts, and ``extract_tags``
    can name other elements. A book with locked chapters is refused; one
    with only changed fonts is read.

    **Options without effect.** ``reader_kwargs``, ``skip_unsupported`` and
    ``infer_source_type`` belong to archives of other files.

    **Developer note.** The files are read in memory and never written to
    disk. ``max_text_chars_per_byte`` also bounds the number of tags, since
    a parsed tag takes far more memory than its bytes.

    Examples
    --------
    >>> import tempfile, zipfile
    >>> from pathlib import Path
    >>> import scikitplot.corpus._readers
    >>> from scikitplot.corpus._base import DocumentReader
    >>> path = Path(tempfile.mkdtemp()) / "book.epub"
    >>> with zipfile.ZipFile(path, "w") as book:
    ...     book.writestr(
    ...         "META-INF/container.xml",
    ...         "<container><rootfiles><rootfile full-path='book.opf'/>"
    ...         "</rootfiles></container>",
    ...     )
    ...     book.writestr(
    ...         "book.opf",
    ...         "<package><manifest><item id='c1' href='one.xhtml'/></manifest>"
    ...         "<spine><itemref idref='c1'/></spine></package>",
    ...     )
    ...     book.writestr(
    ...         "one.xhtml", "<h1>Prices</h1><p>They rose by 3 percent in May.</p>"
    ...     )
    >>> reader = DocumentReader.create(path)  # doctest: +SKIP
    >>> (doc,) = reader.get_documents()  # doctest: +SKIP
    >>> doc.text, doc.metadata["heading"]  # doctest: +SKIP
    ('They rose by 3 percent in May.', 'Prices')
    >>> reader.coverage.summary()  # doctest: +SKIP
    '1 read, 0 empty of 1 part(s)'
    """

    file_types: ClassVar[list[str] | None] = [".epub"]

    part_problems: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    """Parts that are not whole in the result, and why. Set by a read."""

    def _iter_members(
        self, budget: _ExtractBudget
    ) -> Generator[dict[str, Any], None, None]:
        """
        Yield the pieces of every part, in the reading order.

        Raises
        ------
        ImportError
            If ``beautifulsoup4`` is not installed.
        ValueError
            If the file is not a readable book.
        ArchiveBudgetError
            If the book exceeds the extraction limit.
        """
        coverage = self.coverage = ReadCoverage(unit="part")
        self.part_problems = {}
        soup = _load_beautifulsoup("EPUBReader")
        with open(self.input_path, "rb") as file:
            try:
                archive = zipfile.ZipFile(file)
            # OSError and ValueError: a negative place, on older Pythons.
            except (zipfile.BadZipFile, RuntimeError, OSError, ValueError) as exc:
                raise ValueError(
                    f"EPUBReader: {self.file_name} is not an EPUB book, or it is"
                    f" damaged: it cannot be opened as a ZIP archive ({exc})."
                ) from exc
            zip_members(archive, self.input_path, "EPUBReader")
            files = _Files(self, archive, budget)
            book = _Book(files, soup, self.file_name)
            self._tell_unreadable(book)
            yield from self._read_parts(files, book, soup)
        lost = [n for n, why in self.part_problems.items() if why == "text-left-out"]
        if lost:
            logger.warning(
                "EPUBReader: %s: %d part(s) hold text outside the elements that are"
                " read, which is left out: %s. extract_tags can name other elements.",
                self.file_name,
                len(lost),
                _list_names(lost),
            )
        if getattr(self, "_warn_coverage", True) and coverage.is_poor(
            self.coverage_warn_share
        ):
            logger.warning(
                "EPUBReader: %s: %d of its %d parts have text (%s)%s.",
                self.file_name,
                coverage.read,
                coverage.total,
                coverage.summary(),
                (
                    "; its layout is fixed, so its pages may be pictures"
                    if book.fixed_layout
                    else ""
                ),
            )
        logger.info("EPUBReader: finished %s: %s", self.file_name, coverage.summary())

    def _tell_unreadable(self, book: _Book) -> None:
        """Record the parts of the reading order that cannot be read, and warn once."""
        problems = self.part_problems
        problems.update(
            (place.name, place.reason) for place in book.places if place.reason
        )
        if not problems:
            return
        reasons = [
            f"{_list_names(n for n, why in problems.items() if why == reason)} ({reason})"
            for reason in dict.fromkeys(problems.values())
        ]
        logger.warning(
            "EPUBReader: %s: %d of the %d parts of its reading order cannot be read: %s.",
            self.file_name,
            sum(place.reason is not None for place in book.places),
            len(book.places),
            ", ".join(reasons),
        )

    def _read_parts(
        self, files: _Files, book: _Book, soup: Any
    ) -> Generator[dict[str, Any], None, None]:
        """Yield the pieces of the parts of *book* and count the parts."""
        coverage = self.coverage
        given = self.source_provenance
        fields: dict[str, Any] = {"source_type": SourceType.BOOK.value, **book.fields()}
        # What the caller states about the source stands.
        fields = {k: v for k, v in fields.items() if given.get(k) is None}
        done: set[str] = set()
        before: _Chapter | None = None
        for index, place in enumerate(book.places):
            if place.reason or place.name in done:
                coverage.skip(place.reason or "duplicate")
                continue
            done.add(place.name)
            try:
                text, codec = files.page(place.name)
            except ArchiveBudgetError:
                coverage.skip("over-budget", len(book.places) - index)
                raise
            page = _Page(
                soup,
                book.chapters.get(place.name, []),
                before if place.linear else None,
                book.types.get(place.name, ()),
            )
            n_chunks = 0
            for chunk in _html_chunks(
                text, self.extract_tags or _READ_TAGS, page.parse, page.describe
            ):
                chunk.pop("source_type")
                chunk.update(
                    fields,
                    encoding=codec,
                    epub_part=place.name,
                    spine_index=index,
                    linear=place.linear,
                    input_path=f"{self.file_name}/{place.name}",
                )
                n_chunks += 1
                yield chunk
            page.finish()
            if page.left_out and self.extract_tags is None:
                self.part_problems[place.name] = "text-left-out"
            if n_chunks:
                coverage.read += 1
            else:
                coverage.empty += 1
            if place.linear and page.chapter is not None:
                before = page.chapter._replace(source="before")
