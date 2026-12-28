# scikitplot/corpus/_readers/_html.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The HTML page family: one parsing path, one encoding rule, one set of options.

Four readers turn HTML pages into chunks, and differ only in where the
pages come from:

=====================================================  ======================
Reader                                                 Pages from
=====================================================  ======================
:class:`HTMLReader`                                    a local file
:class:`~scikitplot.corpus._readers.WebReader`         an ``http(s)`` URL
:class:`~scikitplot.corpus._readers.MHTMLReader`       a saved page's MIME parts
:class:`~scikitplot.corpus._readers.CHMReader`         a compiled help file
=====================================================  ======================

Each derives from :class:`HTMLPageOptions`, which owns and validates
``extract_tags``, and parses with :func:`_html_chunks`. The two containers
decode each page with :func:`page_codec`; :class:`HTMLReader` decodes with
the :class:`~scikitplot.corpus._readers.TextReader` policy, which adds an
explicit codec, a list of codecs or a callable, and reaches the same codec
as :func:`page_codec` for the default.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Generator, Optional  # noqa: F401

from .._schema import SectionType, SourceType
from ._text import TextReader, _bom_encoding, _decodes, _is_charset, _is_codec

logger = logging.getLogger(__name__)

__all__ = ["HTMLReader"]

# HTML tags whose text content maps to section types
_HEADING_TAGS: tuple[str, ...] = ("h1", "h2", "h3", "h4", "h5", "h6")
_TITLE_TAGS: tuple[str, ...] = ("title",)
_BODY_TAGS: tuple[str, ...] = ("p", "li", "td", "blockquote", "pre", "code")


def _section_type_for_tag(tag_name: str) -> str:
    """
    Map an HTML tag name to a :class:`~scikitplot.corpus._schema.SectionType` value.

    Parameters
    ----------
    tag_name : str
        Lowercase HTML tag name.

    Returns
    -------
    str
        ``SectionType`` string value.
    """
    if tag_name in _TITLE_TAGS or tag_name == "h1":
        return SectionType.TITLE.value
    if tag_name in _HEADING_TAGS:
        return SectionType.HEADER.value
    return SectionType.TEXT.value


def _load_beautifulsoup(reader: str) -> Any:
    """
    Return ``bs4.BeautifulSoup``, or raise an ``ImportError`` naming *reader*.

    Parameters
    ----------
    reader : str
        Class name used in the error message.

    Returns
    -------
    type
        The ``BeautifulSoup`` class.

    Raises
    ------
    ImportError
        If ``beautifulsoup4`` is not installed.
    """
    try:
        from bs4 import BeautifulSoup  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            f"beautifulsoup4 is required for {reader}. Install it with:\n"
            "  pip install beautifulsoup4"
        ) from exc
    return BeautifulSoup


def _html_chunks(
    html: str,
    extract_tags: list[str] | None,
    soup_factory: Any,
    describe: Callable[[Any], dict[str, Any]] | None = None,
) -> Generator[dict[str, Any], None, None]:
    """
    Yield one raw chunk per HTML text element, scripts and styles dropped.

    The one HTML parsing path of the HTML page family: :class:`HTMLReader`
    (a file), :class:`~scikitplot.corpus._readers.WebReader` (a URL),
    :class:`~scikitplot.corpus._readers.MHTMLReader` (a saved page's parts),
    :class:`~scikitplot.corpus._readers.CHMReader` (a help file's pages) and
    :class:`~scikitplot.corpus._readers.EPUBReader` (a book's chapters).

    Parameters
    ----------
    html : str
        Decoded HTML source.
    extract_tags : list of str or None
        Tags to extract; ``None`` uses the title, heading and body tags.
    soup_factory : callable
        ``bs4.BeautifulSoup``, passed in so each caller owns its import error.
    describe : callable or None, optional
        Called with each element that is yielded, in document order; the
        keys it returns are added to the chunk and win over the ones below.
        For a container that knows more about an element than its tag.

    Yields
    ------
    dict
        ``text``, ``raw_text``, ``section_type``, ``source_type``
        (:attr:`SourceType.WEB`), ``html_tag`` and ``element_index``.

    Notes
    -----
    Parsing uses the standard library ``"html.parser"`` backend, so the
    result does not depend on which optional parser is installed.

    Only the outermost extracted element of a nest is yielded, and it holds
    the nested text once. Yielding every nested element repeated the text
    of each level: unclosed ``<li>`` tags nest, so 72 kB of ``<li>xy``
    took minutes and quadratic memory. Each character is now read once.
    """
    tags = extract_tags or list(_TITLE_TAGS + _HEADING_TAGS + _BODY_TAGS)
    soup = soup_factory(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    element_index = 0
    for element in _outermost(soup, frozenset(tags)):
        text = element.get_text(separator=" ", strip=True)
        if not text:
            continue
        chunk = {
            "text": text,
            # raw_text: the element's markup before tags are stripped and
            # whitespace collapsed, for before/after comparison.
            "raw_text": str(element),
            "section_type": _section_type_for_tag(element.name),
            "source_type": SourceType.WEB.value,
            "html_tag": element.name,
            "element_index": element_index,
        }
        if describe is not None:
            chunk.update(describe(element))
        yield chunk
        element_index += 1


def _outermost(root: Any, tags: frozenset[str]) -> Generator[Any, None, None]:
    """
    Yield, in document order, the elements named in *tags* with no such ancestor.

    An iterative walk that does not descend into a yielded element, so the
    whole tree is visited once and deep nesting cannot exhaust the stack.

    Parameters
    ----------
    root : bs4.Tag
        Parsed document.
    tags : frozenset of str
        Tag names to yield.

    Yields
    ------
    bs4.Tag
        Each outermost matching element.
    """
    stack = [iter(root.children)]
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        name = getattr(node, "name", None)
        if name is None:
            continue
        if name in tags:
            yield node
        else:
            stack.append(iter(node.children))


_META_CHARSET_RE = re.compile(
    rb"""<meta[^<>]+charset\s*=\s*["']?\s*([A-Za-z0-9_.:-]+)""",
    re.IGNORECASE,
)


def _declared_charset(raw: bytes) -> str | None:
    """
    Return the charset an HTML ``<meta>`` tag declares, or ``None``.

    Only the first 4096 bytes are searched, as browsers do (the HTML
    standard's prescan window is 1024 bytes; a larger window tolerates long
    ``<head>`` preambles). Covers both ``<meta charset="x">`` and
    ``<meta http-equiv="Content-Type" content="text/html; charset=x">``.

    Parameters
    ----------
    raw : bytes
        File bytes.

    Returns
    -------
    str or None
        The declared name, if it is a charset Python can decode.

    Examples
    --------
    >>> _declared_charset(b'<meta charset="windows-1251">')
    'windows-1251'
    >>> _declared_charset(b"<p>none</p>") is None
    True
    """
    match = _META_CHARSET_RE.search(raw[:4096])
    if match is None:
        return None
    name = match.group(1).decode("ascii")
    return name if _is_charset(name) else None


def _declared_html_codec(raw: bytes) -> str | None:
    """
    Return the ``<meta>`` charset of a non-UTF-8 page when it decodes it.

    ``None`` when the bytes have a byte-order mark or are valid UTF-8 (the
    caller's own order handles those), or when no usable declaration
    exists.

    Parameters
    ----------
    raw : bytes
        Page bytes.

    Returns
    -------
    str or None
        The declared codec.
    """
    if _bom_encoding(raw) is not None or _decodes(raw, "utf-8"):
        return None
    declared = _declared_charset(raw)
    if declared is not None and _decodes(raw, declared):
        return declared
    return None


#: Elements removed before extraction; extracting them would give nothing.
_DROPPED_TAGS = frozenset({"script", "style", "noscript"})
#: An HTML element name: a letter, then letters, digits or hyphens.
_TAG_NAME_RE = re.compile(r"[a-z][a-z0-9-]*\Z")


def _valid_extract_tags(value: Any, owner: str) -> list[str] | None:
    """
    Return *value* as lowercase tag names, or ``None`` for the default set.

    Parameters
    ----------
    value : list of str or None
        Tag names to extract.
    owner : str
        Class name used in error messages.

    Returns
    -------
    list of str or None
        Lowercase names, duplicates removed, in the order given.

    Raises
    ------
    TypeError
        If *value* is a string or not a list or tuple of strings.
    ValueError
        If it is empty, holds a name that is not an element name, or names
        an element that is always removed (``script``, ``style``,
        ``noscript``).

    Notes
    -----
    **User note:** ``html.parser`` lowercases element names, so ``"P"`` is
    read as ``"p"``. A single string is refused because it would be read
    letter by letter (``"div"`` as ``d``, ``i``, ``v``) and match nothing.

    Examples
    --------
    >>> _valid_extract_tags(["P", "li", "p"], "HTMLReader")
    ['p', 'li']
    >>> _valid_extract_tags(None, "HTMLReader") is None
    True
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(
            f"{owner}: extract_tags must be a list of tag names such as"
            f" ['p', 'li'], or None for the default set; got {value!r}."
        )
    if not value:
        raise ValueError(
            f"{owner}: extract_tags is empty; pass None for the default set."
        )
    names: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(
                f"{owner}: extract_tags holds {item!r}; every tag must be a str."
            )
        name = item.strip().lower()
        if not _TAG_NAME_RE.match(name):
            raise ValueError(
                f"{owner}: extract_tags holds {item!r}, which is not an HTML"
                " element name."
            )
        if name in _DROPPED_TAGS:
            raise ValueError(
                f"{owner}: extract_tags holds {item!r}; script, style and"
                " noscript elements are always removed, so it would match"
                " nothing."
            )
        if name not in names:
            names.append(name)
    return names


@dataclass
class HTMLPageOptions:
    """
    The options and checks every HTML page reader shares.

    A mixin, listed before the reader's other base:
    ``class MHTMLReader(HTMLPageOptions, DocumentReader)``.

    Parameters
    ----------
    extract_tags : list of str or None, optional
        HTML elements to extract text from, by name; ``None`` (default)
        uses the title, the headings and ``p``, ``li``, ``td``,
        ``blockquote``, ``pre`` and ``code``. Names are lowercased.

    Raises
    ------
    TypeError
        If ``extract_tags`` is a string or holds a non-string.
    ValueError
        If ``extract_tags`` is empty, holds a name that is not an element
        name, or names ``script``, ``style`` or ``noscript``.

    See Also
    --------
    HTMLReader, scikitplot.corpus._readers.WebReader,
    scikitplot.corpus._readers.MHTMLReader,
    scikitplot.corpus._readers.CHMReader

    Notes
    -----
    **Developer note:** ``__post_init__`` checks the option and then calls
    the next ``__post_init__`` in the method resolution order, so a reader
    keeps its own checks by calling ``super().__post_init__()`` as usual.
    Every option of this class has a default, so it can sit before any
    reader's fields.
    """

    extract_tags: list[str] | None = field(default=None)
    """HTML elements to extract. ``None`` uses the default set."""

    def __post_init__(self) -> None:
        """Check ``extract_tags``, then run the next ``__post_init__``."""
        self.extract_tags = _valid_extract_tags(self.extract_tags, type(self).__name__)
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()


def page_codec(
    raw: bytes, *, declared: str | None = None, fallback: str | None = None
) -> str:
    r"""
    Return the codec for one HTML page in a container.

    Order: byte-order mark; *declared* (the container's charset for this
    page, such as an MHTML part's ``Content-Type``); strict UTF-8; the
    ``<meta>`` charset; *fallback* (the container's default, such as a CHM
    archive's locale code page); then ``cp1252`` and ``latin-1``. Each is
    used only when it decodes the bytes, so the result depends on the bytes
    and the two hints alone.

    Parameters
    ----------
    raw : bytes
        The page's bytes.
    declared : str or None, optional
        A charset the container states for this page; tried before UTF-8
        because the saver wrote the bytes in it. A name that is no charset
        counts as none.
    fallback : str or None, optional
        A codec the container suggests when the page itself says nothing;
        tried after the page's ``<meta>`` declaration.

    Returns
    -------
    str
        A codec that decodes *raw*.

    Examples
    --------
    >>> page_codec(b"caf\xe9", declared="iso-8859-1")
    'iso-8859-1'
    >>> page_codec("caf\u00e9".encode(), declared="ascii")
    'utf-8'
    >>> page_codec(b"\xc7\xe0", fallback="cp1251")
    'cp1251'
    """
    bom = _bom_encoding(raw)
    if bom is not None:
        return bom
    if _is_charset(declared) and _decodes(raw, declared):
        return declared
    if _decodes(raw, "utf-8"):
        return "utf-8"
    meta = _declared_html_codec(raw)
    if meta is not None:
        return meta
    if fallback and _is_codec(fallback) and _decodes(raw, fallback):
        return fallback
    return "cp1252" if _decodes(raw, "cp1252") else "latin-1"


# ===========================================================================
# HTMLReader
# ===========================================================================

#: Default size limit for a local HTML file: parsing builds a tree several
#: times the file size, so the bound is lower than for plain text.
_HTML_DEFAULT_MAX_FILE_BYTES: int = 50 * 1024 * 1024  # 50 MB


@dataclass
class HTMLReader(HTMLPageOptions, TextReader):
    """
    Read a local HTML file into one chunk per text element, offline.

    The page is parsed exactly as :class:`WebReader` parses a fetched one
    (title, headings, paragraphs, list items, table cells, quotes and code;
    scripts and styles dropped), so a saved page and its live URL give the
    same chunks. Nothing is fetched: links, images and frames are not
    followed.

    Parameters
    ----------
    input_path : pathlib.Path
        Path to the ``.html``, ``.htm`` or ``.xhtml`` file.
    encoding : str, sequence of str, callable or None, optional
        As for :class:`~scikitplot.corpus._readers.TextReader`. With
        ``None`` (default) the order is: byte-order mark, strict UTF-8, the
        charset a ``<meta>`` tag declares (when it decodes the bytes), then
        ``cp1252`` and ``latin-1``.
    max_file_bytes : int, optional
        Files larger than this raise ``ValueError``. Default: 50 MB.
    extract_tags : list of str or None, optional
        HTML tags to extract text from; ``None`` (default) uses the
        :class:`WebReader` set.

    Attributes
    ----------
    file_types : list of str
        Class variable. Registered extensions:
        ``[".html", ".htm", ".xhtml"]``.

    Raises
    ------
    ImportError
        If ``beautifulsoup4`` is not installed.
    ValueError
        If the file exceeds ``max_file_bytes`` or is binary.

    See Also
    --------
    WebReader : The same parsing for ``http(s)://`` URLs.
    scikitplot.corpus._readers.TextReader : Encoding policy and limits.

    Notes
    -----
    **Why the declared charset comes after UTF-8:** valid UTF-8 is
    almost never an accident, while a ``<meta>`` tag is often stale (a page
    re-saved as UTF-8 keeps ``charset=iso-8859-1``). A declaration is used
    only when the bytes are not UTF-8 and it decodes them; a wrong one
    falls through to ``cp1252``. The codec used is recorded in each
    chunk's ``encoding`` metadata.

    Each chunk's ``source_type`` is :attr:`SourceType.WEB` and it has no
    ``url``; the file path is in ``source_file`` as for every reader.

    Examples
    --------
    >>> from pathlib import Path
    >>> from scikitplot.corpus._base import DocumentReader
    >>> import scikitplot.corpus._readers
    >>> reader = DocumentReader.create(Path("saved_page.html"))
    >>> docs = list(reader.get_documents())
    """

    file_type: ClassVar[str] = ".html"
    file_types: ClassVar[list[str] | None] = [".html", ".htm", ".xhtml"]

    max_file_bytes: int = field(default=_HTML_DEFAULT_MAX_FILE_BYTES)
    """Maximum file size in bytes before rejecting. Default: 50 MB."""

    def _choose_encoding(self, raw: bytes) -> str:
        """
        Return the codec for *raw*, honouring a ``<meta>`` charset.

        Parameters
        ----------
        raw : bytes
            File bytes.

        Returns
        -------
        str
            Codec name.
        """
        if self.encoding is None and b"\x00" not in raw:
            declared = _declared_html_codec(raw)
            if declared is not None:
                return declared
        return super()._choose_encoding(raw)

    def get_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Decode the file and yield one chunk per HTML text element.

        Yields
        ------
        dict
            As :class:`WebReader` yields, without ``url`` and with
            ``encoding`` (the codec used).

        Raises
        ------
        ImportError
            If ``beautifulsoup4`` is not installed.
        ValueError
            If the file exceeds ``max_file_bytes`` or is binary.
        """
        BeautifulSoup = _load_beautifulsoup("HTMLReader")  # noqa: N806
        count = 0
        for whole in super().get_raw_chunks():
            for chunk in _html_chunks(whole["text"], self.extract_tags, BeautifulSoup):
                chunk["encoding"] = whole["encoding"]
                count += 1
                yield chunk
        if count == 0:
            logger.warning("HTMLReader: %s has no extractable text.", self.file_name)
