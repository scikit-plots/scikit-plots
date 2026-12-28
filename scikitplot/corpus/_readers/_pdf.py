# scikitplot/corpus/_readers/_pdf.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
scikitplot.corpus._readers.pdf
==============================

PDF document reader for the scikitplot corpus pipeline.

Extracts text from PDF files page-by-page using a two-backend cascade:

1. **pdfminer.six** (primary) — layout-aware extraction with accurate
   reading-order reconstruction via ``extract_pages`` and ``LTTextContainer``.
   Returns per-page text blocks.

2. **pypdf** (secondary) — simpler heuristic extraction via
   ``page.extract_text()``. Used when pdfminer.six is not installed or when
   it fails to extract any text from a page (e.g. some encrypted PDFs).

Both backends are optional; ``ImportError`` is raised at first
``get_raw_chunks()`` call (not at import time) if neither is available.

Design notes:

* One raw chunk per PDF page — each page becomes one (or more) CorpusDocument
  instances depending on the injected chunker.
* ``page_number`` (zero-based) is a promoted first-class field.
* ``source_type`` defaults to ``SourceType.UNKNOWN``; callers may override via
  ``DocumentReader.create(path, source_type=SourceType.RESEARCH)``.
* Encrypted PDFs are opened with ``password`` when supplied.
* Pages that yield no text after stripping are logged and skipped.

Python compatibility:

Python 3.8-3.15. Zero runtime imports at module level. ``pdfminer.six``,
``pypdf`` and ``pypdfium2`` (OCR only) are optional lazy imports.

Caution for maintainers:

The distribution to require is ``pdfminer.six``. Do not add ``pdfminer``, even
though that is the import name: it is a different, older distribution that
installs the same package, and the two overwrite each other (see
``_pdfminer_import_error``). ``tools/maint_tools/check_refused_requirements.py``
enforces this in CI.
"""  # noqa: D205, D400

from __future__ import annotations

import functools
import itertools
import logging
import sys
import threading
from dataclasses import dataclass, field
from typing import (  # noqa: F401
    Any,
    Callable,
    ClassVar,
    Dict,
    Generator,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
)

from .._base import (
    DocumentReader,
    ReadCoverage,
    _valid_warn_share,
)
from .._schema import SectionType

logger = logging.getLogger(__name__)

__all__ = ["PDFReader"]

# Maximum file size accepted before raising. 2 GB covers most real PDFs; very
# large document sets should be split into individual files first.
# BUG-05 fix: renamed from _PDF_DEFAULT_MAX_FILE_BYTES to clarify this is
# PDF-specific. _text.py has 500 MB, _xml.py has 200 MB (ClassVar) —
# identical name across files implied a shared constant when each is independent.
_PDF_DEFAULT_MAX_FILE_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GB


# ---------------------------------------------------------------------------
# Backend helpers
# ---------------------------------------------------------------------------


class _IncompletePdfminerError(ImportError):
    """The package ``pdfminer`` is installed but cannot be imported whole."""


def _pdfminer_import_error(exc: ImportError) -> ImportError:
    """
    Return the error to raise when pdfminer.six cannot be imported.

    Parameters
    ----------
    exc : ImportError
        What importing ``pdfminer.high_level`` or ``pdfminer.layout`` raised.

    Returns
    -------
    ImportError
        An install hint when the package ``pdfminer`` is absent; an
        ``_IncompletePdfminerError`` when it is present but a module or a
        name in it is missing.

    Notes
    -----
    **Developer note:** Two distributions install the import package
    ``pdfminer``: ``pdfminer.six``, which this reader needs, and
    ``pdfminer``, an older project without ``pdfminer.high_level``.
    Installed together they overwrite each other's files, and uninstalling
    one removes files of the other. The usual symptoms are ``cannot import
    name 'HOCRConverter' from 'pdfminer.converter'`` and ``No module named
    'pdfminer.converter'``. Never add ``pdfminer`` to a requirement list:
    ``tools/maint_tools/check_refused_requirements.py`` fails if it is.
    """
    if isinstance(exc, ModuleNotFoundError) and exc.name == "pdfminer":
        return ImportError(
            "pdfminer.six is required for PDFReader (primary backend)."
            " Install it with:\n  pip install pdfminer.six"
        )
    return _IncompletePdfminerError(
        f"PDFReader: the installed package 'pdfminer' is incomplete ({exc})."
        " The distributions 'pdfminer' and 'pdfminer.six' both install it and"
        " must not be installed together. Reinstall pdfminer.six alone:\n"
        "  pip uninstall pdfminer pdfminer.six\n"
        "  pip install pdfminer.six"
    )


def _stable_extract_pages(
    pdf_file: str,
    *,
    password: str = "",
    page_numbers: Any = None,
    maxpages: int = 0,
    caching: bool = True,
    laparams: Any = None,
) -> Any:
    """
    Yield a PDF's pages as ``pdfminer.high_level.extract_pages`` does, reproducibly.

    Parameters
    ----------
    pdf_file : str
        Path to the PDF file.
    password : str, optional
        Decryption password. Default: ``""``.
    page_numbers : container of int or None, optional
        Zero-based pages to read; ``None`` reads all. Default: ``None``.
    maxpages : int, optional
        Most pages to read; ``0`` is no limit. Default: ``0``.
    caching : bool, optional
        Whether pdfminer caches resources. Default: ``True``.
    laparams : pdfminer.layout.LAParams or None, optional
        Layout parameters; ``None`` is pdfminer's defaults with
        ``all_texts=True``, so text drawn inside figures (form XObjects) is
        laid out as well (finding CX-47). Default: ``None``.

    Yields
    ------
    pdfminer.layout.LTPage
        One laid-out page at a time.

    Raises
    ------
    ImportError
        If ``pdfminer`` is not installed.

    See Also
    --------
    _stable_layout_classes : The page and device that order ties by creation.

    Notes
    -----
    **User note:** The same file and settings give the same text for every
    page on every read (finding CX-16).

    **Developer note:** The arguments and the steps are those of
    ``extract_pages``; only the device differs (:func:`_stable_layout_classes`).
    """
    from pdfminer.layout import LAParams  # type: ignore[] # noqa: PLC0415
    from pdfminer.pdfinterp import (  # type: ignore[] # noqa: PLC0415
        PDFPageInterpreter,
        PDFResourceManager,
    )
    from pdfminer.pdfpage import PDFPage  # type: ignore[] # noqa: PLC0415

    _, device_class = _stable_layout_classes()
    with open(pdf_file, "rb") as fp:  # noqa: PTH123
        manager = PDFResourceManager(caching=caching)
        device = device_class(
            manager, laparams=LAParams(all_texts=True) if laparams is None else laparams
        )
        interpreter = PDFPageInterpreter(manager, device)
        for page in PDFPage.get_pages(
            fp, page_numbers, maxpages=maxpages, password=password, caching=caching
        ):
            interpreter.process_page(page)
            yield device.get_result()


@functools.lru_cache(maxsize=None)
def _stable_layout_classes() -> tuple[type, type]:
    """
    Return a pdfminer page and page device that group text boxes reproducibly.

    Returns
    -------
    tuple of (type, type)
        ``(page_class, device_class)``: a ``pdfminer.layout.LTPage`` and a
        ``pdfminer.converter.PDFPageAggregator`` that lays its pages out
        with it, and its figures with ``device_class.figure_class`` (a
        ``pdfminer.layout.LTFigure`` grouping the same way).

    Raises
    ------
    ImportError
        If ``pdfminer`` is not installed.

    Notes
    -----
    **Developer note:** ``LTLayoutContainer.group_textboxes`` merges the
    closest pair of text boxes first and keeps candidate pairs in a heap of
    ``(skip, distance, id(a), id(b), a, b)``. Pairs at the same distance are
    ordered by ``id()``, a memory address, so a page with many equally
    spaced boxes (a figure with repeated labels) groups, and so orders its
    text, differently from one read to the next. This page runs the same
    algorithm with each box and group numbered in the order it is created
    in place of ``id()``. Pairs that do not tie are merged exactly as
    pdfminer merges them, so a page without ties gives pdfminer's own text,
    columns included. Figures are laid out by the same rule: with
    ``all_texts=True`` (the reader's default) pdfminer groups the text
    inside a figure as it groups a page, ties included (finding CX-47).
    Built once, on first use, so that importing this
    module does not import pdfminer; every pdfminer module the layout uses
    is imported here, so a damaged installation is found before a page is
    read.
    """
    import heapq  # noqa: PLC0415
    from itertools import count  # noqa: PLC0415

    from pdfminer.converter import PDFPageAggregator  # type: ignore[] # noqa: PLC0415
    from pdfminer.layout import (  # type: ignore[] # noqa: PLC0415
        LTFigure,
        LTPage,
        LTTextBoxVertical,
        LTTextGroupLRTB,
        LTTextGroupTBRL,
        Plane,
    )
    from pdfminer.pdfinterp import PDFPageInterpreter  # noqa: F401, PLC0415
    from pdfminer.pdfpage import PDFPage  # noqa: F401, PLC0415

    def gap(a: Any, b: Any) -> float:
        """Area of the box around *a* and *b* less their own areas."""
        x0, y0 = min(a.x0, b.x0), min(a.y0, b.y0)
        x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
        return (x1 - x0) * (y1 - y0) - a.width * a.height - b.width * b.height

    def stable_group_textboxes(self: Any, laparams: Any, boxes: Any) -> list:
        """Group *boxes* as pdfminer does, ties ordered by creation."""
        plane = Plane(self.bbox)
        numbers = count()
        number = {id(box): next(numbers) for box in boxes}

        def between(a: Any, b: Any) -> set:
            x0, y0 = min(a.x0, b.x0), min(a.y0, b.y0)
            x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
            return set(plane.find((x0, y0, x1, y1))).difference((a, b))

        pairs = [
            (False, gap(a, b), number[id(a)], number[id(b)], a, b)
            for i, a in enumerate(boxes)
            for b in boxes[i + 1 :]
        ]
        heapq.heapify(pairs)
        plane.extend(boxes)
        done: set = set()
        while pairs:
            skip, distance, na, nb, a, b = heapq.heappop(pairs)
            if na in done or nb in done:
                continue
            if not skip and between(a, b):
                heapq.heappush(pairs, (True, distance, na, nb, a, b))
                continue
            vertical = (LTTextBoxVertical, LTTextGroupTBRL)
            if isinstance(a, vertical) or isinstance(b, vertical):
                group: Any = LTTextGroupTBRL([a, b])
            else:
                group = LTTextGroupLRTB([a, b])
            plane.remove(a)
            plane.remove(b)
            done.update((na, nb))
            ng = next(numbers)
            for other in plane:
                heapq.heappush(
                    pairs,
                    (False, gap(group, other), ng, number[id(other)], group, other),
                )
            number[id(group)] = ng
            plane.add(group)
        return list(plane)

    class _Drawn:
        """Keep the objects in the order the file draws them (for tables)."""

        group_textboxes = stable_group_textboxes

        def analyze(self, laparams: Any) -> None:
            self.drawn = tuple(self)  # type: ignore[]
            super().analyze(laparams)  # type: ignore[]

    class _StablePage(_Drawn, LTPage):
        pass

    class _StableFigure(_Drawn, LTFigure):
        pass

    class _StableAggregator(PDFPageAggregator):
        figure_class = _StableFigure

        def begin_page(self, page: Any, ctm: Any) -> None:
            super().begin_page(page, ctm)
            # Re-class pdfminer's own page rather than build one: every
            # attribute its constructor set (rotate, and any a later release
            # adds) is kept, whatever the constructor's signature.
            if type(self.cur_item) is LTPage:
                self.cur_item.__class__ = _StablePage

        def begin_figure(self, name: Any, bbox: Any, matrix: Any) -> None:
            super().begin_figure(name, bbox, matrix)
            # The same for a figure (a form XObject): its text is laid out
            # like a page's when LAParams.all_texts is set.
            if type(self.cur_item) is LTFigure:
                self.cur_item.__class__ = _StableFigure

    return _StablePage, _StableAggregator


def _reason(exc: BaseException) -> str:
    """Return an exception as ``Type: message``, or ``Type`` without one."""
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _layout_text(
    layout: Any, rotated_mode: str = "words", without: frozenset[int] = frozenset()
) -> str:
    """
    Return the text of a pdfminer page, text inside figures included.

    Parameters
    ----------
    layout : pdfminer.layout.LTPage or LTFigure
        A laid-out page (or figure).
    rotated_mode : {"words", "pdfminer"}, optional
        ``"words"`` regroups rotated text in writing order (see the Notes);
        ``"pdfminer"`` keeps pdfminer's lines. Default: ``"words"``.
    without : frozenset of int, optional
        ``id()`` of the characters to leave out: those in a table. The rest
        keeps its order and its line breaks. Default: none.

    Returns
    -------
    str
        The text of each text box in the order of the page's objects, then
        of each figure where pdfminer placed it (after the page's own text
        boxes), nested figures included.

    Raises
    ------
    ImportError
        If ``pdfminer`` is not installed.

    Notes
    -----
    **User note:** Text a PDF draws inside a form XObject (common in files
    made by design and presentation tools) is a figure in pdfminer's
    layout. It is read like the rest of the page (finding CX-47).

    **Rotated text** (finding CX-48): pdfminer lays out a rotated glyph as
    its own text line, so a vertical chart label came out as one character
    per line, reversed at 90 degrees. Consecutive text boxes whose every
    character is rotated are regrouped by :func:`_rotated_text` into lines
    in writing order; upright text and its order are untouched. Loose
    characters of a figure (``all_texts`` off) are joined in drawing order,
    which is already writing order.

    **Developer note:** With ``LAParams.all_texts`` (the reader's default)
    the text inside a figure is grouped into text boxes like a page's. When
    a caller turns it off, a figure holds loose characters; they are joined
    as ``pdfminer.high_level.extract_text`` joins them, with a line break
    after the figure. The walk uses an explicit stack, so a file with deeply
    nested figures cannot exhaust Python's recursion limit.
    """
    from pdfminer.layout import (  # type: ignore[] # noqa: PLC0415
        LTChar,
        LTFigure,
        LTTextContainer,
    )

    parts: list[str] = []
    rotated: list[Any] = []  # chars of consecutive all-rotated text boxes
    stack = [iter(layout)]
    loose = False
    while stack:
        element = next(stack[-1], None)
        text = None
        if without and isinstance(element, (LTTextContainer, LTChar)):
            text = _text_without(element, without)
            if text is None:
                continue
        if rotated_mode == "words" and isinstance(element, LTTextContainer):
            chars = _chars(element, LTChar)
            if chars and not any(getattr(c, "upright", True) for c in chars):
                rotated.extend(c for c in chars if id(c) not in without)
                continue

        if rotated:
            parts.append(_rotated_text(rotated))
            rotated = []
        if element is None:
            stack.pop()
            if loose:
                parts.append("\n")
                loose = False
        elif isinstance(element, LTTextContainer):
            if loose:
                parts.append("\n")
                loose = False
            parts.append(element.get_text() if text is None else text)
        elif isinstance(element, LTFigure):
            stack.append(iter(element))
        elif isinstance(element, LTChar):
            parts.append(element.get_text())
            loose = True
    return "".join(parts)


def _text_without(element: Any, without: frozenset[int]) -> str | None:
    """
    Return the text of a text box or character less the characters *without*.

    Parameters
    ----------
    element : pdfminer.layout.LTTextContainer or LTChar
        What to read.
    without : frozenset of int
        ``id()`` of the characters to leave out.

    Returns
    -------
    str or None
        The text; a line of which nothing is left goes with its line break.
        ``None`` if nothing is left at all.
    """
    if id(element) in without:
        return None
    if not hasattr(element, "__iter__"):
        return element.get_text()
    texts = [_text_without(item, without) for item in element]
    kept = "".join(text for text in texts if text is not None)
    # Of a line in a table, the spaces between the words may be left.
    return kept if kept.strip() or None not in texts else None


def _chars(container: Any, char_type: type) -> list[Any]:
    """Return the ``LTChar`` objects inside a text container, in order."""
    out: list[Any] = []
    try:
        stack = [iter(container)]
    except TypeError:  # a container that exposes only get_text()
        return out
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
        elif isinstance(item, char_type):
            out.append(item)
        elif hasattr(item, "__iter__"):
            stack.append(iter(item))
    return out


def _rotated_text(chars: list[Any]) -> str:
    """
    Join rotated characters into lines in writing order.

    Parameters
    ----------
    chars : list of pdfminer.layout.LTChar
        Characters that are not upright, from one or more text boxes.

    Returns
    -------
    str
        One line per run, each ending in a newline. A run is the
        characters that share a writing direction (to the nearest degree)
        and a baseline (to the nearest font size, perpendicular to that
        direction); runs keep the order of their first character.

    Notes
    -----
    **Developer note:** A character's text matrix ``(a, b, c, d, e, f)``
    gives its writing direction ``(a, b)``, its origin ``(e, f)`` and, as
    its scale, the unit of ``LTChar.adv``; the font size in page units is
    the character box's extent across the direction. Both are measured,
    not assumed, because producers split the size between the font size
    and the text matrix differently (12 and 1, or 1 and 7).
    Characters of a run are ordered by their origin's position along the
    direction. A space is inserted where the gap after a character exceeds
    a quarter of its font size: rotated text is drawn glyph by glyph, so
    pdfminer's word spacing (``LTAnno``) is lost.
    """
    import math  # noqa: PLC0415

    runs: dict[tuple[int, int], list[tuple[float, float, float, Any]]] = {}
    for ch in chars:
        a, b, _, _, e, f = ch.matrix
        norm = math.hypot(a, b) or 1.0
        ux, uy = a / norm, b / norm
        # Font size in page units: the character box's extent across the
        # writing direction (pdfminer sizes it from the font's ascent and
        # descent, the same for every glyph of a font).
        x0, y0, x1, y1 = ch.bbox
        size = max(abs((x1 - x0) * uy) + abs((y1 - y0) * ux), 1e-6)
        # Advance in page units: LTChar.adv is in the units of the text
        # matrix, whose scale is ``norm``.
        advance = float(getattr(ch, "adv", 0.0)) * norm
        angle = round(math.degrees(math.atan2(uy, ux))) % 360
        baseline = round((e * -uy + f * ux) / size)
        runs.setdefault((angle, baseline), []).append(
            (e * ux + f * uy, size, advance, ch)
        )
    lines: list[str] = []
    for run in runs.values():
        run.sort(key=lambda item: item[0])
        text: list[str] = []
        previous_end = None
        for position, size, advance, ch in run:
            if previous_end is not None and position - previous_end > 0.25 * size:
                text.append(" ")
            text.append(ch.get_text())
            previous_end = position + advance
        lines.append("".join(text) + "\n")
    return "".join(lines)


class _PdfminerPages:
    """
    The text of a PDF's pages from one pass of pdfminer.six over the file.

    Parameters
    ----------
    pdf_path : pathlib.Path
        Path to the PDF file.
    password : str, optional
        Decryption password. Empty string for unencrypted PDFs.
    kwargs : Mapping or None, optional
        Keyword arguments for ``pdfminer.high_level.extract_pages``. A
        mapping under ``"laparams"`` is turned into a
        ``pdfminer.layout.LAParams``.
    ties : {"stable", "pdfminer"}, optional
        How text boxes that are equally far apart are grouped:
        ``"stable"`` in the order they were found (the same text on every
        read), ``"pdfminer"`` as pdfminer.six orders them, by memory
        address. Default: ``"stable"``.
    rotated : {"words", "pdfminer"}, optional
        Rotated text regrouped in writing order, or pdfminer's own lines
        (see :func:`_layout_text`). Default: ``"words"``.
    tables : bool, optional
        Whether to take the tables with drawn lines out of the text of a page
        and put their chunks into :attr:`tables`. Default: ``False``.

    Attributes
    ----------
    tables : list of dict
        The chunks of the tables on the page that was read last.

    Notes
    -----
    **Developer note:** ``pdfminer.high_level.extract_pages`` opens the file
    and walks the page tree from the first page on every call, so one call
    per page costs pages times pages. One iterator is kept open instead and
    advanced a page at a time; only the page being read is held. Asking for
    any page but the next one, or for a page after one that failed, opens a
    new iterator at that page.
    """

    def __init__(
        self,
        pdf_path: Any,
        password: str = "",
        kwargs: Mapping[str, Any] | None = None,
        ties: str = "stable",
        rotated: str = "words",
        *,
        tables: bool = False,
    ) -> None:
        self._path = pdf_path
        self._password = password
        self._kwargs = kwargs
        self._ties = ties
        self._rotated = rotated
        self._table_chunks: Any = None
        if tables:
            from ._pdf_tables import TableChunks  # noqa: PLC0415

            self._table_chunks = TableChunks()
        self._word_margin = 0.1
        self.tables: list[dict[str, Any]] = []
        self._pages: Any = None
        #: Why the first page that failed could not be read, if any did.
        self.error: str | None = None
        # Index of the page the open iterator yields next.
        self._at = 0

    def text(self, page_number: int) -> str | None:
        """
        Return the text of one page.

        Parameters
        ----------
        page_number : int
            Zero-based page index.

        Returns
        -------
        str or None
            Extracted text, or ``None`` if pdfminer could not read the page
            or the file has no such page.

        Raises
        ------
        ImportError
            If ``pdfminer`` is not installed.
        ValueError
            If pdfminer does not accept the keyword arguments.
        """
        try:
            from pdfminer.layout import LAParams  # type: ignore[] # noqa: PLC0415

            if self._ties == "stable":
                _stable_layout_classes()
                extract: Any = _stable_extract_pages
            else:
                from pdfminer.high_level import (  # type: ignore[] # noqa: PLC0415
                    extract_pages as extract,
                )
        except ImportError as exc:
            raise _pdfminer_import_error(exc) from exc

        self.tables = []
        if self._pages is None or page_number != self._at:
            self.close()
            options = dict(self._kwargs or {})
            if options.get("laparams") is None:
                options["laparams"] = {}
            if isinstance(options["laparams"], Mapping):
                # The reader's layout default: text in figures laid out too
                # (CX-47); a mapping that sets all_texts keeps its value.
                try:
                    options["laparams"] = LAParams(
                        **{"all_texts": True, **options["laparams"]}
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "PDFReader: pdfminer_kwargs['laparams'] is not accepted"
                        f" by pdfminer.layout.LAParams: {exc}"
                    ) from exc
            self._word_margin = getattr(options["laparams"], "word_margin", 0.1)
            try:
                # page_numbers is a container of 0-based indices; None is all.
                self._pages = extract(
                    str(self._path),
                    password=self._password,
                    page_numbers=(
                        range(page_number, sys.maxsize) if page_number else None
                    ),
                    **options,
                )
            except TypeError as exc:
                # A generator function binds its arguments when it is called.
                raise ValueError(
                    "PDFReader: pdfminer_kwargs is not accepted by"
                    f" pdfminer.high_level.extract_pages: {exc}"
                ) from exc
            self._at = page_number
        try:
            page = next(self._pages, None)
        except Exception as exc:  # noqa: BLE001
            # Broad catch: pdfminer can raise PDFSyntaxError, PDFEncryptionError,
            # PDFPasswordIncorrect, UnicodeDecodeError, OSError, and more
            # depending on the PDF's internal structure and pdfminer version.
            # All are equally unrecoverable for this page -- log and return
            # None so the caller falls through to the pypdf backup path. The
            # iterator is finished after raising; the next call opens one.
            logger.debug(
                "PDFReader: pdfminer failed on page %d of %s: %s",
                page_number,
                self._path.name,
                exc,
            )
            if self.error is None:
                self.error = _reason(exc)
            self.close()
            return None
        self._at = page_number + 1
        if page is None:
            return None
        return _layout_text(page, self._rotated, self._take_tables(page, page_number))

    def _take_tables(self, page: Any, page_number: int) -> frozenset[int]:
        """Set :attr:`tables`; return ``id()`` of the characters in them."""
        if self._table_chunks is None:
            return frozenset()
        self.tables, inside, refused = self._table_chunks.add(
            page, page_number, self._word_margin
        )
        for reason in refused:
            logger.debug(
                "PDFReader: page %d of %s: lines that look like a table are not"
                " read as one: %s.",
                page_number,
                self._path.name,
                reason,
            )
        return inside

    def close(self) -> None:
        """Close the open iterator, and with it the file."""
        if self._pages is not None:
            self._pages.close()
            self._pages = None


class _PypdfPages:
    """
    The text of a PDF's pages from one pypdf reader.

    Parameters
    ----------
    pdf_path : pathlib.Path
        Path to the PDF file.
    password : str, optional
        Decryption password. Empty string for unencrypted PDFs.

    Notes
    -----
    **Developer note:** The file is opened, and decrypted, on the first page
    asked for and once only; a file that cannot be opened or decrypted is
    not tried again.
    """

    def __init__(self, pdf_path: Any, password: str = "") -> None:
        self._path = pdf_path
        self._password = password
        self._reader: Any = None
        self._n_pages = 0
        self._unreadable = False
        #: Why the first page that failed could not be read, if any did.
        self.error: str | None = None

    def text(self, page_number: int) -> str | None:
        """
        Return the text of one page.

        Parameters
        ----------
        page_number : int
            Zero-based page index.

        Returns
        -------
        str or None
            Extracted text, or ``None`` on error or if the file has no such
            page.

        Raises
        ------
        ImportError
            If ``pypdf`` is not installed.
        """
        try:
            from pypdf import PdfReader as _PdfReader  # type: ignore[] # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "pypdf is required for PDFReader (fallback backend)."
                " Install it with:\n  pip install pypdf"
            ) from exc

        if self._unreadable:
            return None
        try:
            if self._reader is None:
                reader = _PdfReader(str(self._path))
                if reader.is_encrypted and reader.decrypt(self._password) == 0:
                    logger.warning(
                        "PDFReader: failed to decrypt %s (wrong password?).",
                        self._path.name,
                    )
                    self._unreadable = True
                    self.error = "the password does not decrypt the file"
                    return None
                self._n_pages = len(reader.pages)
                self._reader = reader
            if page_number >= self._n_pages:
                return None
            return self._reader.pages[page_number].extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            # Broad catch: pypdf raises PdfReadError, PdfStreamError, AssertionError,
            # DependencyError, and others across versions for malformed or encrypted pages.
            # Return None so the caller falls through to the next extraction strategy.
            logger.debug(
                "PDFReader: pypdf failed on page %d of %s: %s",
                page_number,
                self._path.name,
                exc,
            )
            if self.error is None:
                self.error = _reason(exc)
            if self._reader is None:
                self._unreadable = True
            return None

    def close(self) -> None:
        """Drop the reader, and with it the file's bytes."""
        self._reader = None


class _PageTexts:
    """
    The text of a PDF's pages from the backend a reader is configured for.

    Parameters
    ----------
    pdf_path : pathlib.Path
        Path to the PDF file.
    password : str
        Decryption password. Empty string for unencrypted PDFs.
    prefer_backend : str or None
        ``"pdfminer"``, ``"pypdf"``, or ``None`` for pdfminer with a
        per-page fallback to pypdf.
    pdfminer_kwargs : Mapping or None, optional
        Keyword arguments for ``pdfminer.high_level.extract_pages``.
    pdfminer_ties : {"stable", "pdfminer"}, optional
        See :class:`_PdfminerPages`. Default: ``"stable"``.
    pdfminer_rotated : {"words", "pdfminer"}, optional
        See :class:`_PdfminerPages`. Default: ``"words"``.
    tables : {"off", "auto", "lines"}, optional
        See :class:`PDFReader`. Default: ``"off"``.

    Attributes
    ----------
    without_tables : list of int
        The pages on which no table could be looked for, because pypdf read
        them.
    """

    def __init__(
        self,
        pdf_path: Any,
        password: str,
        prefer_backend: str | None,
        pdfminer_kwargs: Mapping[str, Any] | None = None,
        pdfminer_ties: str = "stable",
        *,
        pdfminer_rotated: str = "words",
        tables: str = "off",
    ) -> None:
        self._prefer_backend = prefer_backend
        self._pdfminer = _PdfminerPages(
            pdf_path,
            password,
            pdfminer_kwargs,
            pdfminer_ties,
            pdfminer_rotated,
            tables=tables != "off",
        )
        self._tables = tables
        self.without_tables: list[int] = []
        self._warned = False
        #: Number of pages a backend returned text (possibly empty) for.
        self.n_read = 0
        self._pypdf = _PypdfPages(pdf_path, password)

    def text(self, page_idx: int) -> str | None:
        """
        Return the text of page ``page_idx``.

        Parameters
        ----------
        page_idx : int
            Zero-based page index.

        Returns
        -------
        str or None
            Extracted text, or ``None`` if both backends failed or the
            page index is out of range.

        Raises
        ------
        ImportError
            If the configured backend, or in auto mode every backend, is not
            installed.
        """
        text = self._backend_text(page_idx)
        if text is not None:
            self.n_read += 1
        return text

    @property
    def tables(self) -> list[dict[str, Any]]:
        """The chunks of the tables on the page that :meth:`text` read last."""
        return self._pdfminer.tables

    def errors(self) -> list[str]:
        """Return the first failure of each backend, as ``backend: reason``."""
        found = (("pdfminer", self._pdfminer.error), ("pypdf", self._pypdf.error))
        return [f"{name}: {reason}" for name, reason in found if reason]

    def _backend_text(self, page_idx: int) -> str | None:
        """Return the text of page ``page_idx`` from the configured backend."""
        if self._prefer_backend == "pypdf":
            return self._pypdf.text(page_idx)

        if self._prefer_backend == "pdfminer":
            return self._pdfminer.text(page_idx)

        # Auto mode: pdfminer primary, pypdf fallback per-page
        try:
            text = self._pdfminer.text(page_idx)
        except ImportError as exc:
            if self._tables == "lines":
                raise  # pypdf reads no lines, so it finds no table
            # Absent pdfminer.six is an ordinary reason to use pypdf; a
            # damaged install is not, so it is said once per read.
            if isinstance(exc, _IncompletePdfminerError) and not self._warned:
                self._warned = True
                logger.warning(
                    "PDFReader: reading with pypdf, because pdfminer could not"
                    " be imported. %s",
                    exc,
                )
            text = None

        if self._pdfminer.tables or (text and text.strip()):
            return text

        # pdfminer returned empty or failed -- try pypdf
        try:
            fallback = self._pypdf.text(page_idx)
        except ImportError as e:
            if text is None:
                raise ImportError(
                    "Neither pdfminer.six nor pypdf is installed."
                    " Install at least one:\n"
                    "  pip install pdfminer.six\n"
                    "  pip install pypdf"
                ) from e
            fallback = None

        if self._tables != "off" and fallback and fallback.strip():
            self.without_tables.append(page_idx)
        return fallback if fallback is not None else text

    def close(self) -> None:
        """Close both backends."""
        self._pdfminer.close()
        self._pypdf.close()


def _count_pdf_pages_pdfminer(pdf_path: Any, password: str = "") -> int | None:
    """Return page count using pdfminer, or ``None`` on failure."""
    try:
        from pdfminer.pdfdocument import PDFDocument  # type: ignore[] # noqa: PLC0415
        from pdfminer.pdfpage import PDFPage  # type: ignore[] # noqa: PLC0415
        from pdfminer.pdfparser import PDFParser  # type: ignore[] # noqa: PLC0415
    except ImportError:
        return None
    try:
        with open(pdf_path, "rb") as fh:  # noqa: PTH123
            parser = PDFParser(fh)
            doc = PDFDocument(parser, password=password)
            return sum(1 for _ in PDFPage.create_pages(doc))
    except Exception as exc:  # noqa: BLE001
        # Broad catch: pdfminer page-count raises same variety of errors as
        # per-page extraction (see _extract_page_text_pdfminer).  Page count
        # is best-effort; return None so the caller uses pypdf as fallback.
        logger.debug(
            "PDFReader: pdfminer page count failed for %s: %s",
            pdf_path,
            exc,
        )
        return None


def _count_pdf_pages_pypdf(pdf_path: Any, password: str) -> int | None:
    """Return page count using pypdf, or ``None`` on failure."""
    try:
        from pypdf import PdfReader as _PdfReader  # type: ignore[] # noqa: PLC0415
    except ImportError:
        return None
    try:
        reader = _PdfReader(str(pdf_path))
        if reader.is_encrypted:
            reader.decrypt(password)
        return len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        # Broad catch: same reasoning as pypdf per-page extraction above.
        logger.debug(
            "PDFReader: pypdf page count failed for %s: %s",
            pdf_path,
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# OCR of rendered pages
# ---------------------------------------------------------------------------

#: Values of ``PDFReader.ocr`` other than a callable.
_OCR_POLICIES: tuple[str, ...] = ("off", "auto", "always")

# Values of PDFReader.tables.
_TABLES: tuple[str, ...] = ("off", "auto", "lines")

#: Values of ``PDFReader.ocr_engine`` other than a callable.
_OCR_ENGINES: tuple[str, ...] = ("tesseract", "easyocr")

#: Highest ``ocr_dpi``. An A4 page at 1200 dpi is about 140 million pixels,
#: some 400 MiB as RGB; above that one page can exhaust a worker's memory.
_OCR_MAX_DPI: int = 1200

#: pypdfium2 ``PdfPage.render`` arguments the reader sets itself.
_PYPDFIUM2_RESERVED: frozenset[str] = frozenset({"scale"})

#: PDFium is not thread-safe: two threads inside it at once can crash the
#: process or corrupt each other's pages (reproduced with eight readers in a
#: ``ThreadPoolExecutor``, as ``CorpusBuilder(max_workers=8)`` runs them).
#: Every call into pypdfium2 holds this lock; the OCR engine does not.
_PDFIUM_LOCK = threading.Lock()


def _page_ranges(pages: Sequence[int]) -> str:
    """
    Return ascending page numbers as ranges, such as ``"1, 3-5, 9"``.

    Parameters
    ----------
    pages : sequence of int
        Ascending, distinct page numbers.

    Returns
    -------
    str
    """
    parts: list[str] = []
    start = previous = None
    for page in [*pages, None]:
        if previous is not None and page == previous + 1:
            previous = page
            continue
        if start is not None:
            parts.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = page
    return ", ".join(parts)


def _is_positive_int(value: Any) -> bool:
    """Return whether *value* is an ``int`` (not ``bool``) of at least 1."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


class _PageOcr:
    """
    OCR of the pages of one PDF, rendered with pypdfium2.

    Parameters
    ----------
    pdf_path : pathlib.Path
        Path to the PDF file.
    password : str
        Decryption password. Empty string for unencrypted PDFs.
    policy : str or callable
        ``"auto"``, ``"always"``, or ``policy(page_number, text) -> bool``.
    min_chars : int
        Under ``"auto"``, a page whose text layer has fewer characters than
        this is read with OCR.
    max_pages : int or None
        Most pages read with OCR; ``None`` for no limit.
    engine : str or callable
        ``"tesseract"``, ``"easyocr"``, or ``engine(image)`` returning the
        text or ``(text, confidence)``.
    lang : str or None
        Language hint for a built-in engine.
    dpi : int
        Resolution pages are rendered at.
    pypdfium2_kwargs : Mapping or None
        Keyword arguments for pypdfium2's ``PdfPage.render``.

    Notes
    -----
    **Developer note:** The document is opened on the first page that needs
    OCR and closed by :meth:`close`. Every call into pypdfium2 holds
    ``_PDFIUM_LOCK``, because PDFium is not thread-safe; the engine runs
    outside it. Rendering failures are per page: the
    page keeps its text layer and is named in :attr:`failed`. A file that
    pypdfium2 cannot open fails every page the same way. Errors from the
    engine are not caught: a missing Tesseract binary or a bug in a custom
    engine is not a property of one page.
    """

    def __init__(  # noqa: PLR0913
        self,
        pdf_path: Any,
        password: str,
        *,
        policy: str | Callable[[int, str], bool],
        min_chars: int,
        max_pages: int | None,
        engine: str | Callable[[Any], Any],
        lang: str | None,
        dpi: int,
        pypdfium2_kwargs: Mapping[str, Any] | None,
    ) -> None:
        self._path = pdf_path
        self._password = password
        self._policy = policy
        self._min_chars = min_chars
        self._max_pages = max_pages
        self._engine = engine
        self._lang = lang
        self._dpi = dpi
        self._render_kwargs = dict(pypdfium2_kwargs or {})
        self._doc: Any = None
        self._open_error: str | None = None
        self._easyocr_reader: Any = None
        #: The value recorded as each OCR chunk's ``ocr_engine``.
        self.engine_name = engine if isinstance(engine, str) else "custom"
        #: Number of pages read with OCR.
        self.n_read = 0
        #: Pages that needed OCR after ``max_pages`` was reached.
        self.over_limit: list[int] = []
        #: ``(page, reason)`` for each page that could not be rendered.
        self.failed: list[tuple[int, str]] = []

    def wants(self, page_number: int, text: str) -> bool:
        """
        Return whether a page is read with OCR.

        Parameters
        ----------
        page_number : int
            Zero-based page index.
        text : str
            The page's text layer, stripped.

        Returns
        -------
        bool

        Raises
        ------
        TypeError
            If a policy callable returns anything but a ``bool``.
        """
        if self._policy == "always":
            return True
        if self._policy == "auto":
            return len(text) < self._min_chars
        decision = self._policy(page_number, text)  # type: ignore[operator]
        if not isinstance(decision, bool):
            raise TypeError(
                "PDFReader: an ocr policy must return a bool; got"
                f" {type(decision).__name__!r} for page {page_number}."
            )
        return decision

    def read(self, page_number: int) -> tuple[str, float | None] | None:
        """
        Return the OCR text of one page and its confidence.

        Parameters
        ----------
        page_number : int
            Zero-based page index.

        Returns
        -------
        tuple of (str, float or None), or None
            The text and the engine's confidence in ``[0.0, 1.0]`` (``None``
            when the engine gives none). ``None`` when ``max_pages`` is
            reached or the page cannot be rendered.

        Raises
        ------
        ImportError
            If pypdfium2 or the engine's library is not installed.
        ValueError
            If pypdfium2 does not accept ``pypdfium2_kwargs``.
        TypeError
            If a custom engine returns something other than a text or a
            ``(text, confidence)`` pair.
        """
        if self._max_pages is not None and self.n_read >= self._max_pages:
            self.over_limit.append(page_number)
            return None
        image = self._render(page_number)
        if image is None:
            return None
        self.n_read += 1
        # Outside _PDFIUM_LOCK: OCR is the slow part and runs in parallel.
        return self._recognise(image)

    def _render(self, page_number: int) -> Any:
        """Return one page as a PIL image, or ``None`` if it cannot be rendered."""
        if self._open_error is not None:
            self.failed.append((page_number, self._open_error))
            return None
        try:
            import pypdfium2  # type: ignore[] # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "pypdfium2 is required for PDFReader with ocr other than 'off'"
                " (it renders the pages). Install it with:\n  pip install pypdfium2"
            ) from exc
        with _PDFIUM_LOCK:
            if self._doc is None:
                try:
                    self._doc = pypdfium2.PdfDocument(
                        str(self._path), password=self._password or None
                    )
                except Exception as exc:  # noqa: BLE001
                    # Broad catch: pypdfium2 raises PdfiumError, OSError and
                    # others for a file it cannot open; each page then keeps
                    # its text layer.
                    self._open_error = _reason(exc)
                    self.failed.append((page_number, self._open_error))
                    return None
            try:
                return self._render_locked(page_number)
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001
                # Broad catch: a damaged page raises PdfiumError, IndexError or
                # MemoryError depending on the file; the page keeps its text
                # layer.
                self.failed.append((page_number, _reason(exc)))
                return None

    def _render_locked(self, page_number: int) -> Any:
        """
        Render one page; the caller holds ``_PDFIUM_LOCK``.

        The image returned owns its pixels. ``PdfBitmap.to_pil`` shares the
        bitmap's buffer for ``L``, ``RGBA`` and ``RGBX`` bitmaps (a
        ``grayscale`` render, for one), and closing the bitmap frees that
        buffer, so the image is copied, or converted, before it is closed.
        """
        page = self._doc[page_number]
        try:
            try:
                bitmap = page.render(scale=self._dpi / 72, **self._render_kwargs)
            except TypeError as exc:
                if not self._render_kwargs:
                    raise
                raise ValueError(
                    "PDFReader: pypdfium2_kwargs is not accepted by"
                    f" pypdfium2's PdfPage.render: {exc}"
                ) from exc
            try:
                image = bitmap.to_pil()
                if image.mode in ("RGB", "L"):
                    return image.copy()
                return image.convert("RGB")
            finally:
                bitmap.close()
        finally:
            page.close()

    def _recognise(self, image: Any) -> tuple[str, float | None]:
        """Run the engine on one image."""
        if self._engine == "tesseract":
            from ._image import _ocr_tesseract  # noqa: PLC0415

            return _ocr_tesseract(image, self._lang)
        if self._engine == "easyocr":
            from ._image import _ocr_easyocr  # noqa: PLC0415

            text, confidence, self._easyocr_reader = _ocr_easyocr(
                image, self._lang, self._easyocr_reader
            )
            return text, confidence
        result = self._engine(image)  # type: ignore[operator]
        if isinstance(result, str):
            return result, None
        if (
            isinstance(result, tuple)
            and len(result) == 2  # noqa: PLR2004
            and isinstance(result[0], str)
            and isinstance(result[1], (int, float))
            and not isinstance(result[1], bool)
            and 0.0 <= result[1] <= 1.0
        ):
            return result[0], float(result[1])
        raise TypeError(
            "PDFReader: an ocr_engine callable must return a str or a"
            f" (str, confidence in [0, 1]) pair; got {result!r:.80}."
        )

    def close(self) -> None:
        """Close the document."""
        if self._doc is not None:
            with _PDFIUM_LOCK:
                self._doc.close()
            self._doc = None


# ---------------------------------------------------------------------------
# PDFReader dataclass
# ---------------------------------------------------------------------------


@dataclass
class PDFReader(DocumentReader):
    r"""
    PDF document reader with pdfminer.six → pypdf cascade.

    Yields one raw chunk per PDF page. Pages that produce no extractable
    text after stripping are silently skipped (logged at DEBUG level).

    Parameters
    ----------
    input_path : pathlib.Path
        Path to the ``.pdf`` file.
    password : str, optional
        Decryption password for encrypted PDFs. Default: ``""`` (none).
    max_file_bytes : int, optional
        Maximum file size in bytes before raising ``ValueError``. Default:
        2 GB.
    prefer_backend : str or None, optional
        Force a specific extraction backend. One of ``"pdfminer"``,
        ``"pypdf"``, or ``None`` (auto: try pdfminer first). Default:
        ``None``.
    pdfminer_kwargs : Mapping or None, optional
        Keyword arguments for ``pdfminer.high_level.extract_pages``, used
        when pdfminer.six reads a page; pypdf ignores them. A mapping under
        ``"laparams"`` is turned into a ``pdfminer.layout.LAParams``, so
        the layout analysis can be set without importing pdfminer; its
        defaults are pdfminer's except ``all_texts=True`` (text inside
        figures is laid out too), which the mapping may override.
        ``password``, ``page_numbers`` and ``maxpages`` are set by the
        reader and are not accepted. ``None`` uses those defaults.
        Default: ``None``.
    pdfminer_ties : {"stable", "pdfminer"}, optional
        How pdfminer.six's layout groups text boxes that are equally far
        apart. ``"stable"``: in the order the boxes were found, so a page
        gives the same text on every read. ``"pdfminer"``: pdfminer.six's
        own order, by memory address, which can change from one read to the
        next; for comparing with pdfminer.six itself. Pages without such
        ties are the same either way. See the Notes. Default: ``"stable"``.
    pdfminer_rotated : {"words", "pdfminer"}, optional
        How text drawn at an angle (a chart's vertical axis label) is read.
        ``"words"``: regrouped into lines in writing order. ``"pdfminer"``:
        pdfminer.six's own lines, one rotated character per line, for
        comparing with pdfminer.six itself. Default: ``"words"``.
    tables : {"off", "auto", "lines"}, optional
        Whether tables become chunks of their own. ``"off"``: a table is part
        of the text of its page, in the order of the layout. ``"lines"``: a
        table with drawn lines is taken out of that text and gives one chunk
        with its ``header`` and a line for each row, cells separated by tabs;
        this needs pdfminer.six. ``"auto"``: as ``"lines"`` where pdfminer.six
        reads the page, else as ``"off"``. See the Notes. Default: ``"off"``.
    ocr : {"off", "auto", "always"} or callable, optional
        Which pages are rendered and read with OCR. ``"off"`` reads the text
        layer only. ``"auto"`` reads a page with OCR when its text layer has
        fewer than ``ocr_min_chars`` characters: scanned pages, slides
        exported as pictures. ``"always"`` reads every page with OCR. A
        callable ``policy(page_number, text) -> bool`` decides per page from
        the zero-based page number and the stripped text layer. The OCR text
        replaces the text layer when it is not empty. Default: ``"off"``.
    ocr_min_chars : int, optional
        Under ``ocr="auto"``, a text layer shorter than this is not trusted.
        Raise it for scans that carry only a page label as text. Default: 1
        (only pages with no text).
    ocr_max_pages : int or None, optional
        Most pages read with OCR per file. Pages past the limit keep their
        text layer and are named in one warning. ``None`` for no limit.
        Default: 64.
    ocr_engine : {"tesseract", "easyocr"} or callable, optional
        OCR engine, as in :class:`ImageReader`, or a callable taking a PIL
        image and returning its text or ``(text, confidence)`` with the
        confidence in ``[0, 1]``. Recorded in each OCR chunk's
        ``ocr_engine`` (``"custom"`` for a callable). Default:
        ``"tesseract"``.
    ocr_lang : str or None, optional
        Language hint for a built-in engine (``"eng"``, ``"eng+deu"`` for
        Tesseract; ``"en"`` for easyocr). Default: ``None``.
    ocr_dpi : int, optional
        Resolution pages are rendered at, from 1 to 1200. Default: 300.
    pypdfium2_kwargs : Mapping or None, optional
        Keyword arguments for pypdfium2's ``PdfPage.render``, which renders
        pages for OCR (for example ``{"grayscale": True}``). ``scale`` is set
        from ``ocr_dpi`` and is not accepted. Default: ``None``.
    chunker : ChunkerBase or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.
    filter_ : FilterBase or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.
    filename_override : str or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.
    default_language : str or None, optional
        Inherited from :class:`~scikitplot.corpus._base.DocumentReader`.

    Attributes
    ----------
    file_type : str
        Class variable. Always ``".pdf"``.
    file_types : list of str
        Class variable. Registered extensions:
        ``[".pdf"]``.

    Raises
    ------
    ValueError
        If ``prefer_backend`` is not a recognised value.
    ValueError
        If the file exceeds ``max_file_bytes``.
    ImportError
        If neither pdfminer.six nor pypdf is installed.

    See Also
    --------
    scikitplot.corpus._readers.ALTOReader : ALTO XML in ZIP reader.
    scikitplot.corpus._readers.ImageReader : OCR reader for raster images.

    Notes
    -----
    **Backend selection:**

    * ``pdfminer.six`` preserves reading order better than pypdf for
      multi-column layouts and PDFs with complex glyph mappings.
    * ``pypdf`` is lighter and faster for simple single-column PDFs.
    * When ``prefer_backend=None``, pdfminer is tried first; if it yields
      no text for a page, pypdf is tried as fallback on that page.

    **Promoted fields in each raw chunk dict:**

    * ``"page_number"`` — zero-based page index (int).
    * ``"section_type"`` — ``SectionType.TEXT``, or ``SectionType.TABLE`` for
      a table.
    * ``"bbox"`` — of a table: its box on the page, in points from the lower
      left corner.

    **Tables:** With ``tables="lines"`` or ``"auto"`` the chunks of a page's
    tables follow the chunk of its text, from the top down. A table is not in
    the text of the page as well, so a search finds each number once. A table
    chunk reads like that of a spreadsheet: ``header``, ``row_start`` and
    ``row_end`` (row numbers; the header begins with row 1). ``table_index``
    counts the tables of the file. ``row_bounds`` says where on the page each
    row from ``row_start`` to ``row_end`` begins and ends, ``column_bounds``
    the same for the columns.

    * The header is the first row. Below a cell over some of the columns, such
      as a year above its quarters, the row with their names belongs to it, and
      below a title over all columns the row whose letters are of another font
      than the rest. It has a line for each of its rows.
    * A table that goes on over a page break gives a chunk for each page, all
      with the same ``table_index`` and the header of the first page. A head
      or foot that both pages have, a small table included, does not end it.
    * A merged cell has its text in its first row and column, and the other
      places it covers are empty. The page of a form with a line around it is
      no cell: its text stays in the text of the page, and a table in it is a
      table of its own.
    * A line break in a cell is a space.
    * Lines between the rows, or around the table, may be missing. Lines (or
      shaded cells) that part the columns are needed in at least one row; else
      two columns are one. A merged cell at a side without a line is not seen.
      Rows without a line between them are told by the order in which the file
      draws the cells: if it draws them column by column, they are one row.
    * A table that is turned on its page is read in its own direction;
      ``rotation`` is the angle.
    * What may be something else stays in the text of the page: a chart, a
      drawing with boxes, words on coloured grounds, a grid with text in one
      row or one column, one with more merged cells than others, and one next
      to which a row goes on without lines. The log says why (level
      ``DEBUG``).
    * A page that is read with OCR gives its text only, and so does one that
      only pypdf can read; with ``"lines"`` a warning names the second kind.

    **Scanned pages (OCR):** A PDF of scanned pages has no text layer, and
    one exported from slides may carry only page labels. With ``ocr="auto"``
    such pages are rendered with pypdfium2 (``pip install pypdfium2``) and
    read by the OCR engine. A chunk read with OCR carries ``ocr_engine`` and,
    from the built-in engines, ``confidence``. OCR takes about one to two
    seconds per page at 300 dpi with Tesseract, hence ``ocr_max_pages``. With
    ``ocr="off"`` a file whose pages hold no text gives one warning that
    names the option. The images a page lists as resources are not used: a
    page can list images it does not draw. PDFium is not thread-safe, so
    readers running in parallel threads (``CorpusBuilder(max_workers=...)``)
    render one page at a time; the OCR engine runs in parallel.

    **Reproducible text:** The same file and settings give the same text for
    every page on every read. pdfminer.six orders text boxes that are
    equally far apart by their address in memory, so a page with many such
    boxes (a figure with repeated labels, a grid) could come out in a
    different order on another read; the reader breaks those ties by the
    order in which the boxes were found. Pages without ties, and pdfminer's
    grouping of boxes into columns, are as pdfminer.six lays them out.
    ``pdfminer_ties="pdfminer"`` reads in pdfminer.six's own order instead.
    ``pdfminer_kwargs={"laparams": {"boxes_flow": None}}`` orders the boxes
    by position without grouping them into columns: reproducible either way.

    **Text inside figures:** Design and presentation tools often draw text
    inside form XObjects, which pdfminer.six lays out as figures. The reader
    reads that text with pdfminer.six too (finding CX-47): after the page's
    own text, each figure where it is drawn, nested figures included, with
    the same reproducible grouping. ``pdfminer_kwargs={"laparams":
    {"all_texts": False}}`` skips the layout analysis inside figures; their
    characters are then joined as ``pdfminer.high_level.extract_text`` does.

    **Encrypted PDFs:** Supply ``password`` when constructing the reader.
    If the password is wrong, affected pages are skipped with a warning.

    Examples
    --------
    Default usage (auto backend):

    >>> from pathlib import Path
    >>> reader = PDFReader(input_path=Path("paper.pdf"))
    >>> docs = list(reader.get_documents())
    >>> print(f"Extracted {len(docs)} chunks from {reader.file_name}")

    Encrypted PDF with forced pypdf backend:

    >>> reader = PDFReader(
    ...     input_path=Path("secure.pdf"),
    ...     password="hunter2",
    ...     prefer_backend="pypdf",
    ... )
    >>> docs = list(reader.get_documents())

    Tables as chunks of their own, with the header on each:

    >>> reader = PDFReader(input_path=Path("report.pdf"), tables="auto")
    >>> documents = list(reader.get_documents())  # doctest: +SKIP
    >>> tables = [d for d in documents if "header" in d.metadata]  # doctest: +SKIP
    >>> [line.split("\t") for line in tables[0].text.split("\n")]  # doctest: +SKIP
    [['Region', 'Units'], ['North', '120']]

    Research PDF with provenance:

    >>> from scikitplot.corpus._base import DocumentReader
    >>> from scikitplot.corpus._schema import SourceType
    >>> reader = DocumentReader.create(
    ...     Path("arxiv_paper.pdf"),
    ...     source_type=SourceType.RESEARCH,
    ...     doi="10.1038/s41586-021-00099-z",
    ... )
    >>> docs = list(reader.get_documents())
    """

    # BUG-03 fix: file_type removed — file_types is the canonical
    # registration mechanism. Defining both caused __init_subclass__
    # to silently ignore file_type (file_types wins).
    file_types: ClassVar[list[str] | None] = [".pdf"]

    _VALID_BACKENDS: ClassVar[tuple[str, ...]] = ("pdfminer", "pypdf", "custom")

    _VALID_PDFMINER_TIES: ClassVar[tuple[str, ...]] = ("stable", "pdfminer")
    _VALID_PDFMINER_ROTATED: ClassVar[tuple[str, ...]] = ("words", "pdfminer")

    # extract_pages arguments the reader passes itself. maxpages is among
    # them because the reader reads every page and may open the file again.
    _PDFMINER_RESERVED: ClassVar[frozenset[str]] = frozenset(
        {"password", "page_numbers", "maxpages"}
    )

    password: str = field(default="")
    """Decryption password for encrypted PDFs. Empty string means unencrypted."""

    max_text_chars_per_byte: float | None = field(default=50)
    """Most characters of text per byte of the file (floor: 1 Mi characters).

    Default: 50; ``None``: no ratio limit. See
    :attr:`~scikitplot.corpus._base.DocumentReader.max_text_chars_per_byte`.
    """

    max_file_bytes: int = field(default=_PDF_DEFAULT_MAX_FILE_BYTES)
    """Maximum file size in bytes. Default: 2 GB."""

    max_text_chars: int | None = field(default=256 * 1024 * 1024)
    """Most characters of text one file yields; ``None``: no limit. Default: 256 Mi.

    Content streams are compressed and pages may share one, so a few
    kilobytes can yield millions of characters per page. Enforced by
    :class:`~scikitplot.corpus._base.DocumentReader` with ``on_text_limit``.
    """

    prefer_backend: str | None = field(default=None)
    """
    Force a specific extraction backend. One of ``"pdfminer"``, ``"pypdf"``,
    ``"custom"``, or ``None`` (auto: try pdfminer first, pypdf fallback).
    Default: ``None``.

    When ``"custom"``, :attr:`custom_extractor` **must** be provided.
    """

    pdfminer_kwargs: Mapping[str, Any] | None = field(default=None)
    """
    Keyword arguments for ``pdfminer.high_level.extract_pages``; ``None``
    uses pdfminer's defaults. Default: ``None``.
    """

    pdfminer_ties: str = field(default="stable")
    pdfminer_rotated: str = field(default="words")
    """
    ``"words"`` (rotated text regrouped in writing order) or ``"pdfminer"``
    (pdfminer.six's own lines). Default: ``"words"``.
    """
    """
    ``"stable"`` (same text on every read) or ``"pdfminer"`` (pdfminer.six's
    own order of equally distant text boxes). Default: ``"stable"``.
    """

    ocr: str | Callable[[int, str], bool] = field(default="off")
    """
    Which pages are read with OCR: ``"off"``, ``"auto"`` (pages whose text
    layer has fewer than :attr:`ocr_min_chars` characters), ``"always"``, or
    ``policy(page_number, text) -> bool``. Default: ``"off"``.
    """

    coverage_min_chars: int = field(default=10)
    """A page whose text has fewer non-space characters than this counts as
    *empty* in ``reader.coverage`` (it is still yielded): a scanned page
    that carries only a printed page number. Default: ``10``."""

    coverage_warn_share: float = field(default=0.8)
    """Share of pages without text (or unreadable) above which a read logs
    one coverage warning, such as for a PDF of scanned pages that still
    carry printed page numbers. Higher than the archive default (0.5): a
    short document with a cover and a blank page is common. After a read,
    ``reader.coverage`` holds the counts (:class:`ReadCoverage`).
    Default: ``0.8``."""

    ocr_min_chars: int = field(default=1)
    """Under ``ocr="auto"``, the text layer length below which OCR runs. Default: 1."""

    ocr_max_pages: int | None = field(default=64)
    """Most pages read with OCR per file; ``None`` for no limit. Default: 64."""

    ocr_engine: str | Callable[[Any], Any] = field(default="tesseract")
    """``"tesseract"``, ``"easyocr"``, or ``engine(image)``. Default: ``"tesseract"``."""

    ocr_lang: str | None = field(default=None)
    """Language hint for a built-in OCR engine. Default: ``None``."""

    ocr_dpi: int = field(default=300)
    """Resolution pages are rendered at for OCR, 1 to 1200. Default: 300."""

    pypdfium2_kwargs: Mapping[str, Any] | None = field(default=None)
    """
    Keyword arguments for pypdfium2's ``PdfPage.render``, used for OCR;
    ``scale`` is set from :attr:`ocr_dpi`. Default: ``None``.
    """

    tables: str = field(default="off")
    """
    ``"off"`` (a table is part of the text of its page), ``"lines"`` (a table
    with drawn lines is a chunk of its own; needs pdfminer.six) or ``"auto"``
    (``"lines"`` where pdfminer.six reads the page). Default: ``"off"``.
    """

    # BUG-08/09 fix: custom_extractor and custom_extractor_kwargs are
    # inherited from DocumentReader. Redeclaring them here changed the
    # dataclass __init__ field order (subclass fields come after base fields
    # in MRO but re-declaration moved them to the subclass position). Removed.

    def __post_init__(self) -> None:
        """Validate PDF reader constructor fields.

        Raises
        ------
        ValueError
            If ``prefer_backend`` is not in
            ``{"pdfminer", "pypdf", "custom", None}``.
        ValueError
            If ``prefer_backend="custom"`` but ``custom_extractor`` is
            ``None``.
        TypeError
            If ``custom_extractor`` is not callable (and not ``None``).
        ValueError
            If ``max_file_bytes <= 0``.
        TypeError
            If ``pdfminer_kwargs`` is not a mapping with ``str`` keys (and
            not ``None``).
        ValueError
            If an ``ocr`` field is outside its documented values.
        TypeError
            If ``ocr_lang`` is not a ``str`` or ``None``, or
            ``pypdfium2_kwargs`` is not a mapping with ``str`` keys.
        ValueError
            If ``pypdfium2_kwargs`` holds ``scale``.
        ValueError
            If ``pdfminer_kwargs`` holds an argument the reader sets itself.
        ValueError
            If ``pdfminer_ties`` is not ``"stable"`` or ``"pdfminer"``, or
            ``pdfminer_rotated`` is not ``"words"`` or ``"pdfminer"``.
        ValueError
            If ``tables`` is not ``"off"``, ``"auto"`` or ``"lines"``, or is
            ``"lines"`` together with ``prefer_backend="pypdf"`` or
            ``pdfminer_ties="pdfminer"``.
        """
        super().__post_init__()
        if (
            self.prefer_backend is not None
            and self.prefer_backend not in self._VALID_BACKENDS
        ):
            raise ValueError(
                f"PDFReader: prefer_backend must be one of"
                f" {self._VALID_BACKENDS} or None;"
                f" got {self.prefer_backend!r}."
            )
        if self.prefer_backend == "custom" and self.custom_extractor is None:
            raise ValueError(
                "PDFReader: prefer_backend='custom' requires a "
                "'custom_extractor' callable.  Pass one via "
                "custom_extractor=my_fn, or choose a built-in backend."
            )
        if self.custom_extractor is not None and not callable(self.custom_extractor):
            raise TypeError(
                f"PDFReader: custom_extractor must be callable or None; "
                f"got {type(self.custom_extractor).__name__!r}."
            )
        # The base-class DocumentReader._iter_raw_chunks treats any non-None
        # custom_extractor as Strategy 0 (highest priority) and dispatches to
        # it before get_raw_chunks is called.  Clear the field for every
        # backend other than 'custom' so the base class never sees it.
        if self.prefer_backend != "custom" and self.custom_extractor is not None:
            self.custom_extractor = None
        if self.max_file_bytes <= 0:
            raise ValueError(
                f"PDFReader: max_file_bytes must be > 0; got {self.max_file_bytes!r}."
            )
        if self.pdfminer_kwargs is not None:
            if not (
                isinstance(self.pdfminer_kwargs, Mapping)
                and all(isinstance(key, str) for key in self.pdfminer_kwargs)
            ):
                raise TypeError(
                    "PDFReader: pdfminer_kwargs must be a mapping of"
                    " pdfminer.high_level.extract_pages argument names to"
                    f" values, or None; got {self.pdfminer_kwargs!r}."
                )
            reserved = sorted(
                self._PDFMINER_RESERVED.intersection(self.pdfminer_kwargs)
            )
            if reserved:
                raise ValueError(
                    f"PDFReader: pdfminer_kwargs must not hold {reserved}; the"
                    " reader sets these arguments itself."
                )

        if self.pdfminer_ties not in self._VALID_PDFMINER_TIES:
            raise ValueError(
                f"PDFReader: pdfminer_ties must be one of"
                f" {list(self._VALID_PDFMINER_TIES)}; got {self.pdfminer_ties!r}."
            )
        self.coverage_warn_share = _valid_warn_share(
            self.coverage_warn_share, "PDFReader"
        )
        if not _is_positive_int(self.coverage_min_chars):
            raise ValueError(
                "PDFReader: coverage_min_chars must be a positive int;"
                f" got {self.coverage_min_chars!r}."
            )
        if self.pdfminer_rotated not in self._VALID_PDFMINER_ROTATED:
            raise ValueError(
                f"PDFReader: pdfminer_rotated must be one of"
                f" {list(self._VALID_PDFMINER_ROTATED)}; got {self.pdfminer_rotated!r}."
            )
        self._validate_tables()
        self._validate_ocr()

    def _validate_tables(self) -> None:
        """Validate :attr:`tables`; see :meth:`__post_init__`."""
        if self.tables not in _TABLES:
            raise ValueError(
                f"PDFReader: tables must be one of {_TABLES}; got {self.tables!r}."
            )
        hidden_by = self._hides_lines()
        if self.tables == "lines" and hidden_by:
            raise ValueError(
                "PDFReader: tables='lines' needs the lines and the drawing order"
                f" that pdfminer.six reads; {hidden_by} does not give them."
                " Pass tables='auto' to read such a file without its tables."
            )

    def _hides_lines(self) -> str | None:
        """Return the setting with which no lines are read, or ``None``."""
        for name, value in (("prefer_backend", "pypdf"), ("pdfminer_ties", "pdfminer")):
            if getattr(self, name) == value:
                return f"{name}={value!r}"
        return None

    def _validate_ocr(self) -> None:
        """Validate the OCR fields; see :meth:`__post_init__`."""
        if not (callable(self.ocr) or self.ocr in _OCR_POLICIES):
            raise ValueError(
                f"PDFReader: ocr must be one of {_OCR_POLICIES} or a callable"
                f" (page_number, text) -> bool; got {self.ocr!r}."
            )
        if not (callable(self.ocr_engine) or self.ocr_engine in _OCR_ENGINES):
            raise ValueError(
                f"PDFReader: ocr_engine must be one of {_OCR_ENGINES} or a"
                f" callable taking an image; got {self.ocr_engine!r}."
            )
        if not _is_positive_int(self.ocr_min_chars):
            raise ValueError(
                "PDFReader: ocr_min_chars must be a positive int;"
                f" got {self.ocr_min_chars!r}."
            )
        if self.ocr_max_pages is not None and not _is_positive_int(self.ocr_max_pages):
            raise ValueError(
                "PDFReader: ocr_max_pages must be a positive int or None;"
                f" got {self.ocr_max_pages!r}."
            )
        if not (_is_positive_int(self.ocr_dpi) and self.ocr_dpi <= _OCR_MAX_DPI):
            raise ValueError(
                f"PDFReader: ocr_dpi must be an int from 1 to {_OCR_MAX_DPI};"
                f" got {self.ocr_dpi!r}."
            )
        if self.ocr_lang is not None and not isinstance(self.ocr_lang, str):
            raise TypeError(
                f"PDFReader: ocr_lang must be a str or None; got {self.ocr_lang!r}."
            )
        if self.pypdfium2_kwargs is not None:
            if not (
                isinstance(self.pypdfium2_kwargs, Mapping)
                and all(isinstance(key, str) for key in self.pypdfium2_kwargs)
            ):
                raise TypeError(
                    "PDFReader: pypdfium2_kwargs must be a mapping of pypdfium2"
                    " PdfPage.render argument names to values, or None;"
                    f" got {self.pypdfium2_kwargs!r}."
                )
            reserved = sorted(_PYPDFIUM2_RESERVED.intersection(self.pypdfium2_kwargs))
            if reserved:
                raise ValueError(
                    f"PDFReader: pypdfium2_kwargs must not hold {reserved}; the"
                    " reader sets the scale from ocr_dpi."
                )

    # ------------------------------------------------------------------
    # DocumentReader contract
    # ------------------------------------------------------------------

    def get_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Yield one raw chunk dict per PDF page, and per table on it.

        When ``prefer_backend="custom"`` and :attr:`custom_extractor` is
        set, delegates entirely to the extractor callable and normalises
        its return value via
        :func:`~scikitplot.corpus._readers._custom.normalize_extractor_output`.
        Otherwise, attempts pdfminer.six first; falls back to pypdf on
        pages where pdfminer returns no text.  Pages with no extractable
        text are skipped.

        A page no backend can read is skipped, and the skipped pages are
        named in one warning after the last page. A file whose pages are
        read but hold no text (scanned images) gives no chunk and one
        warning.

        Yields
        ------
        dict
            Keys:

            ``"text"``
                Page text with whitespace preserved from the PDF layout.
            ``"section_type"``
                :attr:`~scikitplot.corpus._schema.SectionType.TEXT`, or
                :attr:`~scikitplot.corpus._schema.SectionType.TABLE`.
            ``"page_number"``
                Zero-based page index (promoted to first-class field).
            ``"header"``, ``"row_start"``, ``"row_end"``, ``"table_index"``, ...
                Of a table; see the class's Notes.

        Raises
        ------
        ValueError
            If the file exceeds ``max_file_bytes``.
        ValueError
            If no backend can read any page: the file is not a complete
            PDF, or it is encrypted and ``password`` is wrong.
        ValueError
            If pdfminer.six does not accept ``pdfminer_kwargs``.
        ImportError
            If neither pdfminer.six nor pypdf is installed (built-in path).
        ImportError
            If ``ocr`` is not ``"off"``, a page needs OCR, and pypdfium2 or
            the engine's library is not installed.
        ImportError
            If ``tables`` is ``"lines"`` and pdfminer.six is not installed.
        RuntimeError
            If ``prefer_backend="custom"`` and the extractor raises.
        """
        # ── Custom extractor path ──────────────────────────────────────
        if self.prefer_backend == "custom":
            yield from self._iter_custom_extractor_chunks()
            return

        file_size = self.input_path.stat().st_size
        if file_size > self.max_file_bytes:
            raise ValueError(
                f"PDFReader: {self.file_name} is {file_size:,} bytes, which"
                f" exceeds max_file_bytes={self.max_file_bytes:,}."
                f" Increase max_file_bytes or split the PDF before ingestion."
            )

        # The page count tells a page that failed from the end of the file.
        n_pages = self._count_pages() or None
        if n_pages is None:
            logger.warning(
                "PDFReader: could not determine page count for %s."
                " Reading page by page until a page cannot be read.",
                self.file_name,
            )

        logger.info(
            "PDFReader: opening %s (%s page(s), backend=%s, ocr=%s).",
            self.file_name,
            "unknown" if n_pages is None else n_pages,
            self.prefer_backend or "auto",
            self.ocr if isinstance(self.ocr, str) else "custom",
        )

        pages_yielded = 0
        unreadable: list[int] = []
        coverage = ReadCoverage(unit="page")
        self.coverage = coverage
        pages = _PageTexts(
            self.input_path,
            self.password,
            self.prefer_backend,
            self.pdfminer_kwargs,
            self.pdfminer_ties,
            pdfminer_rotated=self.pdfminer_rotated,
            tables="off" if self._hides_lines() else self.tables,
        )
        n_tables = 0
        ocr = self._page_ocr()
        try:
            for page_idx in itertools.count() if n_pages is None else range(n_pages):
                text = pages.text(page_idx)
                if text is None:
                    if n_pages is None:
                        # Without a count, the first such page is the end.
                        break
                    unreadable.append(page_idx)
                    coverage.skip("unreadable")
                    continue
                chunks = self._page_chunks(page_idx, text, pages.tables, ocr)
                if not chunks:
                    coverage.empty += 1
                    logger.debug(
                        "PDFReader: page %d of %s has no extractable text; skipping.",
                        page_idx,
                        self.file_name,
                    )
                    continue
                yield from chunks
                pages_yielded += 1
                n_tables += sum("table_index" in chunk for chunk in chunks)
                n_chars = sum(
                    not ch.isspace() for chunk in chunks for ch in chunk["text"]
                )
                if n_chars < self.coverage_min_chars:
                    coverage.empty += 1
                else:
                    coverage.read += 1
        finally:
            # Also reached when the consumer stops early.
            pages.close()
            if ocr is not None:
                ocr.close()

        self._report(pages, ocr, unreadable, n_pages, pages_yielded)

        logger.info(
            "PDFReader: finished %s -- %d of %d page(s) read yielded text;"
            " %d table chunk(s).",
            self.file_name,
            pages_yielded,
            pages.n_read,
            n_tables,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _report(
        self,
        pages: _PageTexts,
        ocr: _PageOcr | None,
        unreadable: list[int],
        n_pages: int | None,
        pages_yielded: int,
    ) -> None:
        """
        Raise for a file no page was read from; warn about what was skipped.

        Raises
        ------
        ValueError
            If no backend read any page and a backend reported why.
        """

        errors = "; ".join(pages.errors())
        if pages.n_read == 0 and errors:
            raise ValueError(
                f"PDFReader: cannot read {self.file_name}: no backend could read"
                f" a page ({errors}). Check that the file is a complete PDF and,"
                " if it is encrypted, that 'password' is right."
            )
        if unreadable:
            logger.warning(
                "PDFReader: %d of %d page(s) of %s could not be read and are"
                " skipped (pages %s; %s).",
                len(unreadable),
                n_pages,
                self.file_name,
                _page_ranges(unreadable),
                errors or "no backend reported a reason",
            )
        if pages.without_tables:
            # With "auto" the caller asked for this; with "lines" it is a loss.
            logger.log(
                logging.INFO if self.tables == "auto" else logging.WARNING,
                "PDFReader: no table could be looked for on %d page(s) of %s"
                " (pages %s): only pypdf could read them. Tables on them are"
                " in the text of the page.",
                len(pages.without_tables),
                self.file_name,
                _page_ranges(pages.without_tables),
            )
        if ocr is not None:
            self._warn_ocr(ocr)
        coverage = getattr(self, "coverage", None)
        if (
            pages_yielded
            and isinstance(coverage, ReadCoverage)
            and coverage.is_poor(self.coverage_warn_share)
        ):
            # Some pages have text and most do not: scanned pages that still
            # carry a printed page number (CX-49). No page at all is the
            # warning below.
            hint = (
                " They are probably scanned images; pass ocr='auto' to read"
                " them with OCR."
                if ocr is None
                else ""
            )
            logger.warning(
                "PDFReader: most pages of %s have no extractable text: %s.%s",
                self.file_name,
                coverage.summary(),
                hint,
            )
        if pages.n_read and pages_yielded == 0:
            logger.warning(
                "PDFReader: none of the %d page(s) read from %s has extractable text%s",
                pages.n_read,
                self.file_name,
                (
                    ". The file probably holds scanned images; pass ocr='auto'"
                    " to read them with OCR."
                    if ocr is None
                    else ", with OCR as configured."
                ),
            )

    def _page_ocr(self) -> _PageOcr | None:
        """Return the OCR of this read, or ``None`` when ``ocr="off"``."""
        if self.ocr == "off":
            return None
        return _PageOcr(
            self.input_path,
            self.password,
            policy=self.ocr,
            min_chars=self.ocr_min_chars,
            max_pages=self.ocr_max_pages,
            engine=self.ocr_engine,
            lang=self.ocr_lang,
            dpi=self.ocr_dpi,
            pypdfium2_kwargs=self.pypdfium2_kwargs,
        )

    def _page_chunks(
        self,
        page_idx: int,
        text: str,
        tables: list[dict[str, Any]],
        ocr: _PageOcr | None,
    ) -> list[dict[str, Any]]:
        """
        Return the raw chunks of one page: its text, if any, then its tables.

        The OCR text replaces the text layer, tables included, when the policy
        asks for OCR and OCR finds text; otherwise the text layer is kept.
        """
        stripped = text.strip()
        chunk: dict[str, Any] = {
            "text": stripped,
            # raw_text: backend extraction result before leading/trailing
            # whitespace removal -- preserves original page boundary spacing
            # for before/after comparison against the normalised form.
            "raw_text": text,
            "section_type": SectionType.TEXT.value,
            "page_number": page_idx,
        }
        if ocr is not None:
            layer = "\n".join([stripped, *(table["text"] for table in tables)])
            result = ocr.read(page_idx) if ocr.wants(page_idx, layer.strip()) else None
            if result is not None and result[0].strip():
                ocr_text, confidence = result
                chunk["text"] = ocr_text.strip()
                chunk["raw_text"] = ocr_text
                chunk["ocr_engine"] = ocr.engine_name
                if confidence is not None:
                    chunk["confidence"] = round(confidence, 4)
                tables = []
        chunks = [chunk] if chunk["text"] else []
        return chunks + [{**table, "page_number": page_idx} for table in tables]

    def _warn_ocr(self, ocr: _PageOcr) -> None:
        """Warn about pages OCR was asked for and did not read."""
        if ocr.over_limit:
            logger.warning(
                "PDFReader: %d more page(s) of %s needed OCR after"
                " ocr_max_pages=%d was reached (pages %s); their text layer is"
                " used. Pass ocr_max_pages=None to read them all.",
                len(ocr.over_limit),
                self.file_name,
                self.ocr_max_pages,
                _page_ranges(ocr.over_limit),
            )
        if ocr.failed:
            logger.warning(
                "PDFReader: %d page(s) of %s could not be rendered for OCR"
                " (pages %s; %s); their text layer is used.",
                len(ocr.failed),
                self.file_name,
                _page_ranges([index for index, _ in ocr.failed]),
                ocr.failed[0][1],
            )

    def _count_pages(self) -> int | None:
        """Return total page count using the best available backend."""
        if self.prefer_backend == "pypdf":
            return _count_pdf_pages_pypdf(self.input_path, self.password)
        count = _count_pdf_pages_pdfminer(self.input_path, self.password)
        if count is None:
            count = _count_pdf_pages_pypdf(self.input_path, self.password)
        return count
