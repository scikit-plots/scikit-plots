# scikitplot/corpus/_readers/_zip.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
scikitplot.corpus._readers._zip
===============================

Generic ZIP archive reader for the corpus pipeline.

:class:`ZipReader` transparently extracts a ZIP file and dispatches each
member file to the appropriate registered reader by extension.  It is the
"any-archive-to-any-reader" bridge: instead of forcing the caller to
choose between :class:`ALTOReader` (which only handles ALTO XML zips) and
the ``_archive_handler`` + ``CorpusBuilder`` path, :class:`ZipReader`
handles *any* ZIP containing *any* mix of supported media.

Why this reader exists:

The previous state of the codebase had a gap:

* :class:`ALTOReader` registers on ``".zip"`` but only handles ALTO XML.
* :class:`CorpusBuilder._ingest_archive` handles general ZIPs but is only
  accessible through the builder API.
* :meth:`DocumentReader.create` had no way to dispatch a plain ``.zip``
  file containing PDFs, audio files, or images.

:class:`ZipReader` closes that gap.  When ``DocumentReader.create("corpus.zip")``
is called, the registry now returns :class:`ZipReader` (it overrides
:class:`ALTOReader` for ``".zip"``).  An ALTO page among the members is read
with ALTO's layout by :class:`XMLReader` (CX-43), and members are read in
natural order of their paths (CX-45), so an archive of ALTO pages gives its
text in page order. :class:`ALTOReader` remains available for its extra
options (``granularity``; a page number from the archive position).

Design invariants:

* **ZipSlip prevention** — every extracted path is checked against the
  destination directory via ``path.resolve().relative_to(dest.resolve())``.
* **Bomb prevention** — configurable ``max_files`` and ``max_total_bytes``
  limits with early rejection before extraction begins.
* **Nested archives** — ZIPs inside ZIPs are *not* recursed automatically.
  An inner ``.zip`` is treated as a regular file and dispatched to the
  registry (which will return another :class:`ZipReader`, effectively
  recursing one level at a time).
* **Symlink rejection** — symbolic links inside ZIP entries are skipped.
* **Extract, then read** — every selected member is extracted before any
  is read, so a member's reader finds the files stored beside it (a video's
  subtitle file): the same files give the same chunks from a folder, a zip
  or a tar (CX-55).
* **One member per name** — the last copy of a name wins, letter case
  ignored, so the result is the same on a case-insensitive file system;
  earlier copies are skipped (``"duplicate"``).
* **Hidden-file filtering** — members starting with ``"."`` or inside
  ``__MACOSX`` / ``__pycache__`` are excluded.
* **Caller owns cleanup** — extracted files are written to a temporary
  directory that is deleted when the reader's context exits (or when
  ``close()`` is called).  In normal iterator usage, cleanup happens when
  ``get_documents()`` returns.

Python compatibility:

Python 3.8-3.15.  Zero optional dependencies — ``zipfile`` is stdlib.
"""  # noqa: D205, D400

from __future__ import annotations

import contextvars
import errno
import logging
import math
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generator, Optional  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    #: A member chosen for extraction: ``(name, declared size, target,
    #: extension, handle)``; the handle is what the format opens it by.
    _Selected = tuple[str, int, Path, str, Any]

from .._archive_handler import zip_members
from .._base import (
    _TEXT_RATIO_FLOOR,
    COVERAGE_WARN_SHARE,
    DocumentReader,
    ReadCoverage,
    _valid_warn_share,
)
from .._schema import SectionType  # noqa: F401

logger = logging.getLogger(__name__)

__all__ = [
    "ArchiveBudgetError",
    "ArchiveNestingError",
    "ZipReader",
]

#: Maximum archive nesting depth (zip-in-zip-in-…) processed before refusing,
#: to bound recursion from a nested-archive bomb / zip quine (CORPUS-ARC-002).
DEFAULT_MAX_ARCHIVE_DEPTH = 8

#: Shared archive-nesting context ``(depth, max_depth)`` propagated through the
#: synchronous re-dispatch of nested archives: ``(depth, max_depth, budget)``.
#: ``None`` marks the top level, where the cap is taken from the top reader's
#: ``max_depth`` and the extraction budget from its size, and both are then
#: shared with every nested level (*global* bounds, not per-reader). Deliberately not
#: annotated with a subscripted generic — that is Python 3.9+ only.
_archive_ctx = contextvars.ContextVar("_scikitplot_corpus_archive_ctx", default=None)


class ArchiveNestingError(ValueError):
    """Raised when archive nesting exceeds ``max_depth`` (nested-archive bomb).

    A subclass of :class:`ValueError` (so existing handlers still catch it), but
    distinct so per-member error handling re-raises it and aborts the whole
    archive rather than skipping a single member (CORPUS-ARC-002).
    """


class ArchiveBudgetError(ValueError):
    """Raised when the members of an archive tree inflate past its extraction budget.

    The budget belongs to the top-level archive and is shared by every
    archive nested in it, so a small file cannot extract more through
    nesting than it could directly. Like :class:`ArchiveNestingError`, it
    aborts the whole tree instead of skipping one member (CX-41). With
    ``on_text_limit="truncate"`` the top-level reader ends the archive with
    a warning instead, keeping what it has read.
    """


@dataclass
class _ExtractBudget:
    """Bytes the whole archive tree may still extract, and how messages name the limit."""

    remaining: int
    described: str


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Default maximum number of files inside a ZIP.
_DEFAULT_MAX_FILES: int = 10_000
#: Most bytes one character of text takes in any Unicode encoding: members
#: are extracted up to this many bytes for each character the ratio limit
#: allows, so plain text refused at extraction would be refused as text too.
_MAX_BYTES_PER_CHAR: int = 4

#: Default maximum cumulative uncompressed size in bytes (2 GB).
_DEFAULT_MAX_TOTAL_BYTES: int = 2 * 1024 * 1024 * 1024

#: Path components that trigger member exclusion.
_SKIP_PARTS: frozenset[str] = frozenset({"__pycache__", "__MACOSX"})


_DIGITS = re.compile(r"(\d+)")


def _natural_key(name: str) -> tuple[tuple[tuple[int, int, str], ...], str]:
    """
    Sort key that orders member paths as a person reads them.

    Parameters
    ----------
    name : str
        Member path inside the archive.

    Returns
    -------
    tuple
        Per path component, digit runs compared as numbers and other text
        case-insensitively; the path itself last, so the order is total and
        the same on every system.

    Examples
    --------
    >>> sorted(["p10.xml", "p2.xml", "P1.xml", "2.xml"], key=_natural_key)
    ['2.xml', 'P1.xml', 'p2.xml', 'p10.xml']
    """
    parts = tuple(
        (0, int(piece), "") if piece.isdigit() else (1, 0, piece.casefold())
        for component in name.split("/")
        for piece in _DIGITS.split(component)
        if piece
    )
    return parts, name


def _should_skip(member_path: str) -> bool:
    """
    Return ``True`` if the ZIP member should be excluded.

    Parameters
    ----------
    member_path : str
        Relative path of the archive member (forward-slash separated).

    Returns
    -------
    bool
        ``True`` if any path component starts with ``"."`` or is in
        :data:`_SKIP_PARTS`.
    """
    parts = Path(member_path).parts
    return any(part.startswith(".") or part in _SKIP_PARTS for part in parts)


def _is_within(child: Path, parent: Path) -> bool:
    """
    ZipSlip guard: confirm *child* is inside *parent*.

    Parameters
    ----------
    child : Path
        Resolved path of the extracted member.
    parent : Path
        Resolved destination directory.

    Returns
    -------
    bool
        ``True`` when *child* is a descendant of *parent*.
    """
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


#: errno values meaning a path's name itself is unusable on this file system.
_NAME_ERRNOS = frozenset({errno.ENAMETOOLONG, errno.EINVAL, errno.EILSEQ})
#: Windows error codes for an invalid name (123) and a path too long (206).
_NAME_WINERRORS = frozenset({123, 206})


def _is_name_error(exc: OSError) -> bool:
    """
    Return ``True`` when *exc* says a path's name cannot exist on this file system.

    A name too long, with a character the file system forbids, or not
    encodable; not a full disk, a missing permission or other faults.
    """
    return (
        exc.errno in _NAME_ERRNOS or getattr(exc, "winerror", None) in _NAME_WINERRORS
    )


def _archive_relative(text: str, extract_dir: Path, archive_name: str) -> str:
    """
    Replace the temporary extraction directory in *text* with the archive.

    Parameters
    ----------
    text : str
        A message that may name an extracted member by its temporary path,
        such as a member reader's exception text.
    extract_dir : Path
        The temporary directory the members were extracted into.
    archive_name : str
        The archive's display name.

    Returns
    -------
    str
        *text* with every path under *extract_dir* replaced by
        ``<archive_name>/<member>``, so ``/tmp/skplt_zip_x1y2/a/b.png`` reads
        ``docs.zip/a/b.png``. On Windows the member's backslashes, single or
        doubled by ``repr()``, become ``/``. The same archive gives the same
        message on every run.

    Notes
    -----
    Both the directory as created and its resolved form are replaced: on
    some systems the temporary directory is reached through a symbolic
    link (macOS ``/var`` -> ``/private/var``), and members are extracted to
    resolved paths. The longer form is replaced first so the shorter one
    cannot match inside it.
    """
    import os  # noqa: PLC0415
    import re  # noqa: PLC0415

    windows = os.sep == "\\"
    forms = set()
    for root in {str(extract_dir), str(extract_dir.resolve())}:
        forms.add((root, os.sep))
        forms.add((root, "/"))
        if windows:
            # repr() of a Windows path doubles each backslash.
            forms.add((root.replace("\\", "\\\\"), "\\\\"))

    def member(match: re.Match) -> str:
        tail = match.group(1)
        if windows:
            tail = tail.replace("\\\\", "/").replace("\\", "/")
        return f"{archive_name}/{tail}"

    for root, sep in sorted(forms, key=lambda f: len(f[0]), reverse=True):
        text = re.sub(re.escape(root + sep) + r"([^'\"\s]*)", member, text)
    return text


# ===========================================================================
# ZipReader
# ===========================================================================


@dataclass
class ZipReader(DocumentReader):
    r"""
    Generic ZIP archive reader — dispatches each member to its natural reader.

    Extracts all supported members from a ``.zip`` archive into a temporary
    directory, then calls :meth:`DocumentReader.create` on each file.
    Documents from all members are yielded in a single stream.

    This reader intentionally overrides :class:`ALTOReader`\'s ``".zip"``
    registration.  To use :class:`ALTOReader` directly, instantiate it
    explicitly.

    Parameters
    ----------
    input_path : pathlib.Path
        Path to the ``.zip`` archive.
    max_files : int, optional
        Maximum number of files allowed in the archive.  Archives
        exceeding this limit raise :exc:`ValueError` before extraction
        begins.  Default: 10,000.
    max_total_bytes : int, optional
        Maximum cumulative uncompressed size.  Extraction halts if this
        limit is exceeded (zip-bomb prevention).  Default: 2 GB.
    max_text_chars : int or None, optional
        Most characters of text the archive may yield, over all members.
        Default: 256 Mi; ``None``: no limit.
    max_text_chars_per_byte : float or None, optional
        Most characters of text per byte of the archive on disk: the limit
        is the smaller of ``max_text_chars`` and
        ``max(max_text_chars_per_byte x archive size, 1 Mi)``. A member is
        read after extraction, so its own reader measures it against its
        inflated size; only the archive's size on disk shows what deflate
        (about 1000 times at most) made of a small file. Default: 50
        (text compresses 3 to 10 times); ``None``: no ratio limit.
        The ratio also bounds extraction: the archive is refused once its
        members inflate past 4 bytes (the most one character takes) for
        each character this ratio allows, by default
        ``max(200 x archive size, 4 Mi)`` bytes and never more than
        ``max_total_bytes``. The budget belongs to the top-level archive:
        archives nested in it draw from the same budget. Plain text refused
        there would be refused by the text limit anyway, without first
        being extracted and read. Markup holds more bytes than text and
        needs no more than this when it compresses less than 200 times
        (honest XML: about 15); a member that compresses more (a blank
        bitmap, a highly repetitive export) needs a larger ratio or
        ``None``.
    on_text_limit : {"refuse", "truncate"}, optional
        What happens past the limit; see
        :class:`~scikitplot.corpus._base.DocumentReader`.
    skip_unsupported : bool, optional
        When ``True`` (default), members whose extension is not
        registered in :class:`DocumentReader` are silently skipped.
        When ``False``, an unregistered extension raises
        :exc:`ValueError`.

    Raises
    ------
    ValueError
        On any limit above; or, before any text comes out, if the archive is
        damaged so that its list of members is not complete.
    zipfile.BadZipFile
        If the file is no zip, or is damaged elsewhere.

    Notes
    -----
    **ALTOReader coexistence:** :class:`ALTOReader` registers on ``".zip"``
    and is used when ``ZipReader`` is not imported.  Importing
    ``scikitplot.corpus._readers`` triggers both imports; :class:`ZipReader`
    is imported *after* :class:`ALTOReader`, so its ``".zip"`` registration
    wins. ALTO pages inside the archive are still read as ALTO (by
    :class:`XMLReader`, see its ``alto`` option). For ALTOReader's own
    options, instantiate it directly::

        reader = ALTOReader(input_path=Path("alto_corpus.zip"))

    **Temporary directory:** Extracted files land in
    ``tempfile.mkdtemp()``.  The directory is deleted automatically when
    ``get_documents()`` completes (including on exception).  If you
    iterate manually without exhausting the generator, call
    ``reader.close()`` to clean up.

    **Reader kwargs forwarding:** All constructor kwargs beyond the
    explicit parameters are forwarded to each sub-reader constructed for
    the members.  This means you can pass ``transcribe=True`` and it will
    reach any :class:`AudioReader` or :class:`VideoReader` instances
    created for audio/video members.

    Developer note:

    :class:`ZipReader` is intentionally **not** recursive for nested ZIPs.
    An inner ``.zip`` file will be dispatched back to :class:`ZipReader`
    (since it is now the registered handler for ``".zip"``), achieving
    one level of recursion per nesting depth without any special-case
    logic.  This is safe because each level uses its own temporary
    directory.

    Examples
    --------
    Any ZIP containing a mix of supported files:

    >>> from pathlib import Path
    >>> from scikitplot.corpus._base import DocumentReader
    >>> import scikitplot.corpus._readers
    >>> reader = DocumentReader.create(Path("corpus.zip"))
    >>> type(reader).__name__
    \'ZipReader\'
    >>> docs = list(reader.get_documents())

    Explicit instantiation with custom limits:

    >>> reader = ZipReader(
    ...     input_path=Path("large_corpus.zip"),
    ...     max_files=500,
    ...     max_total_bytes=500 * 1024 * 1024,
    ... )
    """

    # BUG-03 fix: file_type removed — file_types used for registration.
    file_types: ClassVar[list[str] | None] = [".zip"]
    #: How a refused member is described: ``"Possible zip bomb."``.
    _BOMB: ClassVar[str] = "zip"

    max_files: int = field(default=_DEFAULT_MAX_FILES)
    """Maximum file count inside the archive. Default: 10,000."""

    max_total_bytes: int = field(default=_DEFAULT_MAX_TOTAL_BYTES)
    """
    Maximum **cumulative uncompressed** bytes across all extracted ZIP members.

    **BUG-10 clarification:** This is a different guard than
    :attr:`~scikitplot.corpus._readers.ALTOReader.max_file_bytes` in
    :class:`ALTOReader`.

    * ``ZipReader.max_total_bytes`` — sum of all member sizes **after
      extraction**.  Guards against ZIP bomb attacks where many small
      compressed members expand to a huge total.

    * ``ALTOReader.max_file_bytes`` — size of the ZIP archive file
      **on disk before opening**.  A coarser, pre-flight guard.

    Both limits exist because different threat models apply:
    pre-download (file size) vs post-extraction (total expanded size).
    With ``max_text_chars_per_byte`` the bound in force is smaller (see
    :meth:`_extract_limit`). Default: 2 GB.
    """

    max_depth: int = field(default=DEFAULT_MAX_ARCHIVE_DEPTH)
    """Most levels of archives nested in one another, the top one included. Default: 8."""

    max_text_chars: int | None = field(default=256 * 1024 * 1024)
    """Most characters of text the archive yields; ``None``: no limit. Default: 256 Mi.

    Enforced by :class:`~scikitplot.corpus._base.DocumentReader` with
    ``on_text_limit``; this reader only sets the default.
    """

    max_text_chars_per_byte: float | None = field(default=50)
    """Most characters of text per byte of the archive (floor: 1 Mi characters).

    Default: 50; ``None``: no ratio limit. See
    :attr:`~scikitplot.corpus._base.DocumentReader.max_text_chars_per_byte`.
    """

    skip_unsupported: bool = field(default=True)
    """Skip members with unregistered extensions instead of raising."""

    coverage_warn_share: float = field(default=COVERAGE_WARN_SHARE)
    """Share of members skipped or empty above which one read logs a
    coverage warning (``1``: only when no member gave text). After a read,
    ``reader.coverage`` holds the counts (:class:`ReadCoverage`)."""

    infer_source_type: bool = field(default=True)
    """Auto-infer ``source_type`` for each member via
    :meth:`SourceType.infer` when the caller did not supply
    ``source_type`` in ``source_provenance``.  Default: ``True``."""

    reader_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per-extension keyword arguments forwarded to sub-reader constructors.

    Enables reader-specific options for individual file types inside the
    archive.  Keys are lower-case file extensions (with leading dot),
    values are dicts of kwargs forwarded to the corresponding reader.

    Example — transcribe MP3 files but not others::

        ZipReader(
            input_path=Path("corpus.zip"),
            reader_kwargs={
                ".mp3": {"transcribe": True, "whisper_model": "small"},
                ".mp4": {"transcribe": True},
                ".jpg": {"backend": "easyocr"},
            },
        )

    Global kwargs passed to the :class:`ZipReader` constructor
    (``**kwargs``) are merged *under* per-extension overrides, so
    per-extension values always win.
    """

    def __post_init__(self) -> None:
        """Validate constructor arguments and normalise ``reader_kwargs`` keys.

        Raises
        ------
        ValueError
            If ``max_files <= 0`` or ``max_total_bytes <= 0``.
        TypeError
            If ``reader_kwargs`` is not a dict, or any value is not a dict.

        Notes
        -----
        ``reader_kwargs`` keys are normalised to lower-case with a
        leading dot (e.g. ``"MP3"`` → ``".mp3"``) for consistent lookup.
        """
        super().__post_init__()
        self.coverage_warn_share = _valid_warn_share(
            self.coverage_warn_share, "ZipReader"
        )
        if self.max_files <= 0:
            raise ValueError(
                f"ZipReader: max_files must be > 0; got {self.max_files!r}."
            )
        if self.max_total_bytes <= 0:
            raise ValueError(
                f"ZipReader: max_total_bytes must be > 0; got {self.max_total_bytes!r}."
            )
        if not isinstance(self.reader_kwargs, dict):
            raise TypeError(
                f"ZipReader: reader_kwargs must be a dict; "
                f"got {type(self.reader_kwargs).__name__!r}."
            )
        # Normalise reader_kwargs keys to lower-case with leading dot
        normalised: dict[str, dict[str, Any]] = {}
        for k, v in self.reader_kwargs.items():
            key = k.lower() if k.startswith(".") else f".{k.lower()}"
            if not isinstance(v, dict):
                raise TypeError(
                    f"ZipReader: reader_kwargs[{k!r}] must be a dict; "
                    f"got {type(v).__name__!r}."
                )
            normalised[key] = dict(v)
        object.__setattr__(self, "reader_kwargs", normalised)

    def get_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Yield raw chunks of every supported member; see :meth:`_iter_raw_chunks`.

        Yields
        ------
        dict[str, Any]

        Raises
        ------
        ArchiveNestingError
            If the archive nesting depth would exceed ``max_depth``.
        ArchiveBudgetError
            If the archive tree inflates past its extraction budget.
        """
        yield from self._iter_raw_chunks()

    def _iter_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Yield every member's chunks within the archive's depth, bytes and text bounds.

        This is the one path both :meth:`get_raw_chunks` and
        :meth:`~scikitplot.corpus._base.DocumentReader.get_documents` take,
        so the bounds hold whichever is called:

        - **Depth.** Nested archives are re-dispatched synchronously; a
          shared :data:`_archive_ctx` counter bounds recursion and refuses
          a zip quine or a deeply nested archive (CORPUS-ARC-002).
        - **Extraction bytes.** The top-level archive sets one budget
          (:meth:`_extract_limit` of its size on disk) that every nested
          archive draws from (CX-41).
        - **Text.** This reader's ``max_text_chars`` (and ratio) bound the
          total; each member is also bounded by its own reader.

        With ``on_text_limit="truncate"``, the top-level reader ends the
        archive with a warning when the extraction budget runs out,
        keeping the chunks already yielded.
        """
        ctx = _archive_ctx.get()
        if ctx is None:
            # Top of the chain: this reader sets the shared cap and budget.
            depth, max_depth, budget = 0, self.max_depth, None
        else:
            depth, max_depth, budget = ctx
        if depth >= max_depth:
            raise ArchiveNestingError(
                f"ZipReader: archive nesting depth would exceed "
                f"max_depth={max_depth} (current depth {depth}) while "
                f"processing {str(self.input_path)!r}. Refusing to recurse "
                f"further — possible nested-archive bomb (zip quine)."
            )
        top = budget is None
        if top:
            budget = _ExtractBudget(
                *self._extract_limit(self.input_path.stat().st_size)
            )
        token = _archive_ctx.set((depth + 1, max_depth, budget))
        try:
            yield from self._within_text_limit(self._iter_members(budget))
        except ArchiveBudgetError as exc:
            if not top or self.on_text_limit != "truncate":
                raise
            logger.warning(
                "%s The rest of the archive is not read (on_text_limit='truncate').",
                exc,
            )
        finally:
            _archive_ctx.reset(token)

    def _extract_limit(self, archive_size: int) -> tuple[int, str]:
        """
        Return the extraction limit in force for an archive of *archive_size* bytes.

        Returns
        -------
        tuple of (int, str)
            The most bytes the members may inflate to in total, and how a
            message names it (the option that decides, with its value).

        Notes
        -----
        The smaller of ``max_total_bytes`` and, with a ratio,
        ``4 x max(max_text_chars_per_byte x archive size, 1 Mi)``. Derived
        from the ratio only: an absolute ``max_text_chars`` (as set with
        ``on_text_limit="truncate"`` to sample large documents) says
        nothing about how large the members may be.
        """
        limit = self.max_total_bytes
        described = f"max_total_bytes={limit:,}"
        ratio = self.max_text_chars_per_byte
        if ratio is not None:
            chars = max(math.ceil(ratio * archive_size), _TEXT_RATIO_FLOOR)
            by_ratio = _MAX_BYTES_PER_CHAR * chars
            if by_ratio < limit:
                limit = by_ratio
                described = (
                    f"{by_ratio:,} bytes for an archive of {archive_size:,} bytes"
                    f" ({_MAX_BYTES_PER_CHAR} bytes for each character that"
                    f" max_text_chars_per_byte={ratio} allows); pass a larger"
                    " max_text_chars_per_byte (or None) for an archive of"
                    " highly compressible members"
                )
        return limit, described

    def _iter_members(  # noqa: PLR0912
        self,
        budget: _ExtractBudget,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Extract ZIP and yield raw chunks from all supported members.

        Each member is dispatched to :meth:`DocumentReader.create`, which
        selects the appropriate reader by file extension.  The member's raw
        chunks are yielded inline, as if the member files had been passed
        directly.

        Yields
        ------
        dict[str, Any]
            Raw chunk dicts from each member reader's
            ``get_raw_chunks()`` call.  The ``input_path`` key is set
            to ``"<archive_name>/<member_name>"`` for provenance.

        Raises
        ------
        ValueError
            If the archive contains more than ``max_files`` members, or
            if cumulative extracted size exceeds ``max_total_bytes``, or
            if a member has a path-traversal component (ZipSlip), or if the
            list of members is not complete.
        OSError
            If the archive cannot be opened or a member cannot be read.

        Notes
        -----
        Three stages, as :class:`~scikitplot.corpus._readers.TarReader`
        takes them, so the same files give the same chunks from a folder,
        a zip or a tar (CX-55):

        1. **Select.** Every file member, the last copy of each name (letter
           case ignored, as a case-insensitive file system keeps one), with
           hidden, unsafe and unsupported members skipped and counted.
        2. **Extract** every selected member, in natural order, before any
           is read: a member's reader finds the files stored beside it (a
           video's subtitle file, read by
           :class:`~scikitplot.corpus._readers.VideoReader`).
        3. **Read** the extracted members in natural order.

        Members are extracted into a ``tempfile.mkdtemp()`` folder that is
        removed when the archive is done, even on an exception.
        """
        archive_path = self.input_path
        # ``file_name`` preserves a parent ZipReader's filename_override for
        # nested archives, giving compositional provenance such as
        # ``outer.zip/inner.zip/document.txt``.
        archive_name = self.file_name
        supported = set(DocumentReader.supported_types())

        # Resolved once: each member path is checked against it.
        tmp_dir = Path(tempfile.mkdtemp(prefix="skplt_zip_")).resolve()
        # Track member count for the final log line regardless of
        # whether the ZipFile block completes normally or raises early.
        members_count: int = 0
        # What this read covered (CX-49); a new read starts a new record.
        coverage = ReadCoverage(unit="member")
        self.coverage = coverage
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                members = zip_members(zf, archive_path, "ZipReader")
                files = [m for m in members if not m.is_dir()]
                members_count = len(files)

                # ── File count guard ──────────────────────────────────
                if len(files) > self.max_files:
                    raise ValueError(
                        f"ZipReader: archive {archive_path.name!r} contains "
                        f"{len(files)} files (max_files={self.max_files}). "
                        f"Increase max_files or split the archive."
                    )

                # 1. Select: the last copy of each name, then natural order
                # of the member paths (page_2 before page_10), not the order
                # the archiving tool happened to store them in.
                last: dict[str, zipfile.ZipInfo] = {}
                for info in files:
                    key = info.filename.casefold()
                    if key in last:
                        coverage.skip("duplicate")
                    last[key] = info
                chosen: list[_Selected] = []
                for info in sorted(
                    last.values(), key=lambda m: _natural_key(m.filename)
                ):
                    placed = self._member_target(
                        info.filename, tmp_dir, supported, coverage, archive_name
                    )
                    if placed is not None:
                        chosen.append((info.filename, info.file_size, *placed, info))

                # 2. Extract all, in natural order: with a random-access
                # archive the order is free, and this one keeps the same
                # members as reading does when the budget runs out.
                own_limit, own_described = self._extract_limit(
                    archive_path.stat().st_size
                )
                extracted, stopped = self._extract_selected(
                    chosen,
                    open_source=zf.open,
                    damaged=(),
                    own_limit=own_limit,
                    own_described=own_described,
                    budget=budget,
                    coverage=coverage,
                )
            # 3. Read, with the archive closed.
            yield from self._read_extracted(
                chosen, extracted, stopped, tmp_dir, coverage
            )
        finally:
            # Always remove the temporary directory
            import shutil  # noqa: PLC0415

            shutil.rmtree(tmp_dir, ignore_errors=True)

        self._finish_read(members_count, coverage)

    # -- shared by every archive format (ZipReader, TarReader) -------------

    def _member_target(
        self,
        member_path: str,
        tmp_dir: Path,
        supported: set[str],
        coverage: ReadCoverage,
        archive_name: str,
    ) -> tuple[Path, str] | None:
        """
        Return where a member is extracted and its extension, or ``None`` to skip it.

        A member is skipped, and counted in *coverage*, when it is hidden or
        a system file (``"hidden"``), would land outside *tmp_dir*
        (``"unsafe-path"``), or has no registered reader (``"unsupported"``,
        unless ``skip_unsupported=False``, which raises). *tmp_dir* must
        already be resolved (``Path.resolve``).

        Raises
        ------
        ValueError
            If the extension is unsupported and ``skip_unsupported`` is ``False``.
        """
        name = type(self).__name__
        if _should_skip(member_path):
            logger.debug("%s: skipping hidden/system member %s", name, member_path)
            coverage.skip("hidden")
            return None
        # tmp_dir is already resolved, so one resolve() per member suffices.
        target = (tmp_dir / member_path).resolve()
        try:
            target.relative_to(tmp_dir)
            inside = True
        except ValueError:
            inside = False
        if not inside:
            logger.warning(
                "%s: ZipSlip detected for member %r — skipping (escapes %s).",
                name,
                member_path,
                archive_name,
            )
            coverage.skip("unsafe-path")
            return None
        ext = Path(member_path).suffix.lower()
        if ext not in supported:
            if self.skip_unsupported:
                logger.debug(
                    "%s: skipping unsupported extension %r for member %s",
                    name,
                    ext,
                    member_path,
                )
                coverage.skip("unsupported")
                return None
            raise ValueError(
                f"{name}: member {member_path!r} has unsupported extension"
                f" {ext!r}. Set skip_unsupported=True to ignore."
            )
        return target, ext

    @staticmethod
    def _allowance(
        own_limit: int, own_described: str, used: int, budget: _ExtractBudget
    ) -> tuple[int, str]:
        """Return the bytes the next member may take and how a message names the limit.

        The smaller of what is left of this archive's own limit (*used*
        bytes taken of *own_limit*) and of the tree's shared *budget*.
        """
        if own_limit - used <= budget.remaining:
            return own_limit - used, own_described
        return budget.remaining, budget.described

    def _extract_selected(
        self,
        selected: Sequence[_Selected],
        *,
        open_source: Callable[[Any], Any],
        damaged: tuple[type[BaseException], ...],
        own_limit: int,
        own_described: str,
        budget: _ExtractBudget,
        coverage: ReadCoverage,
    ) -> tuple[set[str], ArchiveBudgetError | None]:
        """
        Extract every *selected* member, in the order given, before any is read.

        Parameters
        ----------
        selected : sequence of tuple
            ``(name, declared_size, target, ext, handle)`` per member, in
            extraction order; ``open_source(handle)`` opens its content.
        open_source : callable
            Returns a readable binary file object (a context manager).
        damaged : tuple of exception types
            Errors that mean the archive is damaged; each becomes a
            :exc:`ValueError` naming the archive. Empty: none is translated.
        own_limit, own_described : int, str
            This archive's own extraction limit and how a message names it.
        budget : _ExtractBudget
            The archive tree's shared budget; reduced by every member.
        coverage : ReadCoverage
            Counts members whose name the file system cannot hold
            (``"unwritable-name"``) and, when the budget stops the archive,
            the members not extracted (``"over-budget"``).

        Returns
        -------
        tuple of (set of str, ArchiveBudgetError or None)
            The names extracted, and the error that stopped extraction when
            the top-level reader keeps what it has (``on_text_limit=
            "truncate"``); the caller raises it after reading those members.

        Raises
        ------
        ArchiveBudgetError
            If a member exceeds the budget and the archive is nested or
            ``on_text_limit`` is not ``"truncate"``.
        ValueError
            If the archive is damaged (one of *damaged*).

        Notes
        -----
        **Developer note.** Both archive readers extract through here, so
        the budget, the bomb checks and what truncation keeps are one rule
        (CX-41, CX-55). Creating a file is kept out of the damage handler:
        a full disk is not a damaged archive.
        """
        name = type(self).__name__
        archive = self.input_path.name
        ctx = _archive_ctx.get()
        keep_partial = (
            ctx is not None and ctx[0] == 1 and self.on_text_limit == "truncate"
        )
        extracted: set[str] = set()
        stopped: ArchiveBudgetError | None = None
        used = 0
        unwritable = 0
        for member, size, target, _ext, handle in selected:
            allowed, described = self._allowance(own_limit, own_described, used, budget)
            try:
                if size > allowed:
                    raise ArchiveBudgetError(
                        f"{name}: member {member!r} of {archive!r} declares"
                        f" {size:,} bytes, {allowed:,} left of {described}."
                        f" Possible {self._BOMB} bomb."
                    )
                dst = self._open_target(target, member, coverage)
                if dst is None:  # a name this file system cannot hold
                    unwritable += 1
                    continue
                try:
                    with dst, open_source(handle) as src:
                        copied = self._copy_into(src, dst, allowed, described, member)
                except damaged as exc:
                    raise ValueError(f"{name}: {archive!r} is damaged: {exc}") from exc
            except ArchiveBudgetError as exc:
                if not keep_partial:
                    raise
                stopped = exc
                break
            used += copied
            budget.remaining -= copied
            extracted.add(member)
        if stopped is not None:
            coverage.skip("over-budget", len(selected) - len(extracted) - unwritable)
        return extracted, stopped

    def _read_extracted(
        self,
        chosen: Sequence[_Selected],
        extracted: set[str],
        stopped: ArchiveBudgetError | None,
        tmp_dir: Path,
        coverage: ReadCoverage,
    ) -> Generator[dict[str, Any], None, None]:
        """Read the *extracted* members of *chosen*, in its order; then raise *stopped*."""
        for member, _size, target, ext, _handle in chosen:
            if member in extracted:
                yield from self._read_member(target, member, ext, tmp_dir, coverage)
        if stopped is not None:
            raise stopped

    def _open_target(
        self, target: Path, member_path: str, coverage: ReadCoverage
    ) -> Any:
        """
        Create *target* (and its folders) for writing a member.

        Returns
        -------
        file object or None
            The open file; ``None`` when this file system cannot hold the
            member's name (too long, or a character it forbids). That
            member is logged and counted as skipped (``"unwritable-name"``):
            the archive is not damaged, so the rest is read.

        Raises
        ------
        OSError
            If the file cannot be created for another reason (a full disk,
            no permission).
        """
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            return open(target, "wb")  # noqa: SIM115
        except OSError as exc:
            if not _is_name_error(exc):
                raise
        coverage.skip("unwritable-name")
        logger.warning(
            "%s: skipping member %r of %s: this file system cannot hold its name.",
            type(self).__name__,
            member_path,
            self.file_name,
        )
        return None

    def _copy_into(
        self, src: Any, dst: Any, allowed: int, described: str, member_path: str
    ) -> int:
        """Copy *src* into *dst* in blocks, refusing past *allowed* bytes.

        Returns
        -------
        int
            Bytes copied.

        Raises
        ------
        ArchiveBudgetError
            If the content outgrows *allowed* (its header understated it).
        """
        from .._archive_handler import stream_copy_bounded  # noqa: PLC0415

        try:
            return stream_copy_bounded(
                src,
                dst,
                max_bytes=allowed,
                member_name=member_path,
                archive_name=self.input_path.name,
            )
        except ValueError as exc:  # the content outgrew its header
            raise ArchiveBudgetError(
                f"{type(self).__name__}: {exc} ({described})"
            ) from exc

    def _read_member(  # noqa: PLR0912
        self,
        target: Path,
        member_path: str,
        ext: str,
        tmp_dir: Path,
        coverage: ReadCoverage,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Yield the raw chunks of one extracted member, read by its own reader.

        Each chunk is labelled ``<archive>/<member>``, and the member's
        provenance is bridged onto it. A member that fails is logged,
        counted as skipped (``"error"``) and passed over; the archive's
        security limits (:exc:`ArchiveNestingError`,
        :exc:`ArchiveBudgetError`) abort the whole tree.
        """
        archive_name = self.file_name
        member_label = f"{archive_name}/{member_path}"
        provenance = dict(self.source_provenance)
        provenance["input_path"] = member_label

        # Infer source_type from member extension when not set
        member_st = provenance.get("source_type")
        if member_st is None and self.infer_source_type:
            try:
                from .._schema import SourceType  # noqa: PLC0415

                inferred = SourceType.infer(target)
                if inferred.value != "unknown":
                    member_st = inferred
            except Exception:  # noqa: BLE001
                pass

        member_kw: dict[str, Any] = {}
        if self.reader_kwargs:
            member_kw.update(self.reader_kwargs.get(ext, {}))

        try:
            sub_reader = DocumentReader._create_one(
                target,
                chunker=self.chunker,
                filter_=self.filter_,
                filename_override=member_label,
                default_language=self.default_language,
                source_type=member_st,
                source_title=provenance.get("source_title"),
                source_author=provenance.get("source_author"),
                source_date=provenance.get("source_date"),
                collection_id=provenance.get("collection_id"),
                doi=provenance.get("doi"),
                isbn=provenance.get("isbn"),
                **member_kw,
            )
            # Preserve child-reader provenance when yielding through the
            # outer archive reader. Without this bridge,
            # DocumentReader.get_documents() only sees the outer reader and
            # collapses every document to the archive filename / UNKNOWN
            # source type. The member's own text limit (an OfficeReader or
            # PDFReader default, or reader_kwargs) applies: a refused member
            # is logged and skipped like any member error.
            if isinstance(sub_reader, ZipReader):
                # A nested archive's counts roll up into this one's: one
                # warning for the whole tree.
                sub_reader._warn_coverage = False
            n_member_chunks = 0
            for raw_chunk in sub_reader._within_text_limit(sub_reader.get_raw_chunks()):
                n_member_chunks += 1
                bridged = dict(raw_chunk)
                bridged.setdefault("input_path", member_label)
                for key, value in sub_reader.source_provenance.items():
                    if value is not None:
                        bridged.setdefault(key, value)
                yield bridged
            logger.debug(
                "%s: processed member %s from %s (type=%s)",
                type(self).__name__,
                member_path,
                archive_name,
                member_st,
            )
            nested = getattr(sub_reader, "coverage", None)
            if isinstance(nested, ReadCoverage):
                # A nested archive: its members count, not itself.
                coverage.merge(nested)
            elif n_member_chunks:
                coverage.read += 1
            else:
                coverage.empty += 1
        except (ArchiveNestingError, ArchiveBudgetError):
            # Security limits: abort the whole tree, never swallow.
            raise
        except Exception as exc:  # noqa: BLE001
            coverage.skip("error")
            logger.warning(
                "%s: failed to read member %s from %s: %s",
                type(self).__name__,
                member_path,
                archive_name,
                _archive_relative(str(exc), tmp_dir, archive_name),
            )

    def _finish_read(self, members_count: int, coverage: ReadCoverage) -> None:
        """Log the read's coverage: a warning when it is poor, then a summary."""
        name = type(self).__name__
        if getattr(self, "_warn_coverage", True) and coverage.is_poor(
            self.coverage_warn_share
        ):
            logger.warning(
                "%s: %s gave little text: %s. Skipped members are not in"
                " the corpus; register a reader for their type or extract them.",
                name,
                self.file_name,
                coverage.summary(),
            )
        logger.info(
            "%s: finished %s (%d member(s)): %s",
            name,
            self.file_name,
            members_count,
            coverage.summary(),
        )
