# scikitplot/corpus/_base.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
scikitplot.corpus._base
=======================

Abstract base classes for all scikitplot.corpus pipeline components.

Three abstract contracts are defined here, corresponding to the three
independent concerns of the pipeline:

:class:`DocumentReader`
    Reads a source file of a specific format and yields
    :class:`~scikitplot.corpus._schema.CorpusDocument` instances.
    Concrete subclasses handle individual formats (``TextReader``,
    ``XMLReader``, ``ALTOReader``, ``PDFReader``, etc.).
    A class-level registry maps file extensions to reader classes and
    is populated automatically by subclass definition — no manual
    registration required.

:class:`ChunkerBase`
    Transforms a block of raw text into a list of ``(char_start, text)``
    tuples. Concrete subclasses implement different granularities:
    sentence-level (spaCy), paragraph-level (blank-line split),
    fixed sliding window (configurable tokens/chars + overlap), etc.

:class:`FilterBase`
    Decides whether a :class:`~scikitplot.corpus._schema.CorpusDocument`
    should be included in the output corpus. The default implementation
    rejects documents below a minimum word count and those whose text
    contains no Unicode letter characters (punctuation/digit-only noise).

Design invariants:

* ``DocumentReader`` subclasses are ``dataclass``-decorated so that
  construction is type-safe and consistent with remarx's proven pattern.
* ``get_raw_chunks()`` is the **only** abstract method readers must
  implement. The concrete ``get_documents()`` method handles conversion
  from raw chunks to validated ``CorpusDocument`` instances, delegating
  chunking and filtering to collaborator objects passed at construction.
* Chunkers and filters are **stateless pure functions** wrapped in
  classes — same input always produces same output; no mutation of
  shared state.
* All failure modes raise ``ValueError`` with actionable messages.
  ``OSError`` and ``IOError`` from file I/O propagate uncaught so the
  caller can decide the recovery strategy.

Python compatibility:

Supports Python 3.8 through 3.15. Uses ``from __future__ import
annotations`` for PEP-604/585 annotation syntax. Uses ``TypeVar`` instead
of ``Self`` (Python 3.11+). Uses ``(str, Enum)`` mixin instead of
``StrEnum`` (Python 3.11+).
"""  # noqa: D205, D400

from __future__ import annotations

import abc
import logging
import math
import pathlib
import re
from dataclasses import dataclass, field

# Only imports when type checking
from typing import (  # noqa: F401
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Final,
    Generator,
    Iterator,
    Protocol,
    Sequence,
    TypeVar,
)

if TYPE_CHECKING:
    import sys
    import types

    if sys.version_info >= (3, 11):
        from typing import Self
    else:
        try:
            from typing_extensions import Self
        except ImportError:
            Self = object

from ._schema import (
    _PROMOTED_RAW_KEYS,
    _SCHEMA_VERSION,
    _SCHEMA_VERSION_KEY,
    ChunkingStrategy,
    CorpusDocument,
    Modality,  # HIGH-03: needed for supported_modalities ClassVar
    SectionType,
    SourceType,
)
from ._types import (  # CRITICAL-02: get_documents iterates ChunkResult
    Chunk,
    ChunkResult,
)

# if TYPE_CHECKING:
#     pass  # reserved for future static-analysis-only imports

logger = logging.getLogger(__name__)

#: Characters of text any file may yield before ``max_text_chars_per_byte``
#: applies, so a small file with honestly repeated content is not refused.
_TEXT_RATIO_FLOOR: Final[int] = 1024 * 1024

__all__ = [
    "ChunkerBase",
    # Concrete built-in filters (with NonBlankFilter below)
    "CodeAwareFilter",
    "DefaultFilter",
    # Abstract bases
    "DocumentReader",
    # Utility readers
    "DummyReader",
    "FilterBase",
    "NonBlankFilter",
    # Pipeline resilience
    "PipelineGuard",
    # What a read covered
    "ReadCoverage",
    # Note: _MultiSourceReader and _is_url are intentionally NOT exported.
    # They are internal implementation details importable as
    # scikitplot.corpus._base._MultiSourceReader and _is_url for internal use only.
]

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Default share of a source's parts (members, pages, files) that may be
#: skipped or empty before a read logs one coverage warning (CX-49).
COVERAGE_WARN_SHARE: float = 0.5


@dataclass
class ReadCoverage:
    """
    What one read of a source covered: parts read, empty and skipped.

    Parameters
    ----------
    unit : str
        What a part is (``"member"``, ``"page"``, ``"file"``), for messages.
    read : int
        Parts that gave text.
    empty : int
        Parts that were read and gave no text.
    skipped : dict of str to int
        Parts not read, by reason (``"unsupported"``, ``"hidden"``,
        ``"unsafe-path"``, ``"error"``, ``"symlink"``).

    Notes
    -----
    **User note:** A reader that fills one exposes it as ``reader.coverage``
    after iteration; a new read starts a new record, so reading twice gives
    the same counts. Messages hold counts and reasons only, never text.
    """

    unit: str = "part"
    read: int = 0
    empty: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        """Return every part seen: read, empty and skipped."""
        return self.read + self.empty + sum(self.skipped.values())

    def skip(self, reason: str, count: int = 1) -> None:
        """Count *count* parts skipped for *reason*."""
        self.skipped[reason] = self.skipped.get(reason, 0) + count

    def merge(self, other: ReadCoverage) -> None:
        """Add another record's counts (a nested archive's) to this one."""
        self.read += other.read
        self.empty += other.empty
        for reason, count in other.skipped.items():
            self.skip(reason, count)

    def summary(self) -> str:
        """Return ``"2 read, 1 empty, 3 skipped (2 unsupported, 1 hidden)"``."""
        parts = [f"{self.read} read", f"{self.empty} empty"]
        n_skipped = sum(self.skipped.values())
        if n_skipped:
            reasons = ", ".join(
                f"{count} {reason}" for reason, count in sorted(self.skipped.items())
            )
            parts.append(f"{n_skipped} skipped ({reasons})")
        return f"{', '.join(parts)} of {self.total} {self.unit}(s)"

    def is_poor(self, warn_share: float = COVERAGE_WARN_SHARE) -> bool:
        """
        Return whether the read deserves a warning.

        True when parts were seen but none gave text, or when the share of
        parts skipped or empty is above *warn_share* (``0`` < share <= ``1``;
        ``1`` warns only when nothing was read).
        """
        if self.total == 0:
            return False
        if self.read == 0:
            return True
        return (self.total - self.read) / self.total > warn_share


def _valid_warn_share(value: Any, owner: str) -> float:
    """Return *value* as a share in (0, 1], or raise ``ValueError``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= 1
    ):
        raise ValueError(
            f"{owner}: coverage_warn_share must be in (0, 1]; got {value!r}."
        )
    return float(value)


# Matches strings that have no Unicode letter — used by DefaultFilter
_NO_LETTER_RE: re.Pattern[str] = re.compile(r"^[^\w]*$", re.UNICODE)
# More precisely: "no word character that is also a letter"
# \w matches letters, digits, and underscore; we want letter-only check
_LETTER_RE: re.Pattern[str] = re.compile(r"[^\W\d_]", re.UNICODE)

#: Code-point ranges of the scripts written without spaces between words,
#: from the Unicode Standard's blocks: Thai, Lao, Tibetan, Myanmar, Khmer,
#: CJK radicals, the ideographic iteration and number marks, Hiragana,
#: Katakana (with its phonetic extensions and halfwidth forms), and Han
#: (unified ideographs, extensions A to I, compatibility ideographs).
#: CJK punctuation (U+3000 to U+3004, U+3008 to U+3020) is not in it.
_UNSPACED_RANGES: tuple[tuple[int, int], ...] = (
    (0x0E01, 0x0E7F),
    (0x0E80, 0x0EFF),
    (0x0F00, 0x0FFF),
    (0x1000, 0x109F),
    (0x1780, 0x17FF),
    (0x2E80, 0x2FDF),
    (0x3005, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303B),
    (0x3041, 0x309F),
    (0x30A0, 0x30FF),
    (0x31F0, 0x31FF),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF66, 0xFF9F),
    (0x20000, 0x2FA1F),
    (0x30000, 0x323AF),
)

#: Values of ``DefaultFilter(word_count=...)`` other than a callable.
_WORD_COUNTS: tuple[str, ...] = ("script", "whitespace")


def _is_unspaced(char: str) -> bool:
    """Return whether *char* belongs to a script written without word spaces."""
    code = ord(char)
    return any(low <= code <= high for low, high in _UNSPACED_RANGES)


def _count_words(text: str) -> int:
    """
    Count the words of *text*, in scripts with and without word spaces.

    Parameters
    ----------
    text : str
        Any text.

    Returns
    -------
    int
        For each whitespace-separated token: 1 when it holds no character
        of a script written without word spaces (Chinese, Japanese, Thai,
        Lao, Khmer, Myanmar, Tibetan); otherwise one per such character,
        plus one per run of other characters in it that holds a letter or
        a digit.

    Notes
    -----
    **User note:** Text in scripts that separate words with spaces is
    counted exactly as ``len(text.split())``. Chinese and Japanese have no
    word separator, and a character is the closest unit to a word that can
    be found without a dictionary, so each character counts as one. Thai,
    Lao, Khmer and Myanmar words are several characters long, so their count
    is higher than the number of words; it is used as a lower bound for
    "is this more than noise", not as a word count to report.

    **Developer note:** The ranges are Unicode blocks, not the Unicode
    Script property, which the standard library does not expose. A block
    can hold a few characters of another script; for this use the
    difference is immaterial.

    Examples
    --------
    >>> _count_words("Memory and recollection.")
    3
    >>> _count_words("\u8a18\u61b6\u8207\u56de\u61b6")  # five Han characters
    5
    >>> _count_words("GPT\u6a21\u578b v2")  # "GPT", two Han characters, "v2"
    4
    """
    total = 0
    for token in text.split():
        if not any(_is_unspaced(char) for char in token):
            total += 1
            continue
        run_has_word = False
        for char in token:
            if _is_unspaced(char):
                total += 1 + run_has_word
                run_has_word = False
            elif char.isalnum():
                run_has_word = True
        total += run_has_word
    return total


# TypeVar for Self-like returns in classmethods (Python 3.8+ compatible)
_R = TypeVar("_R", bound="DocumentReader")  # noqa: PYI018
_C = TypeVar("_C", bound="ChunkerBase")  # noqa: PYI018
_F = TypeVar("_F", bound="FilterBase")  # noqa: PYI018


def _slice_raw_text(
    parent_raw: str | None,
    per_chunk_meta: dict[str, Any],
    span: tuple[int, int] | None,
    *,
    chunked_text: str,
    spans_index_parent: bool,
    only_chunk: bool,
    chunk_text: str,
    text_is_source_slice: bool,
) -> str | None:
    """Return the verbatim source text of one sub-chunk, or ``None``.

    Called from :meth:`DocumentReader.get_documents` to assign ``raw_text``
    on each :class:`~._schema.CorpusDocument` when the MultilangMixin did
    not already supply a sub-chunk-granular ``ml["raw_text"]``.

    **Chain** (first that applies):

    1. ``parent_raw`` is ``None``: ``None``.
    2. The spans index ``parent_raw`` (``spans_index_parent``):

       a. a known ``span``: ``parent_raw[start:end]`` (``None`` when the span
          is outside ``parent_raw``);
       b. no span, ``text_is_source_slice``: ``chunk_text``, which is that
          slice;
       c. no span, derived text: ``per_chunk_meta["_raw_segment"]`` (the
          segment :class:`~._chunkers._word.WordChunker` took its tokens
          from), else ``None``.

    3. The spans do not index ``parent_raw`` (a reader's markup, or text
       preprocessing changed): ``parent_raw`` in full when this is the only
       chunk and it covers the whole chunked text, else ``None``.

    Parameters
    ----------
    parent_raw : str or None
        Verbatim reader output (``provenance["raw_text"]``).
    per_chunk_meta : dict
        The chunk's metadata. May contain ``"_raw_segment"``.
    span : (int, int) or None
        The chunk's context span (R3-3), or ``None`` when the chunker
        reported no offsets.
    chunked_text : str
        The text the chunker was given.
    spans_index_parent : bool
        Whether spans index ``parent_raw``: it is ``chunked_text`` (or
        absent) and the chunker did not preprocess it
        (``span_basis == "input"``).
    only_chunk : bool
        Whether this is the only chunk the parent produced.
    chunk_text : str
        The chunk's text.
    text_is_source_slice : bool
        The chunker's ``text_is_source_slice``.

    Returns
    -------
    str or None
        Per-chunk raw text.

    Notes
    -----
    **User note.** ``raw_text`` is ``None`` when its region is unknown. It
    used to fall back to the whole parent, so every chunk of a split parent
    claimed the full source as its raw text (review F1, Rule 117), and a
    reader's ``raw_text`` that is not the chunked text (HTML markup, an XML
    element) was sliced by spans that do not index it. A single chunk is the
    whole parent only when it covers the whole chunked text: a chunk left
    after ``min_length`` dropped the rest is not.

    **Developer note.** This function is the single source of truth for
    raw_text slicing; direct slicing of ``parent_raw`` elsewhere is an error.
    """
    if parent_raw is None:
        return None
    raw_seg = per_chunk_meta.get("_raw_segment")
    if spans_index_parent:
        if span is not None:
            start, end = span
            in_range = 0 <= start <= end <= len(parent_raw)
            return parent_raw[start:end] if in_range else None
        if text_is_source_slice:
            return chunk_text
        return None if raw_seg is None else str(raw_seg)
    covered = (
        chunk_text
        if text_is_source_slice
        else (None if raw_seg is None else str(raw_seg))
    )
    whole = (
        only_chunk and covered is not None and covered.strip() == chunked_text.strip()
    )
    return parent_raw if whole else None


# ===========================================================================
# ChunkerBase — text segmentation contract
# ===========================================================================


# ---------------------------------------------------------------------------
# URL detection helper — used by DocumentReader.create() to auto-route
# string input_path that look like URLs without the caller needing from_url().
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://", re.IGNORECASE)


def _is_url(s: object) -> bool:
    """
    Return ``True`` if *s* is a string that looks like an HTTP(S) URL.

    Parameters
    ----------
    s : object
        Value to test.

    Returns
    -------
    bool
        ``True`` when *s* is a ``str`` matching ``^https?://``
        (case-insensitive).  ``False`` for ``pathlib.Path`` objects and
        non-string types.
    """
    return isinstance(s, str) and bool(_URL_RE.match(s))


class ChunkerBase(abc.ABC):
    """
    Abstract base class for all text chunkers.

    A chunker receives a block of raw text (one logical unit from the
    source document — a page, paragraph block, section, etc.) and returns
    a list of ``(char_start, chunk_text)`` tuples. The ``char_start``
    offset is relative to the beginning of the input text block, enabling
    downstream code to reconstruct absolute character positions.

    Parameters
    ----------
    None — subclasses define their own parameters.

    Attributes
    ----------
    strategy : ChunkingStrategy
        Class variable. Identifies which :class:`ChunkingStrategy` enum
        member this chunker implements. Must be defined by every concrete
        subclass.

    See Also
    --------
    scikitplot.corpus._chunkers.SentenceChunker : spaCy sentence segmentation.
    scikitplot.corpus._chunkers.ParagraphChunker : Blank-line paragraph split.
    scikitplot.corpus._chunkers.FixedWindowChunker : Sliding-window with overlap.

    Notes
    -----
    Chunkers must be **stateless** between ``chunk()`` calls. Any state
    required for a single call (e.g. a loaded language model) must be
    initialised inside ``chunk()`` or cached as an instance attribute that
    is never mutated after first assignment.

    Examples
    --------
    Implementing a trivial single-chunk chunker (no splitting):

    >>> class NullChunker(ChunkerBase):
    ...     strategy = ChunkingStrategy.NONE
    ...
    ...     def chunk(self, text, metadata=None):
    ...         return [(0, text)] if text.strip() else []
    """

    strategy: ClassVar[ChunkingStrategy]
    """
    Identifies which :class:`~scikitplot.corpus._schema.ChunkingStrategy`
    this implementation provides. **Must** be defined on every concrete subclass.
    """

    # HIGH-03a fix: version ClassVar so corpus snapshots can record exactly which
    # chunker version produced each document — critical for reproducibility.
    # Subclasses should override with their own SemVer string.
    version: ClassVar[str] = "1.0.0"
    """SemVer string for this chunker implementation.  Default: ``"1.0.0"``.
    Subclasses must override to reflect their actual version so that corpus
    snapshots remain reproducible after upgrades.
    """

    # HIGH-03b fix: declare which modalities this chunker handles.
    # Default is TEXT-only; subclasses that handle VIDEO, AUDIO etc. override.
    # assert_modality() enforces this at call time to prevent silent garbage output
    # (e.g. a word-chunker applied to a VIDEO document).
    supported_modalities: ClassVar[frozenset[Modality]] = frozenset({Modality.TEXT})
    """Modalities this chunker can handle.  Default: ``{Modality.TEXT}``.
    Subclasses that support additional modalities (e.g. AUDIO transcripts)
    must override this set.
    """

    @abc.abstractmethod
    def chunk(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> ChunkResult:
        """
        Segment ``text`` into a :class:`~._types.ChunkResult`.

        **CRITICAL-02 (Phase 2):** Return type unified to ``ChunkResult``
        across all implementations.  Callers iterate ``result.chunks``
        directly; the intermediate ``list[tuple[int, str]]`` contract
        has been retired.

        Parameters
        ----------
        text : str
            Raw text to segment. Must not be ``None``. Empty string input
            must return a ``ChunkResult`` with an empty ``chunks`` list
            (never raise).
        metadata : dict or None, optional
            Chunk-level metadata from the reader (e.g. page number, section
            type). Available so chunkers that need context can access it.
            Default: ``None``.

        Returns
        -------
        ChunkResult
            Ordered list of :class:`~._types.Chunk` objects.
            Each chunk carries ``text``, ``start_char``, ``end_char``, and
            ``metadata``.  The list must be non-empty only when *text*
            contains meaningful content.

        Raises
        ------
        ValueError
            If ``text`` is ``None`` (not just empty).

        Notes
        -----
        **Backward compat:** :class:`~._chunkers._chunker_bridge.ChunkerBridge`
        wraps all new-style standalone chunkers and returns ``ChunkResult``
        from its ``chunk()`` method.  Pre-CRITICAL-02 user subclasses of
        ``ChunkerBase`` that return ``list[tuple[int, str]]`` should migrate
        to ``ChunkResult``; the pipeline will raise ``AttributeError`` if
        ``chunk_result.chunks`` is not accessible.
        """

    def assert_modality(self, doc_modality: Modality) -> None:
        """Raise ``ValueError`` if this chunker cannot handle *doc_modality*.

        Parameters
        ----------
        doc_modality : Modality
            The modality of the document about to be chunked.

        Raises
        ------
        ValueError
            If *doc_modality* is not in :attr:`supported_modalities`.

        Notes
        -----
        HIGH-03c fix: call this at the start of :meth:`chunk` to prevent
        silent garbage output when the wrong chunker is applied to a
        non-TEXT document.  Example::

            def chunk(self, text, metadata=None):
                self.assert_modality(
                    Modality((metadata or {}).get("modality", Modality.TEXT))
                )
                ...
        """
        if doc_modality not in self.supported_modalities:
            raise ValueError(
                f"{type(self).__name__!r} does not support modality "
                f"{doc_modality!r}. Supported modalities: "
                f"{sorted(m.value for m in self.supported_modalities)}."
            )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Enforce that every concrete subclass declares ``strategy``.

        Raises
        ------
        TypeError
            If a concrete subclass (no remaining ``__abstractmethods__``)
            does not define a class-level ``strategy`` attribute of the
            correct type.

        Notes
        -----
        HIGH-03d fix: the original check used
        ``if not getattr(cls, "__abstractmethods__", None)`` which is
        ambiguous when ``__abstractmethods__`` is an *empty set* (falsy).
        ``not bool(set())`` is ``True`` — correct, but the intent was
        unclear.  The rewrite uses an explicit ``is_concrete`` variable and
        also validates that ``strategy`` is a :class:`ChunkingStrategy`
        *member* (not just any truthy value), catching accidental
        ``strategy = "sentence"`` string assignments early.
        """
        super().__init_subclass__(**kwargs)
        # Concrete class = no unimplemented abstract methods remaining.
        # An empty frozenset is falsy, so we use bool() explicitly.
        is_concrete = not bool(getattr(cls, "__abstractmethods__", set()))
        if is_concrete:  # noqa: SIM102
            if not hasattr(cls, "strategy"):
                raise TypeError(
                    f"Concrete ChunkerBase subclass {cls.__name__!r} must"
                    f" define a class-level 'strategy' attribute"
                    f" (ChunkingStrategy member)."
                )
            # HIGH-03d: validate type so strategy="sentence" (str) gets a clear
            # error instead of a confusing downstream failure.
            if not isinstance(cls.strategy, ChunkingStrategy):
                raise TypeError(
                    f"{cls.__name__!r}.strategy must be a ChunkingStrategy "
                    f"member, got {type(cls.strategy).__name__!r}: "
                    f"{cls.strategy!r}."
                )


# ===========================================================================
# FilterBase — document acceptance contract
# ===========================================================================


class FilterBase(abc.ABC):
    """
    Abstract base class for corpus document filters.

    A filter receives a fully-constructed :class:`~scikitplot.corpus._schema.CorpusDocument`
    and returns ``True`` if it should be included in the output corpus,
    ``False`` if it should be discarded.

    Filters are applied after chunking and before embedding, so they
    operate on already-segmented text. This is the correct place to
    discard noise tokens, very short fragments, duplicate content, etc.

    See Also
    --------
    scikitplot.corpus._filters.DefaultFilter : Standard word-count + letter filter.
    scikitplot.corpus._filters.CompositeFilter : Chain multiple filters with AND logic.
    scikitplot.corpus._filters.SectionFilter : Filter by SectionType membership.

    Notes
    -----
    Filters must be **side-effect free** — calling ``include()`` must not
    modify the document or any shared state.

    Examples
    --------
    Implementing a length filter:

    >>> class LengthFilter(FilterBase):
    ...     def __init__(self, min_chars: int = 10):
    ...         self.min_chars = min_chars
    ...
    ...     def include(self, doc):
    ...         return len(doc.text) >= self.min_chars
    """

    @abc.abstractmethod
    def include(self, doc: CorpusDocument) -> bool:
        """
        Return ``True`` if ``doc`` should be included in the corpus.

        Parameters
        ----------
        doc : CorpusDocument
            Document to evaluate. Must be a valid, validated instance.

        Returns
        -------
        bool
            ``True`` to include; ``False`` to discard.

        Notes
        -----
        Must never raise for a valid ``CorpusDocument``. Unexpected input_path
        should return ``False`` defensively rather than raising, unless the
        error indicates a programming error (e.g. ``None`` passed instead of
        a document).
        """


class NonBlankFilter(FilterBase):
    """
    Keep every document whose text holds a non-whitespace character.

    For documents whose every line is content: a short block of code
    (``y = 2``, a closing ``}``, ``end Foo``) is not noise, and
    :class:`DefaultFilter`, built for prose, would drop it.
    :class:`CodeAwareFilter` applies this rule to code and
    :class:`DefaultFilter` to the rest.

    Examples
    --------
    >>> f = NonBlankFilter()
    >>> f.include(CorpusDocument.create("f.py", 0, "}"))
    True
    >>> f.include(CorpusDocument.create("f.py", 1, "42"))
    True
    """

    def include(self, doc: CorpusDocument) -> bool:
        """Return ``True`` when *doc*'s text is not blank."""
        return bool(doc.text and doc.text.strip())

    def __repr__(self) -> str:
        return "NonBlankFilter()"


class CodeAwareFilter(FilterBase):
    """
    Keep code and timed text that are not blank; filter the rest as prose.

    The default filter of every reader. A document is kept when it holds a
    non-whitespace character and either its ``section_type`` is
    :attr:`SectionType.CODE` (a block of source code, a notebook code cell
    or its output) or it carries a ``timecode_start`` (a subtitle cue, a
    transcript segment of audio or video): in code a short block is content,
    and in timed media a short cue ("Yes.", "Okay.") is part of what was
    said, which :class:`DefaultFilter`'s word count would drop. Any other
    document is judged by *prose*. The rule follows the document, not the
    reader, so code or subtitles read from inside an archive are kept the
    same way.

    Parameters
    ----------
    prose : FilterBase or None, optional
        The filter for documents that are not code. ``None`` (default):
        :class:`DefaultFilter` with its defaults.

    Examples
    --------
    >>> f = CodeAwareFilter()
    >>> f.include(CorpusDocument.create("f.py", 0, "}", section_type=SectionType.CODE))
    True
    >>> f.include(CorpusDocument.create("f.txt", 0, "}"))
    False
    >>> f.include(
    ...     CorpusDocument.create(
    ...         "talk.srt", 0, "Yes.", timecode_start=1.0, timecode_end=1.5
    ...     )
    ... )
    True
    """

    def __init__(self, prose: FilterBase | None = None) -> None:
        if prose is not None and not isinstance(prose, FilterBase):
            raise TypeError(
                f"CodeAwareFilter.prose must be a FilterBase or None; got {prose!r}."
            )
        self.prose: FilterBase = DefaultFilter() if prose is None else prose
        self._code = NonBlankFilter()

    def include(self, doc: CorpusDocument) -> bool:
        """Return ``True`` when *doc* is non-blank code or timed text, or prose *prose* keeps."""
        kind = getattr(doc.section_type, "value", doc.section_type)
        if kind == SectionType.CODE.value or doc.timecode_start is not None:
            return self._code.include(doc)
        return self.prose.include(doc)

    def __repr__(self) -> str:
        return f"CodeAwareFilter(prose={self.prose!r})"


class DefaultFilter(FilterBase):
    r"""
    Standard noise filter ported and improved from remarx's ``include_sentence``.

    Rejects a document when **any** of the following is true:

    1. The text contains no Unicode letter characters (punctuation/digit-only).
    2. The word count is less than ``min_words``.
    3. The text has fewer than ``min_chars`` non-whitespace characters
       (spaces, tabs and line breaks are not content, so ``"p. 56, 57."``
       counts 8, not 10).

    Parameters
    ----------
    min_words : int, optional
        Minimum number of words, counted as ``word_count`` says. Default:
        ``3``.
    min_chars : int, optional
        Minimum number of non-whitespace characters. Default: ``10``.
    word_count : {"script", "whitespace"} or callable, optional
        How words are counted. ``"script"`` uses :func:`_count_words`: the
        whitespace tokens of scripts that separate words with spaces, and
        one word per character of Chinese, Japanese, Thai, Lao, Khmer,
        Myanmar and Tibetan, which do not. ``"whitespace"`` counts
        ``str.split()`` tokens, so a document in those scripts counts as
        one word and is dropped. A callable ``word_count(text) -> int``
        counts in its own way (a word segmenter, for example). Default:
        ``"script"``.

    Notes
    -----
    The letter check uses ``re.compile(r'[^\\W\\d_]', re.UNICODE)`` which
    matches any Unicode letter (including accented and non-Latin characters)
    while excluding digits and underscore. This is more robust than
    remarx's original ``^[\\W\\d]+$`` which could pass on some Unicode input_path.

    Examples
    --------
    >>> f = DefaultFilter(min_words=3, min_chars=10)
    >>> doc_ok = CorpusDocument.create("f.txt", 0, "Hello world test.")
    >>> doc_noise = CorpusDocument.create("f.txt", 1, "p. 56, 57.")
    >>> f.include(doc_ok)
    True
    >>> f.include(doc_noise)
    False
    """

    def __init__(
        self,
        min_words: int = 3,
        min_chars: int = 10,
        word_count: str | Callable[[str], int] = "script",
    ) -> None:
        """
        Filter.

        Parameters
        ----------
        min_words : int, optional
            Minimum word count.  Default: 3.
        min_chars : int, optional
            Minimum number of non-whitespace characters.  Default: 10.
        word_count : {"script", "whitespace"} or callable, optional
            How words are counted.  Default: ``"script"``.

        Raises
        ------
        TypeError
            If ``min_words`` or ``min_chars`` is not an int (a bool is not).
        ValueError
            If ``min_words`` or ``min_chars`` is negative, or ``word_count``
            is neither a known name nor callable.
        """
        for name, value in (("min_words", min_words), ("min_chars", min_chars)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"DefaultFilter.{name} must be an int; got {value!r}")
            if value < 0:
                raise ValueError(f"DefaultFilter.{name} must be >= 0; got {value!r}")
        if not (callable(word_count) or word_count in _WORD_COUNTS):
            raise ValueError(
                f"DefaultFilter.word_count must be one of {_WORD_COUNTS} or a"
                f" callable (text) -> int; got {word_count!r}."
            )
        self.min_words: int = min_words
        self.min_chars: int = min_chars
        self.word_count: str | Callable[[str], int] = word_count

    def _words(self, text: str) -> int:
        """Return the word count of *text* under :attr:`word_count`."""
        if self.word_count == "script":
            return _count_words(text)
        if self.word_count == "whitespace":
            return len(text.split())
        count = self.word_count(text)  # type: ignore[operator]
        if not (isinstance(count, int) and not isinstance(count, bool) and count >= 0):
            raise TypeError(
                "DefaultFilter.word_count must return a non-negative int;"
                f" got {count!r}."
            )
        return count

    def include(self, doc: CorpusDocument) -> bool:
        """
        Return ``True`` if ``doc`` passes all noise checks.

        Parameters
        ----------
        doc : CorpusDocument
            Document to evaluate.

        Returns
        -------
        bool
            ``True`` to include; ``False`` to discard.

        Notes
        -----
        Characters are counted without whitespace, inside the text as well
        as around it: whitespace is not content.
        """
        text = doc.text
        stripped = text.strip()

        # Guard: no letter characters → noise (punctuation, digits only)
        if not _LETTER_RE.search(stripped):
            return False

        # Guard: too few words
        if self.min_words and self._words(stripped) < self.min_words:
            return False

        # Guard: too few non-whitespace characters
        return self._has_min_chars(stripped)

    def _has_min_chars(self, text: str) -> bool:
        """
        Return ``True`` when *text* has at least ``min_chars`` non-whitespace characters.

        Stops counting once the threshold is reached, so a long document
        costs at most ``min_chars`` steps past its leading whitespace-free
        run, not a pass over the whole text.
        """
        if self.min_chars <= 0:
            return True
        if len(text) < self.min_chars:  # fewer characters of any kind
            return False
        seen = 0
        for ch in text:
            if not ch.isspace():
                seen += 1
                if seen >= self.min_chars:
                    return True
        return False

    def __repr__(self) -> str:  # noqa: D105
        return (
            f"DefaultFilter(min_words={self.min_words}, min_chars={self.min_chars},"
            f" word_count={self.word_count!r})"
        )


# ===========================================================================
# DocumentReader — file ingestion contract
# ===========================================================================


@dataclass
class DocumentReader(abc.ABC):
    """
    Abstract base class for all format-specific document readers.

    A ``DocumentReader`` reads a single source file of a known format and
    yields a stream of :class:`~scikitplot.corpus._schema.CorpusDocument`
    instances. Subclasses implement :meth:`get_raw_chunks` to produce raw
    ``{text, ...metadata}`` dicts; the concrete :meth:`get_documents` method
    handles chunking, filtering, and schema construction.

    Parameters
    ----------
    input_path : pathlib.Path
        Absolute or relative path to the source file. Must exist and be
        readable when :meth:`get_documents` is called.
    chunker : ChunkerBase or None, optional
        Chunking strategy to apply to each raw text block. When ``None``,
        no sub-chunking is performed — each raw chunk becomes exactly one
        ``CorpusDocument``. Default: ``None``.
    filter_ : FilterBase or None, optional
        Filter to apply after chunking. When ``None``, the
        :class:`DefaultFilter` with its default parameters is used.
        Pass a :class:`FilterBase` subclass to override; pass a no-op
        filter (``lambda doc: True``) to disable filtering entirely.
        Default: ``None`` (uses ``DefaultFilter``).
    filename_override : str or None, optional
        Override the ``input_path`` field in generated documents.
        Useful when the reader receives a temporary file but should label
        documents with the original filename. Default: ``None``.
    default_language : str or None, optional
        ISO 639-1 language code to assign to documents when the reader
        cannot detect language from the source. Default: ``None``.

    Attributes
    ----------
    file_type : str
        Single file extension this reader handles (lowercase, including leading
        dot). E.g. ``".txt"``, ``".xml"``, ``".zip"``.

        For readers that handle multiple extensions, define ``file_types``
        (plural) instead.  **Exactly one** of ``file_type`` or ``file_types``
        must be defined on every concrete subclass.
    file_types : list of str
        List of file extensions this reader handles (lowercase, leading dot).
        Use instead of ``file_type`` when a single reader class should be
        registered for several extensions — e.g. an image reader for
        ``[".png", ".jpg", ".jpeg", ".gif", ".webp"]``.

        When both ``file_type`` and ``file_types`` are defined on the same
        class, ``file_types`` takes precedence and ``file_type`` is ignored.

    Raises
    ------
    ValueError
        If the input file does not exist (:meth:`validate_input`).
    ValueError
        If ``file_type`` is not defined on a concrete subclass.

    See Also
    --------
    scikitplot.corpus._readers.TextReader : Plain-text file reader.
    scikitplot.corpus._readers.XMLReader : TEI/generic XML reader.
    scikitplot.corpus._readers.ALTOReader : ALTO-XML-in-ZIP reader.
    scikitplot.corpus._readers.PDFReader : PDF reader (pdfminer / pypdf).

    Notes
    -----
    **Registry pattern:** Every concrete ``DocumentReader`` subclass is
    automatically registered by file extension via ``__init_subclass__``.
    The ``create()`` factory uses this registry to instantiate the correct
    reader for a given file. Subclasses do not need to call any registration
    function explicitly.

    **Chunker injection:** The reader receives its chunker at construction
    time, not as a global default. This means different reader instances can
    use different chunkers for the same file type — e.g. sentence chunking for
    body text and paragraph chunking for footnotes.

    **Raw chunk contract:** :meth:`get_raw_chunks` must yield dicts that
    always contain a ``"text"`` key. All other keys are treated as metadata
    and are merged into ``CorpusDocument.metadata``.

    Examples
    --------
    Creating a reader via the factory:

    >>> from pathlib import Path
    >>> _ = Path("corpus.txt").write_text(
    ...     "The quick brown fox jumps over the lazy dog.", encoding="utf-8"
    ... )
    >>> reader = DocumentReader.create(Path("corpus.txt"))
    >>> for doc in reader.get_documents():
    ...     print(type(reader).__name__, doc.word_count)
    TextReader 9

    Implementing a minimal reader:

    >>> from dataclasses import dataclass
    >>> from typing import Generator, Dict, Any
    >>> @dataclass
    ... class MyReader(DocumentReader):
    ...     file_type = ".myext"
    ...
    ...     def get_raw_chunks(self):
    ...         yield {"text": self.input_path.read_text("utf-8")}
    """

    # ------------------------------------------------------------------
    # Class-level registry — populated automatically by __init_subclass__
    # ------------------------------------------------------------------

    _registry: ClassVar[dict[str, type[DocumentReader]]] = {}

    default_filter: ClassVar[Callable[[], FilterBase]] = CodeAwareFilter
    """
    Class variable: makes the filter used when ``filter_`` is ``None``.
    :class:`CodeAwareFilter`: code is kept when it is not blank, the rest is
    filtered as prose. A reader may set another.
    """
    """
    Internal mapping of ``file_extension → DocumentReader subclass``.
    Populated automatically when a concrete subclass is defined.
    Do not modify directly.
    """

    # ------------------------------------------------------------------
    # Required class variable — subclasses must define ONE of these
    # ------------------------------------------------------------------

    file_type: ClassVar[str | None]
    """
    Single file extension this reader handles (lowercase, including leading
    dot). E.g. ``".txt"``, ``".xml"``, ``".zip"``.

    For readers that handle multiple extensions, define ``file_types``
    (plural) instead.  **Exactly one** of ``file_type`` or ``file_types``
    must be defined on every concrete subclass.
    """

    file_types: ClassVar[list[str] | None]
    """
    List of file extensions this reader handles (lowercase, leading dot).
    Use instead of ``file_type`` when a single reader class should be
    registered for several extensions — e.g. an image reader for
    ``[".png", ".jpg", ".jpeg", ".gif", ".webp"]``.

    When both ``file_type`` and ``file_types`` are defined on the same
    class, ``file_types`` takes precedence and ``file_type`` is ignored.
    """

    # ------------------------------------------------------------------
    # Instance fields
    # ------------------------------------------------------------------

    input_path: pathlib.Path
    """
    Path to the source file.

    For URL-based readers (:class:`WebReader`, :class:`YouTubeReader`),
    pass ``pathlib.Path(url_string)`` here and set ``source_uri`` to the
    original URL string.  ``validate_input()`` is overridden in those
    subclasses to skip the file-existence check.
    """

    chunker: ChunkerBase | None = field(default=None)
    """
    Chunker to apply to each raw text block. ``None`` means each raw chunk
    is used as-is (one CorpusDocument per raw chunk).
    """

    filter_: FilterBase | None = field(default=None)
    """
    Filter applied after chunking. ``None`` uses the reader's
    :attr:`default_filter` (:class:`DefaultFilter` unless the reader says
    otherwise).
    """

    filename_override: str | None = field(default=None)
    """Override for the ``input_path`` label in generated documents."""

    default_language: str | None = field(default=None)
    """ISO 639-1 language code to assign when the source has no language info."""

    source_uri: str | None = field(default=None)
    """
    Original URI for URL-based readers (web pages, YouTube videos).

    Set this to the full URL string when ``input_path`` is a synthetic
    ``pathlib.Path`` wrapping a URL.  File-based readers leave this
    ``None``.

    Examples
    --------
    >>> reader = WebReader(
    ...     input_path=Path("https://example.com/article"),
    ...     source_uri="https://example.com/article",
    ... )
    """

    source_provenance: dict[str, Any] = field(default_factory=dict)
    """
    Provenance overrides propagated into every yielded ``CorpusDocument``.

    Keys may include ``"source_type"``, ``"source_title"``,
    ``"source_author"``, and ``"collection_id"``.
    Populated by :meth:`create` / :meth:`from_url` from their keyword
    arguments.
    """

    custom_extractor: Any | None = field(default=None, repr=False)
    """
    User-supplied extraction callable that **replaces** :meth:`get_raw_chunks`
    entirely for this reader instance.

    When set, :meth:`_iter_raw_chunks` calls
    ``custom_extractor(self.input_path, **custom_extractor_kwargs)`` and
    normalises the return value through
    :func:`~scikitplot.corpus._readers._custom.normalize_extractor_output`.
    The built-in :meth:`get_raw_chunks` implementation is **not** called.

    This hook is available on **every** reader class
    (``ALTOReader``, ``TextReader``, ``PDFReader``, ``ImageReader``, etc.)
    without any subclassing — simply pass a callable at construction time.

    Callable contract
    ::

        def my_extractor(path: pathlib.Path, **kwargs) -> ExtractorOutput

    where ``ExtractorOutput`` is ``str``, ``list[str]``, ``dict``, or
    ``list[dict]`` — the same contract as :class:`~scikitplot.corpus._readers.CustomReader`.

    Examples
    --------
    Override PDF extraction with ``pdfplumber`` for a single reader::

        import pdfplumber
        from pathlib import Path
        from scikitplot.corpus._base import DocumentReader

        def plumber_fn(path, **kw):
            with pdfplumber.open(path) as pdf:
                return [{"text": p.extract_text() or "", "page_number": i}
                        for i, p in enumerate(pdf.pages)]

        reader = DocumentReader.create(
            Path("report.pdf"),
            custom_extractor=plumber_fn,
        )
        docs = list(reader.get_documents())
    """

    custom_extractor_kwargs: dict[str, Any] = field(default_factory=dict)
    """
    Extra keyword arguments forwarded to :attr:`custom_extractor` on every
    invocation.  Merged into the call as ``**custom_extractor_kwargs``.

    Examples
    --------
    ::

        reader = DocumentReader.create(
            Path("report.pdf"),
            custom_extractor=my_fn,
            custom_extractor_kwargs={"password": "s3cret", "pages": [0, 1, 2]},
        )
    """

    max_text_chars: int | None = field(default=None)
    """
    Most characters of text one input may yield, over all its chunks.

    The bound on what a small input can expand into (compressed or
    repeated content). ``None`` (the default here): no limit, for formats
    whose text cannot outgrow their input, already bounded by their size
    limit. Readers of amplifying formats (``OfficeReader``, ``PDFReader``)
    default to 256 Mi characters. Counted as chunks stream, at the one
    place every chunk passes (:meth:`_iter_raw_chunks`), custom extractors
    included.
    """

    max_text_chars_per_byte: float | None = field(default=None)
    """
    Most characters of text per byte of the input file.

    Keeps the output, and so the work of extracting it, in proportion to
    the input: with it, the limit is the smaller of :attr:`max_text_chars`
    and ``max(max_text_chars_per_byte x file size, 1 Mi)`` characters (a
    small file may always yield 1 Mi). It covers compression, shared and
    repeated content alike. ``None`` (the default here): no ratio limit;
    ``OfficeReader`` and ``PDFReader`` default to 50 (ordinary documents
    yield under 10 characters per byte). Not applied when the input is not
    a file on disk.
    """

    on_text_limit: str = field(default="refuse")
    """
    What happens past the text limit (:attr:`max_text_chars`,
    :attr:`max_text_chars_per_byte`): ``"refuse"`` (default) raises
    ``ValueError``; ``"truncate"`` keeps exactly the first
    ``max_text_chars`` characters, marks the chunk it cuts
    ``text_truncated=True`` (none when the limit falls between chunks) and
    logs a warning either way.
    """

    _backend_outcomes: list[Any] = field(default_factory=list, init=False, repr=False)
    """Internal structured reports from optional backend cascades."""

    # ------------------------------------------------------------------
    # Post-init: resolve defaults
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """
        Resolve defaults, auto-bridge chunker, and validate ``custom_extractor``.

        Notes
        -----
        We cannot use a mutable :class:`DefaultFilter` as a field default
        directly (Python dataclass restriction). ``__post_init__`` is the
        canonical place to set mutable defaults.

        **CRITICAL-02 fix:** Any standalone new-style chunker
        (``SentenceChunker``, ``ParagraphChunker``, ``FixedWindowChunker``,
        ``WordChunker``, ``SemanticChunker``) passed as ``chunker=`` is
        automatically wrapped by :func:`~._chunkers._chunker_bridge.bridge_chunker`
        so that :meth:`get_documents` can always call
        ``self.chunker.chunk(text, metadata=raw_chunk)`` with a uniform
        keyword argument name, regardless of the chunker's native signature.
        ``ChunkerBase`` subclasses that already expose ``metadata=`` are
        returned as-is by :func:`bridge_chunker`.

        Raises
        ------
        TypeError
            If ``custom_extractor`` is provided but not callable.
        """
        if self.filter_ is None:
            object.__setattr__(self, "filter_", type(self).default_filter())
        # Coerce input_path to pathlib.Path if a string was passed
        if not isinstance(self.input_path, pathlib.Path):
            object.__setattr__(self, "input_path", pathlib.Path(self.input_path))
        # CRITICAL-02: auto-bridge standalone chunkers so get_documents() can
        # always call self.chunker.chunk(text, metadata=...) without knowing
        # whether the caller passed a ChunkerBase subclass or a new-style
        # standalone chunker.  Deferred import avoids triggering the full
        # _chunkers package load at module import time (important for
        # lightweight consumers that never use chunking).
        if self.chunker is not None:
            from ._chunkers._chunker_bridge import (  # noqa: PLC0415
                bridge_chunker as _bridge_chunker,
            )

            object.__setattr__(self, "chunker", _bridge_chunker(self.chunker))
        # Validate custom_extractor when provided
        if self.custom_extractor is not None and not callable(self.custom_extractor):
            raise TypeError(
                f"DocumentReader: custom_extractor must be callable or None; "
                f"got {type(self.custom_extractor).__name__!r}."
            )
        name = type(self).__name__
        if self.on_text_limit not in ("refuse", "truncate"):
            raise ValueError(
                f"{name}: on_text_limit must be 'refuse' or 'truncate';"
                f" got {self.on_text_limit!r}."
            )
        limit = self.max_text_chars
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise ValueError(
                f"{name}: max_text_chars must be an int > 0 or None; got {limit!r}."
            )
        ratio = self.max_text_chars_per_byte
        if ratio is not None and (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not 0 < ratio < float("inf")
        ):
            raise ValueError(
                f"{name}: max_text_chars_per_byte must be a finite number > 0"
                f" or None; got {ratio!r}."
            )

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @property
    def backend_reports(self) -> tuple[dict[str, Any], ...]:
        """Return structured optional-backend reports from the current run.

        Reports are JSON-compatible dictionaries.  They intentionally retain
        exception *type/message strings* rather than live exception objects,
        so fail-soft readers remain observable without retaining traceback
        object graphs.  :meth:`get_documents` clears old reports at the start
        of each run.

        Returns
        -------
        tuple of dict
            One report per backend operation that opted into central
            orchestration.  Empty when no optional backend operation ran.
        """
        reports: list[dict[str, Any]] = []
        for outcome in self._backend_outcomes:
            to_dict = getattr(outcome, "to_dict", None)
            if callable(to_dict):
                reports.append(to_dict())
        return tuple(reports)

    def clear_backend_reports(self) -> None:
        """Clear structured optional-backend reports on this reader instance."""
        self._backend_outcomes.clear()

    def _record_backend_outcome(self, outcome: Any) -> None:
        """Record one safe backend outcome without exposing live exceptions."""
        self._backend_outcomes.append(outcome)

    @property
    def file_name(self) -> str:
        """
        Effective filename used in document labels.

        Returns ``filename_override`` when set; otherwise returns
        ``input_path.name``.

        Returns
        -------
        str
            File name string (not a full path).

        Examples
        --------
        >>> from pathlib import Path
        >>> from scikitplot.corpus._readers import TextReader
        >>> reader = TextReader(input_path=Path("/data/corpus.txt"))
        >>> reader.file_name
        'corpus.txt'
        """
        return self.filename_override or self.input_path.name

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    def validate_input(self) -> None:
        """
        Assert that the input file exists and is readable.

        Raises
        ------
        ValueError
            If ``input_path`` does not exist or is not a regular file.

        Notes
        -----
        Called automatically by :meth:`get_documents` before iterating.
        Can also be called eagerly after construction to fail fast.

        Examples
        --------
        >>> from pathlib import Path
        >>> reader = DocumentReader.create(Path("missing.txt"))
        >>> reader.validate_input()
        Traceback (most recent call last):
            ...
        ValueError: Input file does not exist: missing.txt
        """
        if not self.input_path.exists():
            raise ValueError(f"Input file does not exist: {self.input_path}")
        if not self.input_path.is_file():
            raise ValueError(f"Input path is not a regular file: {self.input_path}")

    # ------------------------------------------------------------------
    # Abstract interface — subclasses must implement
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def get_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Yield raw text chunks with associated metadata from the source file.

        Every yielded dict **must** contain a ``"text"`` key mapping to a
        non-empty string. All other keys are treated as metadata and merged
        into ``CorpusDocument.metadata``.

        Yields
        ------
        dict
            Mapping with at minimum ``{"text": str}`` plus any format-specific
            metadata fields (e.g. ``"page_number"``, ``"section_type"``,
            ``"author"``, ``"title"``).

        Raises
        ------
        ValueError
            For recoverable format errors (e.g. no valid pages found in
            a ZIP archive).
        OSError
            Propagated from file I/O on unrecoverable read errors.

        Notes
        -----
        Implementations should yield lazily (as a generator, not building
        a list) to keep memory usage proportional to chunk size, not file size.

        The ``"section_type"`` key, if present, must be a :class:`SectionType`
        value or a plain string coercible to one. The ``"text"`` value must
        be a plain string — no XML nodes or bytes.
        """

    def _iter_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """
        Dispatch raw chunk generation to :attr:`custom_extractor` or
        :meth:`get_raw_chunks`.

        When :attr:`custom_extractor` is set, calls it with
        ``(self.input_path, **self.custom_extractor_kwargs)`` and normalises
        the return value via
        :func:`~scikitplot.corpus._readers._custom.normalize_extractor_output`.
        When :attr:`custom_extractor` is ``None``, delegates to
        :meth:`get_raw_chunks` (the normal format-specific implementation).

        This method is the **sole** call-site inside :meth:`get_documents`;
        it replaces the previous direct call to ``get_raw_chunks()`` so that
        the customisation hook intercepts the full extraction path without
        requiring subclassing.

        Yields
        ------
        dict
            Raw chunk dicts with at minimum ``{"text": str}``.

        Raises
        ------
        RuntimeError
            If ``custom_extractor`` is set and raises during extraction.
        TypeError
            If the extractor returns an unsupported type.

        Notes
        -----
        **Developer note:** All built-in readers (``ALTOReader``,
        ``AudioReader``, ``ImageReader``, ``MarkdownReader``, ``PDFReader``,
        ``ReSTReader``, ``TEIReader``, ``TextReader``, ``VideoReader``,
        ``WebReader``, ``XMLReader``, ``YouTubeReader``, ``ZipReader``,
        ``DummyReader``) inherit this dispatch for free — no per-reader
        changes needed.
        """  # noqa: D205
        if self.custom_extractor is not None:
            chunks = self._iter_custom_extractor_chunks()
        else:
            chunks = self.get_raw_chunks()
        yield from self._within_text_limit(chunks)

    def _text_limit(self) -> tuple[int | None, str, str]:
        """
        Return the text limit in force: ``(characters, option, description)``.

        The smaller of :attr:`max_text_chars` and, for a file on disk,
        ``max(max_text_chars_per_byte x size, _TEXT_RATIO_FLOOR)``;
        ``(None, "", "")`` when neither applies. *option* names the setting
        that decides, for the message.
        """
        limit = self.max_text_chars
        option = "max_text_chars"
        described = "" if limit is None else f"max_text_chars={limit:,} characters"
        ratio = self.max_text_chars_per_byte
        if ratio is not None:
            try:
                size = (
                    self.input_path.stat().st_size
                    if self.input_path.is_file()
                    else None
                )
            except OSError:
                size = None
            if size is not None:
                by_size = max(math.ceil(ratio * size), _TEXT_RATIO_FLOOR)
                if limit is None or by_size < limit:
                    limit = by_size
                    option = "max_text_chars_per_byte"
                    described = (
                        f"{by_size:,} characters for a file of {size:,} bytes"
                        f" (max_text_chars_per_byte={ratio})"
                    )
        return limit, option, described

    def _within_text_limit(
        self, chunks: Iterator[dict[str, Any]]
    ) -> Generator[dict[str, Any], None, None]:
        """
        Pass *chunks* through while their text stays within :attr:`max_text_chars`.

        Parameters
        ----------
        chunks : iterator of dict
            Raw chunks, each with ``"text"``.

        Yields
        ------
        dict
            The chunks; with ``on_text_limit="truncate"``, the one that
            crosses the limit is cut to fit and marked ``text_truncated``.

        Raises
        ------
        ValueError
            Past the limit, with ``on_text_limit="refuse"``.

        Notes
        -----
        The count is taken as chunks stream, so at most one chunk is built
        past the limit, never the whole input. Applying it twice to the same
        stream changes nothing (idempotent): a truncated stream is exactly
        at the limit.
        """
        limit, option, described = self._text_limit()
        if limit is None:
            yield from chunks
            return
        used = 0
        for chunk in chunks:
            text = chunk.get("text") or ""
            if used + len(text) <= limit:
                used += len(text)
                yield chunk
                continue
            message = (
                f"{type(self).__name__}: {self.file_name} yields more than"
                f" {described} of text"
            )
            if self.on_text_limit == "refuse":
                raise ValueError(
                    f"{message}. Pass a larger {option} (or None), or"
                    " on_text_limit='truncate' to keep the text up to the"
                    " limit."
                )
            logger.warning("%s; truncated (on_text_limit='truncate').", message)
            if limit > used:
                chunk["text"] = text[: limit - used]
                if "raw_text" in chunk:
                    chunk["raw_text"] = chunk["text"]
                chunk["text_truncated"] = True
                yield chunk
            return

    def _iter_custom_extractor_chunks(
        self,
        *,
        source_type: SourceType | None = None,
        section_type: SectionType | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Run and normalise :attr:`custom_extractor` in one shared place.

        This helper is used by :meth:`_iter_raw_chunks` and may also be used by
        concrete readers that intentionally preserve direct ``get_raw_chunks``
        support for custom extractors.  Centralising it keeps exception
        wrapping, logging, kwargs forwarding, and output normalisation
        identical across reader classes.
        """
        if self.custom_extractor is None:
            return

        from ._readers._custom import (  # noqa: PLC0415
            normalize_extractor_output,
        )

        extractor_name = getattr(
            self.custom_extractor, "__name__", repr(self.custom_extractor)
        )
        logger.info(
            "%s: dispatching to custom_extractor %r.",
            self.file_name,
            extractor_name,
        )
        kw: dict[str, Any] = self.custom_extractor_kwargs or {}
        try:
            raw = self.custom_extractor(self.input_path, **kw)
        except Exception as exc:
            raise RuntimeError(
                f"{self.file_name}: custom_extractor {extractor_name!r} "
                f"raised an error: {exc}"
            ) from exc
        yield from normalize_extractor_output(
            raw,
            source_type=(
                self._custom_extractor_source_type()
                if source_type is None
                else source_type
            ),
            section_type=(
                self._custom_extractor_section_type()
                if section_type is None
                else section_type
            ),
        )

    def _custom_extractor_source_type(self) -> SourceType:
        """
        Source type applied to chunks produced via :attr:`custom_extractor`.

        Subclasses whose format implies a fixed source type override this
        method to return their canonical value (e.g. ``ImageReader`` returns
        :attr:`~scikitplot.corpus._schema.SourceType.IMAGE`,
        ``AudioReader`` returns
        :attr:`~scikitplot.corpus._schema.SourceType.AUDIO`).

        The base implementation returns
        :attr:`~scikitplot.corpus._schema.SourceType.UNKNOWN`, which
        preserves the previous behaviour for all readers that do not override
        this hook (``TextReader``, ``PDFReader``, ``XMLReader``, etc.).

        Returns
        -------
        SourceType
            Default source type for custom-extractor chunks.

        Notes
        -----
        This hook is called **only** inside :meth:`_iter_raw_chunks` when
        :attr:`custom_extractor` is not ``None``.  It is never called on the
        normal :meth:`get_raw_chunks` path.
        """
        return SourceType.UNKNOWN

    def _custom_extractor_section_type(self) -> SectionType:
        """
        Section type applied to chunks produced via :attr:`custom_extractor`.

        Override in subclasses that require a non-text default section type.
        The base implementation returns
        :attr:`~scikitplot.corpus._schema.SectionType.TEXT`.

        Returns
        -------
        SectionType
            Default section type for custom-extractor chunks.

        Notes
        -----
        This hook is called **only** inside :meth:`_iter_raw_chunks` when
        :attr:`custom_extractor` is not ``None``.  It is never called on the
        normal :meth:`get_raw_chunks` path.
        """
        return SectionType.TEXT

    # ------------------------------------------------------------------
    # Concrete pipeline method — builds CorpusDocuments from raw chunks
    # ------------------------------------------------------------------

    def get_documents(self) -> Generator[CorpusDocument, None, None]:  # noqa: PLR0912
        """
        Yield validated :class:`~scikitplot.corpus._schema.CorpusDocument`
        instances for the input file.

        Orchestrates the full per-file pipeline:

        1. :meth:`validate_input` — fail fast if file is missing.
        2. :meth:`get_raw_chunks` — format-specific text extraction.
        3. Chunker (if set) — sub-segments each raw block.
        4. :class:`CorpusDocument` construction with validated schema.
        5. Filter — discards noise documents.

        Yields
        ------
        CorpusDocument
            Validated documents that passed the filter.

        Raises
        ------
        ValueError
            If the input file is missing or the format is invalid.

        Notes
        -----
        The global ``chunk_index`` counter is monotonically increasing across
        **all** raw chunks and sub-chunks for a single file, ensuring that
        ``(input_path, chunk_index)`` is a unique key within one reader run.

        Omitted-document statistics are logged at INFO level after processing
        each file.

        Examples
        --------
        >>> from pathlib import Path
        >>> _ = Path("corpus.txt").write_text(
        ...     "A sentence long enough to pass the default filter.", encoding="utf-8"
        ... )
        >>> reader = DocumentReader.create(Path("corpus.txt"))
        >>> docs = list(reader.get_documents())
        >>> len(docs), all(isinstance(d, CorpusDocument) for d in docs)
        (1, True)
        """  # noqa: D205
        self.validate_input()
        # Reports describe the current reader run only; stale degradation from
        # a previous iteration must never be mistaken for this run's outcome.
        self.clear_backend_reports()

        chunk_index: int = 0
        omitted: int = 0
        included: int = 0
        # Characters in the earlier texts of this source: a chunker counts
        # from the start of the one text that it was given.
        text_offset: int = 0
        raw_text: str = ""

        for raw_chunk in self._iter_raw_chunks():
            text_offset += len(raw_text)
            raw_text = raw_chunk.get("text", "")

            # Determine chunking strategy label
            chunking_strategy = (
                self.chunker.strategy
                if self.chunker is not None
                else ChunkingStrategy.NONE
            )

            # Determine section type from raw chunk metadata
            raw_section = raw_chunk.get("section_type", SectionType.TEXT)
            try:
                section_type = SectionType(raw_section)
            except ValueError:
                logger.warning(
                    "%s: unknown section_type %r in raw chunk; defaulting to TEXT.",
                    self.file_name,
                    raw_section,
                )
                section_type = SectionType.TEXT

            # Split raw chunk keys: promoted → first-class fields,
            # rest → metadata. Keys "text" and "section_type" are consumed.
            promoted: dict[str, Any] = {}
            chunk_metadata: dict[str, Any] = {}
            # Aggregate/container readers may provide a logical source label
            # for an individual child member (for example
            # ``archive.zip/report.pdf``).  Keep that label first-class rather
            # than leaking it into metadata or collapsing it to the outer
            # container's filename.
            raw_input_path = raw_chunk.get("input_path")

            for k, v in raw_chunk.items():
                if k in ("text", "section_type", "input_path"):
                    continue
                if k in _PROMOTED_RAW_KEYS:
                    promoted[k] = v
                else:
                    chunk_metadata[k] = v

            # Merge source_provenance (reader-level) under chunk-level values
            provenance: dict[str, Any] = {**self.source_provenance, **promoted}

            # Sub-chunk the raw text (or wrap in a single synthetic Chunk)
            # CRITICAL-02 (Phase 2): chunker.chunk() now returns ChunkResult;
            # iterate chunk_result.chunks directly.  The old ChunkedTextList
            # list-of-tuples path is retired.
            if self.chunker is not None and raw_text.strip():
                chunk_result: ChunkResult = self.chunker.chunk(
                    raw_text, metadata=raw_chunk
                )
                _sub_chunk_items: list[Chunk] = chunk_result.chunks
                # R3-3: spans index the chunker's input unless it preprocessed
                # the text first (review F2); a derived text (WordChunker) is
                # not a slice even when its span is known.
                _span_basis = (chunk_result.metadata or {}).get("span_basis", "input")
                _inner = getattr(self.chunker, "inner", self.chunker)
                _text_is_slice = bool(getattr(_inner, "text_is_source_slice", False))
            elif raw_text.strip():
                # No chunker — single synthetic Chunk preserving the raw text
                _sub_chunk_items = [
                    Chunk(text=raw_text, start_char=0, end_char=len(raw_text))
                ]
                _span_basis, _text_is_slice = "input", True
            else:
                _sub_chunk_items = []
                _span_basis, _text_is_slice = "input", True
            _spans_index_parent = _span_basis == "input" and (
                provenance.get("raw_text") in (None, raw_text)
            )

            # R4-2: doc_id of each yielded sub-chunk by its position, so a child
            # chunk that names its parent (metadata "parent_chunk") gets that
            # document's id as parent_doc_id; positions whose document the
            # filter dropped are remembered apart, so a child never names a
            # document that was not yielded.
            _sub_doc_ids: dict[int, str] = {}
            _sub_omitted: set[int] = set()
            for _sub_idx, _chunk in enumerate(_sub_chunk_items):
                chunk_text: str = _chunk.text
                if not chunk_text.strip():
                    omitted += 1
                    continue
                # R3-3: the document's span is the chunk's *context* span, the
                # region its text comes from (it used to be the anchor start
                # plus len(text), the wrong region for an overlap chunk). The
                # anchor is recorded when it differs. A chunker with offsets
                # disabled reports (0, 0): the span is unknown, not (0, len).
                span_start, span_end = getattr(
                    _chunk, "context_span", (_chunk.start_char, _chunk.end_char)
                )
                if span_start == span_end == 0 and chunk_text:
                    char_start: int | None = None
                    char_end: int | None = None
                else:
                    char_start, char_end = span_start, span_end
                doc_metadata = dict(chunk_metadata)
                anchor = (_chunk.start_char, _chunk.end_char)
                if char_start is not None and anchor != (char_start, char_end):
                    doc_metadata["anchor_span"] = list(anchor)
                if _span_basis != "input":
                    # The spans index the preprocessed text (NFC, stripped
                    # controls), not this document's source text.
                    doc_metadata["span_basis"] = _span_basis

                # Per-chunk metadata from the bridge (includes "multilang")
                per_chunk_meta: dict[str, Any] = (
                    dict(_chunk.metadata) if _chunk.metadata else {}
                )
                parent_doc_id = provenance.get("parent_doc_id")
                if "parent_chunk" in per_chunk_meta:
                    position = per_chunk_meta["parent_chunk"]
                    if (
                        isinstance(position, int)
                        and not isinstance(position, bool)
                        and position in _sub_omitted
                    ):
                        # The filter dropped the parent: no link to a document
                        # that is not yielded (nor to the source's own parent,
                        # which would skip a level); say so instead.
                        doc_metadata["parent_omitted"] = True
                        parent_doc_id = None
                    elif (
                        isinstance(position, bool)
                        or not isinstance(position, int)
                        or position not in _sub_doc_ids
                    ):
                        raise ValueError(
                            f"{self.file_name}: chunk {_sub_idx} names parent chunk"
                            f" {position!r}, which is not an earlier chunk with a"
                            " document of this result."
                        )
                    else:
                        parent_doc_id = _sub_doc_ids[position]
                for key in (
                    "chunk_role",
                    "parent_span",
                    "heading_path",
                    "section_level",
                    "block",
                ):
                    if key in per_chunk_meta:
                        value = per_chunk_meta[key]
                        doc_metadata[key] = (
                            list(value) if isinstance(value, tuple) else value
                        )
                if "heading_starts" in per_chunk_meta:
                    doc_metadata["heading_starts"] = [
                        text_offset + start
                        for start in per_chunk_meta["heading_starts"]
                    ]

                # Coerce source_type from string to enum if needed
                raw_st = provenance.get("source_type", SourceType.UNKNOWN)
                try:
                    resolved_source_type = (
                        raw_st if isinstance(raw_st, SourceType) else SourceType(raw_st)
                    )
                except ValueError:
                    logger.warning(
                        "%s: unknown source_type %r in raw chunk; using UNKNOWN.",
                        self.file_name,
                        raw_st,
                    )
                    resolved_source_type = SourceType.UNKNOWN

                # Extract multilang bundle from chunk metadata.
                # Populated by MultilangMixin._ml_enrich_chunk() when enabled.
                # CRITICAL-02: per_chunk_meta comes from _chunk.metadata directly.
                ml: dict[str, Any] = per_chunk_meta.get("multilang") or {}

                doc = CorpusDocument.create(
                    input_path=(
                        str(raw_input_path)
                        if raw_input_path not in (None, "")
                        else self.file_name
                    ),
                    chunk_index=chunk_index,
                    text=chunk_text,
                    section_type=section_type,
                    chunking_strategy=chunking_strategy,
                    language=self.default_language,
                    char_start=char_start,
                    char_end=char_end,
                    metadata=doc_metadata,
                    source_type=resolved_source_type,
                    source_title=provenance.get("source_title"),
                    source_author=provenance.get("source_author"),
                    source_date=provenance.get("source_date"),
                    collection_id=provenance.get("collection_id"),
                    url=provenance.get("url"),
                    doi=provenance.get("doi"),
                    isbn=provenance.get("isbn"),
                    page_number=provenance.get("page_number"),
                    paragraph_index=provenance.get("paragraph_index"),
                    line_number=provenance.get("line_number"),
                    parent_doc_id=parent_doc_id,
                    act=provenance.get("act"),
                    scene_number=provenance.get("scene_number"),
                    timecode_start=provenance.get("timecode_start"),
                    timecode_end=provenance.get("timecode_end"),
                    confidence=provenance.get("confidence"),
                    ocr_engine=provenance.get("ocr_engine"),
                    bbox=provenance.get("bbox"),
                    # raw_text: per-chunk verbatim source text: ml["raw_text"]
                    # (MultilangMixin) when the spans index the parent, else
                    # _slice_raw_text's chain. None when the chunk's region of
                    # the parent is unknown (Rule 117).
                    raw_text=(
                        ml["raw_text"]
                        if "raw_text" in ml and _spans_index_parent
                        else _slice_raw_text(
                            provenance.get("raw_text"),
                            per_chunk_meta,
                            None if char_start is None else (char_start, char_end),
                            chunked_text=raw_text,
                            spans_index_parent=_spans_index_parent,
                            only_chunk=len(_sub_chunk_items) == 1,
                            chunk_text=chunk_text,
                            text_is_source_slice=_text_is_slice,
                        )
                    ),
                    # normalized_text: populated ONLY by TextNormalizer post-pipeline.
                    #
                    # Do NOT place ml["raw_text"] here. The previous design put the
                    # pre-NFC OCR text in normalized_text as a "back-reference", but
                    # TextNormalizer.normalize_documents() skips any document where
                    # normalized_text is not None (line 435 of _text_normalizer.py).
                    # This caused SemanticChunker + include_raw_text=True documents to
                    # never receive NFKC normalization — a silent correctness failure.
                    # The dedicated raw_text field (above) now serves that purpose.
                    normalized_text=provenance.get("normalized_text"),
                    tokens=provenance.get("tokens"),
                    lemmas=provenance.get("lemmas"),
                    stems=provenance.get("stems"),
                    keywords=provenance.get("keywords"),
                    # ── Multilang fields (populated from chunk.metadata) ─────
                    # These map chunk.metadata["multilang"] → CorpusDocument fields.
                    # CRITICAL-02: sourced from _chunk.metadata directly (not ChunkedTextList).
                    # All are None when MultilangConfig is disabled or not set.
                    #
                    # Rule: ALWAYS key-presence, NEVER `or` fallback.
                    # `or` swallows every falsy value — 0, False, [], "" — each of
                    # which is a distinct, informative state that must be preserved:
                    #   is_mixed_script=False  → analysis ran, text is single-script
                    #   script_spans=[]        → analysis ran, no spans found
                    #   morphemes=[]           → semanteme analysis found no morphemes
                    # Using `x or fallback` would silently replace any of these with
                    # the provenance value, producing incorrect output with no error.
                    script=(
                        ml["script"] if "script" in ml else provenance.get("script")
                    ),
                    script_direction=(
                        ml["script_direction"]
                        if "script_direction" in ml
                        else provenance.get("script_direction")
                    ),
                    grapheme_count=(
                        ml["grapheme_count"]
                        if "grapheme_count" in ml
                        else provenance.get("grapheme_count")
                    ),
                    codepoint_count=(
                        ml["codepoint_count"]
                        if "codepoint_count" in ml
                        else provenance.get("codepoint_count")
                    ),
                    is_mixed_script=(
                        ml["is_mixed_script"]
                        if "is_mixed_script" in ml
                        else provenance.get("is_mixed_script")
                    ),
                    script_spans=(
                        ml["script_spans"]
                        if "script_spans" in ml
                        else provenance.get("script_spans")
                    ),
                    chunking_unit=(
                        ml["chunking_unit"]
                        if "chunking_unit" in ml
                        else provenance.get("chunking_unit")
                    ),
                    semanteme_count=(
                        ml["semanteme_count"]
                        if "semanteme_count" in ml
                        else provenance.get("semanteme_count")
                    ),
                    morphemes=(
                        ml["morphemes"]
                        if "morphemes" in ml
                        else provenance.get("morphemes")
                    ),
                    script_model_version=(
                        ml["script_model_version"]
                        if "script_model_version" in ml
                        else provenance.get("script_model_version")
                    ),
                )
                chunk_index += 1

                # Apply filter
                assert (  # noqa: S101
                    self.filter_ is not None
                )  # always set in __post_init__  # noqa: S101
                if not self.filter_.include(doc):
                    omitted += 1
                    _sub_omitted.add(_sub_idx)
                    continue
                _sub_doc_ids[_sub_idx] = doc.doc_id

                included += 1
                yield doc

        logger.info(
            "%s: yielded %d documents, omitted %d (filter/empty).",
            self.file_name,
            included,
            omitted,
        )
        # This stores the counts as instance attributes that the pipeline can read.
        self._last_n_included = included
        self._last_n_omitted = omitted

    # ------------------------------------------------------------------
    # Registry classmethods
    # ------------------------------------------------------------------

    @classmethod
    def supported_types(cls) -> list[str]:
        """
        Return a sorted list of file extensions supported by registered readers.

        Returns
        -------
        list of str
            Lowercase file extensions, each including the leading dot.
            E.g. ``['.pdf', '.txt', '.xml', '.zip']``.

        Examples
        --------
        >>> types = DocumentReader.supported_types()
        >>> {".pdf", ".txt", ".xml", ".zip"} <= set(types), types == sorted(types)
        (True, True)
        """
        return sorted(cls._registry.keys())

    @classmethod
    def subclass_by_type(cls) -> dict[str, type[DocumentReader]]:
        """
        Return a copy of the extension → reader class registry.

        Returns
        -------
        dict
            Mapping of file extension (str) → reader class. Returns a
            shallow copy so callers cannot accidentally mutate the registry.

        Examples
        --------
        >>> registry = DocumentReader.subclass_by_type()
        >>> ".txt" in registry
        True
        """
        return dict(cls._registry)

    # Downloadable URL extensions — used by from_url() stage-1 check.
    _DOWNLOADABLE_EXTENSIONS: ClassVar[frozenset[str]] = frozenset(
        {
            ".pdf",
            ".doc",
            ".docx",
            ".odt",
            ".rtf",
            # Every other extension OfficeReader reads.
            ".docm",
            ".dotx",
            ".dotm",
            ".ott",
            ".fodt",
            ".xlsm",
            ".xltx",
            ".xltm",
            ".ots",
            ".fods",
            ".pptx",
            ".pptm",
            ".potx",
            ".potm",
            ".ppsx",
            ".ppsm",
            ".odp",
            ".otp",
            ".fodp",
            ".odg",
            ".otg",
            ".fodg",
            ".dot",
            ".wbk",
            ".xlt",
            ".ppt",
            ".pot",
            ".pps",
            ".odf",
            ".csv",
            ".tsv",
            ".xlsx",
            ".xls",
            ".ods",
            ".txt",
            ".md",
            ".rst",
            ".xml",
            ".json",
            ".jsonl",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".webp",
            ".tiff",
            ".tif",
            ".bmp",
            ".svg",
            ".mp3",
            ".wav",
            ".flac",
            ".ogg",
            ".m4a",
            ".wma",
            ".aac",
            ".aiff",
            ".opus",
            ".mp4",
            ".avi",
            ".mkv",
            ".mov",
            ".webm",
            ".m4v",
            ".wmv",
            ".flv",
            ".zip",
            ".tar",
            ".gz",
            ".bz2",
            ".xz",
            ".7z",
            ".py",
            ".js",
            ".ts",
            ".java",
            ".c",
            ".cpp",
            ".go",
            ".rs",
        }
    )

    @classmethod
    def _build_prov(
        cls,
        *,
        source_type: SourceType | None = None,
        source_title: str | None = None,
        source_author: str | None = None,
        source_date: str | None = None,
        collection_id: str | None = None,
        doi: str | None = None,
        isbn: str | None = None,
    ) -> dict[str, Any]:
        """Build a clean source_provenance dict, excluding None values."""
        prov: dict[str, Any] = {}
        if source_type is not None:
            prov["source_type"] = source_type
        if source_title is not None:
            prov["source_title"] = source_title
        if source_author is not None:
            prov["source_author"] = source_author
        if source_date is not None:
            prov["source_date"] = source_date
        if collection_id is not None:
            prov["collection_id"] = collection_id
        if doi is not None:
            prov["doi"] = doi
        if isbn is not None:
            prov["isbn"] = isbn
        return prov

    @classmethod
    def create(
        cls,
        *input_path: str | pathlib.Path,
        chunker: ChunkerBase | None = None,
        filter_: FilterBase | None = None,
        filename_override: str | None = None,
        default_language: str | None = None,
        source_type: SourceType | list[SourceType | None] | None = None,
        source_title: str | None = None,
        source_author: str | None = None,
        source_date: str | None = None,
        collection_id: str | None = None,
        doi: str | None = None,
        isbn: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Instantiate the appropriate reader for one or more sources.

        Accepts any mix of file paths, URL strings, and
        :class:`pathlib.Path` objects — in any order.  URL strings (those
        starting with ``http://`` or ``https://``) are automatically
        detected and routed to :meth:`from_url`; everything else is treated
        as a local file path and dispatched by extension via the registry.

        Parameters
        ----------
        *input_path : str or pathlib.Path
            One or more source paths or URL strings.  Each element is
            classified independently:

            * ``str`` matching ``^https?://`` (case-insensitive) — treated
              as a URL and routed to :meth:`from_url`.  **Must be passed as
              a plain ``str``, not wrapped in** ``pathlib.Path``; wrapping
              collapses the double-slash (``https://`` → ``https:/``) and
              breaks URL detection.
            * ``str`` not matching the URL pattern — treated as a local
              file path and converted to :class:`pathlib.Path` internally.
            * :class:`pathlib.Path` — always treated as a local file path
              and dispatched by extension via the reader registry.

            Pass a single value for the common case; pass multiple values
            to get a :class:`_MultiSourceReader` that chains all their
            documents in order.
        chunker : ChunkerBase or None, optional
            Chunker injected into every reader. Default: ``None``.
        filter_ : FilterBase or None, optional
            Filter injected into every reader. Default: ``None``
            (:class:`DefaultFilter`).
        filename_override : str or None, optional
            Override the ``input_path`` label.  Only applied when
            *input_path* contains exactly one source.  Default: ``None``.
        default_language : str or None, optional
            ISO 639-1 language code applied to all sources.
            Default: ``None``.
        source_type : SourceType, list[SourceType or None], or None, optional
            Semantic label for the source kind.  When *input_path* has more
            than one element you may pass a list of the same length to
            assign a distinct type per source; ``None`` entries in the
            list mean "infer from extension / URL".  A single value is
            broadcast to all sources.  Default: ``None``.
        source_title : str or None, optional
            Title propagated into every yielded document. Default: ``None``.
        source_author : str or None, optional
            Author propagated into every yielded document. Default: ``None``.
        source_date : str or None, optional
            ISO 8601 publication date. Default: ``None``.
        collection_id : str or None, optional
            Corpus collection identifier. Default: ``None``.
        doi : str or None, optional
            Digital Object Identifier (file sources only). Default: ``None``.
        isbn : str or None, optional
            ISBN (file sources only). Default: ``None``.
        **kwargs : Any
            Extra keyword arguments forwarded verbatim to each concrete
            reader constructor (e.g. ``transcribe=True`` for
            :class:`AudioReader`, ``backend="easyocr"`` for
            :class:`ImageReader`).

        Returns
        -------
        DocumentReader
            A single reader when *input_path* has exactly one element (backward
            compatible with every existing call site).  A
            :class:`_MultiSourceReader` when *input_path* has more than one
            element — it implements the same ``get_documents()`` interface
            and chains documents from all sub-readers in order.

        Raises
        ------
        ValueError
            If *input_path* is empty, or if a source URL is invalid, or if no
            reader is registered for a file's extension.
        TypeError
            If any element of *input_path* is not a ``str`` or
            :class:`pathlib.Path`.

        Notes
        -----
        **URL auto-detection:** A ``str`` element is treated as a URL when
        it matches ``^https?://`` (case-insensitive).  All other strings
        and all :class:`pathlib.Path` objects are treated as local file
        paths.  This means you no longer need to call :meth:`from_url`
        explicitly — just pass the URL string to :meth:`create`.

        **Per-source source_type:** When passing multiple input_path with
        different media types, supply a list::

            DocumentReader.create(
                Path("podcast.mp3"),
                "report.pdf",
                "https://iris.who.int/.../content",  # returns image/jpeg
                source_type=[SourceType.PODCAST, SourceType.RESEARCH, SourceType.IMAGE],
            )

        **Reader-specific kwargs** (forwarded via ``**kwargs``):

        - ``transcribe=True``, ``whisper_model="small"``, ``strict=False`` →
          :class:`AudioReader`, :class:`VideoReader`
        - ``backend="easyocr"`` → :class:`ImageReader`
        - ``prefer_backend="pypdf"`` → :class:`PDFReader`
        - ``classify=True``, ``classifier=fn`` → :class:`AudioReader`

        Examples
        --------
        Single file (backward-compatible):

        >>> from pathlib import Path
        >>> _ = Path("hamlet.txt").write_text(
        ...     "To be, or not to be, that is the question.", encoding="utf-8"
        ... )
        >>> reader = DocumentReader.create(Path("hamlet.txt"))
        >>> [d.text for d in reader.get_documents()]
        ['To be, or not to be, that is the question.']

        URL string auto-detected — no from_url() call required (needs the
        network):

        >>> reader = DocumentReader.create(  # doctest: +SKIP
        ...     "https://en.wikipedia.org/wiki/Python_(programming_language)"
        ... )

        Mixed multi-source batch (needs the audio backend and the network):

        >>> reader = DocumentReader.create(  # doctest: +SKIP
        ...     Path("podcast.mp3"),
        ...     "report.pdf",
        ...     "https://iris.who.int/api/bitstreams/abc/content",
        ...     source_type=[SourceType.PODCAST, SourceType.RESEARCH, SourceType.IMAGE],
        ... )
        >>> docs = list(reader.get_documents())  # doctest: +SKIP
        """
        if not input_path:
            raise ValueError("DocumentReader.create: at least one source is required.")

        # Validate and normalise source_type to a list aligned with input_path.
        n = len(input_path)
        if isinstance(source_type, list):
            if len(source_type) != n:
                raise ValueError(
                    f"DocumentReader.create: source_type list length "
                    f"({len(source_type)}) must match the number of input_path ({n})."
                )
            type_list: list[Any] = list(source_type)
        else:
            type_list = [source_type] * n

        # Build one sub-reader per input.
        readers: list[DocumentReader] = []
        for idx, raw in enumerate(input_path):
            if not isinstance(raw, (str, pathlib.Path)):
                raise TypeError(
                    f"DocumentReader.create: input_path[{idx}] must be str or "
                    f"pathlib.Path; got {type(raw).__name__!r}."
                )
            st = type_list[idx]
            if _is_url(raw):
                # URL string — delegate to from_url()
                readers.append(
                    cls.from_url(
                        str(raw),
                        chunker=chunker,
                        filter_=filter_,
                        default_language=default_language,
                        source_type=st,
                        source_title=source_title,
                        source_author=source_author,
                        source_date=source_date,
                        collection_id=collection_id,
                        doi=doi,
                        isbn=isbn,
                        **kwargs,
                    )
                )
            else:
                # Local file path — extension-based dispatch.
                readers.append(
                    cls._create_one(
                        raw,
                        chunker=chunker,
                        filter_=filter_,
                        filename_override=filename_override if n == 1 else None,
                        default_language=default_language,
                        source_type=st,
                        source_title=source_title,
                        source_author=source_author,
                        source_date=source_date,
                        collection_id=collection_id,
                        doi=doi,
                        isbn=isbn,
                        **kwargs,
                    )
                )

        if len(readers) == 1:
            return readers[0]
        return _MultiSourceReader(readers)

    @classmethod
    def _create_one(
        cls,
        input_path: str | pathlib.Path,
        *,
        chunker: ChunkerBase | None = None,
        filter_: FilterBase | None = None,
        filename_override: str | None = None,
        default_language: str | None = None,
        source_type: SourceType | None = None,
        source_title: str | None = None,
        source_author: str | None = None,
        source_date: str | None = None,
        collection_id: str | None = None,
        doi: str | None = None,
        isbn: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Instantiate and return the reader for a single local file.

        Internal helper called by :meth:`create`.  Dispatches by extension
        via the class registry.

        Parameters
        ----------
        input_path : str or pathlib.Path
            Path to the source file.
        chunker : ChunkerBase or None, optional
            Chunker to inject. Default: ``None``.
        filter_ : FilterBase or None, optional
            Filter to inject. Default: ``None`` (:class:`DefaultFilter`).
        filename_override : str or None, optional
            Override for the ``input_path`` label. Default: ``None``.
        default_language : str or None, optional
            ISO 639-1 language code. Default: ``None``.
        source_type : SourceType or None, optional
            Semantic source label. Default: ``None``.
        source_title : str or None, optional
            Title propagated into documents. Default: ``None``.
        source_author : str or None, optional
            Author propagated into documents. Default: ``None``.
        source_date : str or None, optional
            ISO 8601 date. Default: ``None``.
        collection_id : str or None, optional
            Collection identifier. Default: ``None``.
        doi : str or None, optional
            Digital Object Identifier. Default: ``None``.
        isbn : str or None, optional
            ISBN. Default: ``None``.
        **kwargs : Any
            Forwarded to the reader constructor.

        Returns
        -------
        DocumentReader
            Concrete reader for the file extension.

        Raises
        ------
        ValueError
            If no reader is registered for the extension.

        Developer note
        --------------
        This method replaces the previous body of :meth:`create` and is
        kept separate so :meth:`create` can call it in a loop for the
        multi-source case without duplicating the dispatch logic.
        """
        path = pathlib.Path(input_path)
        ext = path.suffix.lower()
        reader_cls = cls._registry.get(ext)
        if reader_cls is None:
            supported = ", ".join(cls.supported_types()) or "(none registered)"
            raise ValueError(
                f"No DocumentReader registered for extension {ext!r}."
                f" Supported types: {supported}."
                f" To add support for {ext!r}, either:\n"
                f"  1. Use CustomReader directly:\n"
                f"       reader = CustomReader(input_path=path, extractor=my_fn)\n"
                f"  2. Register globally via CustomReader.register():\n"
                f"       CustomReader.register(name='MyReader',"
                f" extensions=[{ext!r}], extractor=my_fn)\n"
                f"  3. Subclass DocumentReader with file_type = {ext!r}."
            )
        prov = cls._build_prov(
            source_type=source_type,
            source_title=source_title,
            source_author=source_author,
            source_date=source_date,
            collection_id=collection_id,
            doi=doi,
            isbn=isbn,
        )
        return reader_cls(
            input_path=path,
            chunker=chunker,
            filter_=filter_,
            filename_override=filename_override,
            default_language=default_language,
            source_provenance=prov,
            **kwargs,
        )

    @classmethod
    def from_manifest(  # noqa: PLR0912
        cls,
        manifest_path: str | pathlib.Path,
        *,
        chunker: ChunkerBase | None = None,
        filter_: FilterBase | None = None,
        default_language: str | None = None,
        source_type: SourceType | None = None,
        source_title: str | None = None,
        source_author: str | None = None,
        source_date: str | None = None,
        collection_id: str | None = None,
        doi: str | None = None,
        isbn: str | None = None,
        encoding: str = "utf-8",
        **kwargs: Any,
    ) -> _MultiSourceReader:
        """
        Build a :class:`_MultiSourceReader` from a manifest file.

        The manifest is a text file with one source per line — either a
        file path or a URL.  Blank lines and lines starting with ``#``
        are ignored.  JSON manifests (a list of strings or objects) are
        also supported.

        Parameters
        ----------
        manifest_path : str or pathlib.Path
            Path to the manifest file.  Supported formats:

            - ``.txt`` / ``.manifest`` — one source per line.
            - ``.json`` — a JSON array of strings (sources) or objects
              with at least a ``"source"`` key (and optional
              ``"source_type"``, ``"source_title"`` per-entry overrides).
        chunker : ChunkerBase or None, optional
            Chunker applied to all sources. Default: ``None``.
        filter_ : FilterBase or None, optional
            Filter applied to all sources. Default: ``None``.
        default_language : str or None, optional
            ISO 639-1 language code. Default: ``None``.
        source_type : SourceType or None, optional
            Override source type for all sources. Default: ``None``.
        source_title : str or None, optional
            Override title for all sources. Default: ``None``.
        source_author : str or None, optional
            Override author for all sources. Default: ``None``.
        source_date : str or None, optional
            Override date for all sources. Default: ``None``.
        collection_id : str or None, optional
            Collection identifier. Default: ``None``.
        doi : str or None, optional
            DOI override. Default: ``None``.
        isbn : str or None, optional
            ISBN override. Default: ``None``.
        encoding : str, optional
            Text encoding for ``.txt`` manifests. Default: ``"utf-8"``.
        **kwargs : Any
            Forwarded to each reader constructor.

        Returns
        -------
        _MultiSourceReader
            Multi-source reader chaining all manifest entries.

        Raises
        ------
        ValueError
            If *manifest_path* does not exist or is empty after filtering
            blank and comment lines.
        ValueError
            If the manifest format is not recognised.

        Notes
        -----
        Per-entry overrides in JSON manifests: each entry may be an
        object with::

            {
                "source": "https://example.com/report.pdf",
                "source_type": "research",
                "source_title": "Annual Report 2024",
            }

        String-level ``source_type`` values are coerced via
        ``SourceType(value)`` and an invalid value raises ``ValueError``.

        Examples
        --------
        Text manifest ``sources.txt``::

            # WHO corpus
            https://www.who.int/europe/news/item/...
            https://youtu.be/rwPISgZcYIk
            WHO-EURO-2025.pdf
            scan.jpg

        Usage::

            reader = DocumentReader.from_manifest(
                Path("sources.txt"),
                collection_id="who-corpus",
            )
            docs = list(reader.get_documents())
        """
        import json as _json  # noqa: PLC0415

        mp = pathlib.Path(manifest_path)
        if not mp.exists():
            raise ValueError(
                f"DocumentReader.from_manifest: manifest not found: {mp!r}"
            )

        entries: list[tuple[str, dict[str, Any]]] = []  # (source, overrides)

        if mp.suffix.lower() == ".json":
            with mp.open(encoding=encoding) as fh:
                data = _json.load(fh)
            if not isinstance(data, list):
                raise ValueError(
                    f"DocumentReader.from_manifest: JSON manifest must be a "
                    f"list; got {type(data).__name__!r}."
                )
            for item in data:
                if isinstance(item, str):
                    entries.append((item, {}))
                elif isinstance(item, dict):
                    source = item.get("source")
                    if not source:
                        raise ValueError(
                            f"DocumentReader.from_manifest: JSON object entry "
                            f"missing 'source' key: {item!r}"
                        )
                    overrides = {k: v for k, v in item.items() if k != "source"}
                    entries.append((source, overrides))
                else:
                    raise TypeError(
                        f"DocumentReader.from_manifest: JSON entries must be "
                        f"str or dict; got {type(item).__name__!r}: {item!r}"
                    )
        else:
            # Plain text: one source per line, # comments, blank lines skipped
            with mp.open(encoding=encoding) as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#"):
                        entries.append((stripped, {}))

        if not entries:
            raise ValueError(
                f"DocumentReader.from_manifest: manifest {mp!r} is empty "
                f"(no sources after filtering blank lines and comments)."
            )

        # Build one reader per entry
        readers: list[DocumentReader] = []
        for source_str, overrides in entries:
            # Per-entry overrides may specify source_type as a string
            entry_st = source_type
            if "source_type" in overrides:
                raw_st = overrides.pop("source_type")
                try:
                    entry_st = SourceType(raw_st) if isinstance(raw_st, str) else raw_st
                except ValueError as exc:
                    raise ValueError(
                        f"DocumentReader.from_manifest: invalid source_type "
                        f"{raw_st!r} in manifest entry {source_str!r}."
                    ) from exc
            entry_title = overrides.pop("source_title", source_title)
            entry_author = overrides.pop("source_author", source_author)
            readers.append(
                cls.create(
                    source_str,
                    chunker=chunker,
                    filter_=filter_,
                    default_language=default_language,
                    source_type=entry_st,
                    source_title=entry_title,
                    source_author=entry_author,
                    source_date=source_date,
                    collection_id=collection_id,
                    doi=doi,
                    isbn=isbn,
                    **{**kwargs, **overrides},
                )
            )

        # Flatten single-reader cases
        flat: list[DocumentReader] = []
        for r in readers:
            if isinstance(r, _MultiSourceReader):
                flat.extend(r.readers)
            else:
                flat.append(r)
        return _MultiSourceReader(flat)

    @classmethod
    def from_url(  # noqa: PLR0912
        cls,
        url: str,
        *,
        chunker: ChunkerBase | None = None,
        filter_: FilterBase | None = None,
        filename_override: str | None = None,
        default_language: str | None = None,
        source_type: SourceType | None = None,
        source_title: str | None = None,
        source_author: str | None = None,
        source_date: str | None = None,
        collection_id: str | None = None,
        doi: str | None = None,
        isbn: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """
        Instantiate the appropriate reader for a URL source.

        Dispatches to :class:`~scikitplot.corpus._readers.YouTubeReader`
        for YouTube URLs and to
        :class:`~scikitplot.corpus._readers.WebReader` for all other
        ``http://`` / ``https://`` URLs.

        Parameters
        ----------
        url : str
            Full URL string. Must start with ``http://`` or ``https://``.
        chunker : ChunkerBase or None, optional
            Chunker to inject. Default: ``None``.
        filter_ : FilterBase or None, optional
            Filter to inject. Default: ``None`` (:class:`DefaultFilter`).
        filename_override : str or None, optional
            Override for the ``input_path`` label. Default: ``None``.
        default_language : str or None, optional
            ISO 639-1 language code. Default: ``None``.
        source_type : SourceType or None, optional
            Semantic label for the source. Default: ``None``.
        source_title : str or None, optional
            Title of the source work. Default: ``None``.
        source_author : str or None, optional
            Primary author. Default: ``None``.
        source_date : str or None, optional
            Publication date in ISO 8601 format. Default: ``None``.
        collection_id : str or None, optional
            Corpus collection identifier. Default: ``None``.
        doi : str or None, optional
            Digital Object Identifier. Default: ``None``.
        isbn : str or None, optional
            International Standard Book Number. Default: ``None``.
        **kwargs : Any
            Additional kwargs forwarded to the reader constructor (e.g.
            ``include_auto_generated=False`` for :class:`YouTubeReader`).

        Returns
        -------
        DocumentReader
            :class:`~scikitplot.corpus._readers.YouTubeReader` or
            :class:`~scikitplot.corpus._readers.WebReader` instance.

        Raises
        ------
        ValueError
            If ``url`` does not start with ``http://`` or ``https://``.
        ImportError
            If the required reader class is not registered (i.e.
            ``scikitplot.corpus._readers`` has not been imported yet).

        Notes
        -----
        **Prefer :meth:`create` for new code.** Passing a URL string to
        :meth:`create` automatically calls :meth:`from_url` — you rarely
        need to call :meth:`from_url` directly.

        Examples
        --------
        Both need the network:

        >>> reader = DocumentReader.from_url(  # doctest: +SKIP
        ...     "https://en.wikipedia.org/wiki/Python"
        ... )
        >>> docs = list(reader.get_documents())  # doctest: +SKIP

        >>> yt = DocumentReader.from_url(  # doctest: +SKIP
        ...     "https://www.youtube.com/watch?v=rwPISgZcYIk"
        ... )
        >>> docs = list(yt.get_documents())  # doctest: +SKIP
        """
        import os as _os  # noqa: PLC0415
        import re as _re  # noqa: PLC0415

        if not isinstance(url, str) or not _re.match(r"https?://", url):
            raise ValueError(
                f"DocumentReader.from_url: url must start with 'http://' or"
                f" 'https://'; got {url!r}."
            )

        # ── Stage 1: extension-based classification (no network) ─────────
        # YouTube detection (covers standard, short, embed, shorts, live)
        _YT_RE = _re.compile(  # noqa: N806
            r"https?://(www\.)?(youtube\.com/(watch|shorts|embed|live)|youtu\.be/)",
            _re.IGNORECASE,
        )
        if _YT_RE.match(url):
            reader_key = ":youtube"
            reader_cls = cls._registry.get(reader_key)
            if reader_cls is None:
                raise ImportError(
                    "No reader registered for YouTube URLs. "
                    "Import scikitplot.corpus._readers to register YouTubeReader:"
                    "\n  import scikitplot.corpus._readers"
                )
            prov: dict[str, Any] = cls._build_prov(
                source_type=source_type,
                source_title=source_title,
                source_author=source_author,
                source_date=source_date,
                collection_id=collection_id,
                doi=doi,
                isbn=isbn,
            )
            return reader_cls(
                input_path=pathlib.Path(url),
                source_uri=url,
                chunker=chunker,
                filter_=filter_,
                filename_override=filename_override,
                default_language=default_language,
                source_provenance=prov,
                **kwargs,
            )

        # Check URL path for known downloadable extension
        from urllib.parse import urlparse as _up  # noqa: PLC0415

        path_ext = _os.path.splitext(_up(url).path)[1].lower()
        has_ext = bool(path_ext) and path_ext in cls._DOWNLOADABLE_EXTENSIONS

        # kind is resolved once here and reused in the downloadable block below
        # so that the probe result (from Stage 2) is never discarded.
        _url_kind: Any = None  # populated by Stage 2 when has_ext is False

        # ── Stage 2: probe extensionless URLs with HEAD request ───────────
        if not has_ext:
            try:
                from ._url_handler import (  # noqa: PLC0415
                    URLKind,
                    classify_url,
                    probe_url_kind,
                )

                _url_kind = classify_url(url)
                if _url_kind == URLKind.WEB_PAGE:
                    probed = probe_url_kind(url)
                    if probed == URLKind.DOWNLOADABLE:
                        _url_kind = probed
            except Exception:  # noqa: BLE001 — fail safe: treat as web page
                _url_kind = None
                has_ext = False
            else:
                if _url_kind == URLKind.DOWNLOADABLE:
                    has_ext = True  # treat as downloadable below

        # ── Downloadable (has extension OR probed as DOWNLOADABLE) ────────
        if has_ext:
            import tempfile  # noqa: PLC0415

            from ._url_handler import (  # noqa: PLC0415
                URLKind,
                classify_url,
                download_url,
                resolve_url,
            )

            # Reuse the kind already computed in Stage 2 when available;
            # only call classify_url() for URLs that had a known extension
            # in Stage 1 (those bypassed Stage 2 entirely).
            kind = _url_kind if _url_kind is not None else classify_url(url)
            resolved = resolve_url(url, kind=kind)
            tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="skplt_furl_"))
            try:
                local_path = download_url(resolved, output_path=tmp_dir)
                # Infer source_type from downloaded file's extension if not given
                st = source_type
                if st is None:
                    try:
                        from ._schema import (  # noqa: PLC0415
                            SourceType as _ST,  # noqa: N814
                        )

                        st = _ST.infer(local_path)
                    except (AttributeError, ValueError, TypeError) as _infer_exc:
                        # SEV-1.4: SourceType.infer() failed for this path — fall
                        # back to UNKNOWN gracefully rather than swallowing all errors.
                        logger.debug(
                            "from_url: SourceType.infer(%r) failed (%s: %s);"
                            " source_type will remain None.",
                            local_path,
                            type(_infer_exc).__name__,
                            _infer_exc,
                        )
                reader = cls._create_one(
                    local_path,
                    chunker=chunker,
                    filter_=filter_,
                    filename_override=filename_override or url,
                    default_language=default_language,
                    source_type=st,
                    source_title=source_title,
                    source_author=source_author,
                    source_date=source_date,
                    collection_id=collection_id,
                    doi=doi,
                    isbn=isbn,
                    **kwargs,
                )
                # Attach temp_dir for cleanup; caller or gc will remove it
                reader._from_url_tmp_dir = tmp_dir  # type: ignore[attr-defined]
                logger.info(
                    "DocumentReader.from_url: downloaded %s → %s",
                    url,
                    local_path,
                )
                return reader
            # cleanup temp dir then re-raise unconditionally
            except Exception:  # noqa: BLE001
                import shutil  # noqa: PLC0415

                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

        # ── Web page (default) ────────────────────────────────────────────
        reader_cls = cls._registry.get(":url")
        if reader_cls is None:
            raise ImportError(
                "No reader registered for web URLs. "
                "Import scikitplot.corpus._readers to register WebReader:"
                "\n  import scikitplot.corpus._readers"
            )
        prov2: dict[str, Any] = cls._build_prov(
            source_type=source_type,
            source_title=source_title,
            source_author=source_author,
            source_date=source_date,
            collection_id=collection_id,
            doi=doi,
            isbn=isbn,
        )
        return reader_cls(
            input_path=pathlib.Path(url),
            source_uri=url,
            chunker=chunker,
            filter_=filter_,
            filename_override=filename_override,
            default_language=default_language,
            source_provenance=prov2,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Registry auto-population via __init_subclass__
    # ------------------------------------------------------------------

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Auto-register concrete subclasses in the extension registry.

        Called by Python whenever a class inherits from ``DocumentReader``.
        Inspects both ``file_type`` (``str``) and ``file_types``
        (``list[str]``) class variables. If neither is defined the class
        is treated as abstract and not registered.

        ``file_types`` takes precedence when both are present.

        Notes
        -----
        **Duplicate extension registrations** are logged as warnings. The
        last registered class for a given extension wins, which allows user
        code to override built-in readers.

        **Special keys** such as ``":url"`` and ``":youtube"`` are reserved
        for URL-dispatched readers and must start with ``":"`` rather than
        ``"."``.
        """
        super().__init_subclass__(**kwargs)

        # Resolve the list of extensions/keys to register for this class
        raw_file_types = getattr(cls, "file_types", None)
        raw_file_type = getattr(cls, "file_type", None)

        if raw_file_types is not None:
            # Multi-extension form takes precedence
            if not isinstance(raw_file_types, (list, tuple)):
                raise TypeError(
                    f"DocumentReader subclass {cls.__name__!r}: file_types"
                    f" must be a list of strings; got {raw_file_types!r}."
                )
            extensions = [str(ft).lower() for ft in raw_file_types]
        elif raw_file_type is not None:
            extensions = [str(raw_file_type).lower()]
        else:
            # Abstract base — no registration
            return

        for ext in extensions:
            # Allow "." prefix (file extensions) or ":" prefix (URL schemes)
            if not (ext.startswith((".", ":"))):
                raise TypeError(
                    f"DocumentReader subclass {cls.__name__!r}: extension"
                    f" {ext!r} must start with '.' (file) or ':' (URL scheme)."
                )
            if ext in DocumentReader._registry:
                existing = DocumentReader._registry[ext].__name__
                logger.warning(
                    "DocumentReader: extension %r already registered to %s;"
                    " overriding with %s.",
                    ext,
                    existing,
                    cls.__name__,
                )
            DocumentReader._registry[ext] = cls
            logger.debug(
                "DocumentReader: registered %s for extension %r.",
                cls.__name__,
                ext,
            )


# ===========================================================================
# _MultiSourceReader — chains documents from multiple sub-readers
# ===========================================================================


class _MultiSourceReader:
    """
    Chains multiple :class:`DocumentReader` instances into one stream.

    Returned by :meth:`DocumentReader.create` when more than one source
    is supplied, and by :meth:`DocumentReader.from_manifest`.

    Also acts as a context manager ensuring temporary directories from
    ``from_url()`` downloads are cleaned up on exit.

    Parameters
    ----------
    readers : list[DocumentReader]
        Ordered list of sub-readers. Documents are yielded in order.

    Notes
    -----
    **Context manager usage** (ensures temp-file cleanup)::

        with DocumentReader.create(
            "https://iris.who.int/.../content",
            Path("report.pdf"),
        ) as reader:
            docs = list(reader.get_documents())

    **Duck-typed interface** — exposes ``get_documents()`` matching
    :class:`DocumentReader` so it works anywhere a single reader is
    accepted.

    Examples
    --------
    >>> from pathlib import Path
    >>> _ = Path("a.txt").write_text(
    ...     "First source, a plain text file.", encoding="utf-8"
    ... )
    >>> _ = Path("b.md").write_text("Second source, a Markdown file.", encoding="utf-8")
    >>> reader = DocumentReader.create(Path("a.txt"), Path("b.md"))
    >>> type(reader).__name__
    '_MultiSourceReader'
    >>> [d.text for d in reader.get_documents()]
    ['First source, a plain text file.', 'Second source, a Markdown file.']
    """

    def __init__(self, readers: list[DocumentReader]) -> None:
        """Build a :class:`_MultiSourceReader` from a list of sub-readers.

        Parameters
        ----------
        readers : list[DocumentReader]
            Ordered list of sub-readers.  Must be non-empty.

        Raises
        ------
        ValueError
            If *readers* is empty.
        """
        if not readers:
            raise ValueError("_MultiSourceReader: readers list must not be empty.")
        self.readers: list[DocumentReader] = readers

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def get_documents(self) -> Generator[Any, None, None]:
        """Yield all documents from all sub-readers in order.

        Yields
        ------
        CorpusDocument
            Documents from each sub-reader, chained sequentially.
        """
        for reader in self.readers:
            yield from reader.get_documents()

    # ------------------------------------------------------------------
    # Context manager — cleans up temp dirs from URL downloads
    # ------------------------------------------------------------------

    def __enter__(self) -> Self:
        """Enter the context manager.

        Returns
        -------
        _MultiSourceReader
            Returns ``self`` so the ``with`` target is usable as a reader.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Exit the context manager and delete temporary directories.

        Parameters
        ----------
        exc_type, exc_val, exc_tb
            Standard exception info — unused; cleanup runs unconditionally.

        Notes
        -----
        Removes any ``_from_url_tmp_dir`` directories attached to
        sub-readers by :meth:`~DocumentReader.from_url` after downloading
        remote files.  Safe to call even if ``__enter__`` was never called.
        """
        self.close()

    @property
    def errors(self) -> list:
        """Structured diagnostics collected during iteration.

        Returns
        -------
        list of ErrorRecord
            One record per failed document under ``COLLECT``, ``RETRY``
            or ``FALLBACK``.  Empty under ``RAISE`` (which propagates)
            and under ``SKIP`` (which deliberately keeps no record).
        """
        return list(self._errors)

    def close(self) -> None:
        """Release temporary directories created by ``from_url()`` downloads.

        Each sub-reader that downloaded a file has a ``_from_url_tmp_dir``
        attribute set by :meth:`DocumentReader.from_url`.  This method
        deletes those directories.  Called automatically when used as a
        context manager; call manually otherwise.
        """
        import shutil as _shutil  # noqa: PLC0415

        for reader in self.readers:
            tmp = getattr(reader, "_from_url_tmp_dir", None)
            if tmp is not None:
                _shutil.rmtree(tmp, ignore_errors=True)
                reader._from_url_tmp_dir = None  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def n_readers(self) -> int:
        """Number of constituent readers.

        Returns
        -------
        int
            ``len(self.readers)``.
        """
        return len(self.readers)

    def __repr__(self) -> str:
        """Return ``_MultiSourceReader([...], n=N)``."""
        input_path = ", ".join(
            getattr(r, "file_name", type(r).__name__) for r in self.readers
        )
        return f"_MultiSourceReader([{input_path}], n={len(self.readers)})"


# ===========================================================================
# DummyReader — existence / accessibility check, yields zero documents
# ===========================================================================


class DummyReader(DocumentReader):
    """
    A no-op reader that validates source existence and accessibility.

    Confirms a source can be reached, then yields **zero documents**.
    Use for pre-flight validation before committing to a full ingest
    pipeline.

    Parameters
    ----------
    input_path : pathlib.Path
        Path to the file to check, or a synthetic path wrapping a URL.
    source_uri : str or None, optional
        When set, performs an HTTP HEAD request against this URI instead
        of a filesystem existence check.  Default: ``None``.

    Notes
    -----
    **Registration:** Registered under the special key ``":dummy"`` and
    never dispatched automatically by extension.

    **Pipeline pre-flight pattern**::

        ok, errors = DummyReader.check(
            Path("report.pdf"),
            "https://iris.who.int/.../content",
            "https://youtu.be/rwPISgZcYIk",
        )
        for src, exc in errors:
            print(f"UNREACHABLE: {src} — {exc}")

    Examples
    --------
    >>> from pathlib import Path
    >>> import tempfile, os
    >>> with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
    ...     _ = f.write(b"hello")
    ...     tmp = f.name
    >>> reader = DummyReader(input_path=Path(tmp))
    >>> list(reader.get_documents())
    []
    >>> os.unlink(tmp)
    """

    # file_type intentionally not set here — file_types takes precedence
    # per the __init_subclass__ contract ("file_types wins when both present").
    # Defining both caused a silent inconsistency with the documented invariant.
    file_types: ClassVar[list[str] | None] = [":dummy"]

    # ------------------------------------------------------------------
    # Batch class-level check — the primary use-case API
    # ------------------------------------------------------------------

    @classmethod
    def check(
        cls,
        *input_path: str | pathlib.Path,
        timeout: int = 10,
        raise_on_first: bool = False,
    ) -> tuple[list[str | pathlib.Path], list[tuple[str | pathlib.Path, Exception]]]:
        """
        Check accessibility of one or more input_path sources without ingesting them.

        Parameters
        ----------
        *input_path : str or pathlib.Path
            File paths or URL strings to check.  Accepts the same input_path
            as :meth:`DocumentReader.create`.
        timeout : int, optional
            HTTP timeout in seconds for URL checks. Default: 10.
        raise_on_first : bool, optional
            If ``True``, raise immediately on the first failure instead
            of collecting all results.  Default: ``False``.

        Returns
        -------
        ok : list[str or pathlib.Path]
            Sources input_path that are accessible.
        errors : list[tuple[str or pathlib.Path, Exception]]
            ``(input_path, exception)`` pairs for inaccessible sources.

        Raises
        ------
        ValueError or OSError
            Only when *raise_on_first* is ``True`` and any source fails.

        Notes
        -----
        File sources use :meth:`validate_input` (existence + is_file).
        URL sources send an HTTP HEAD request (falling back to GET if the
        server returns 405).

        Examples
        --------
        >>> from pathlib import Path
        >>> _ = Path("report.txt").write_text("present", encoding="utf-8")
        >>> ok, errors = DummyReader.check(Path("report.txt"), Path("missing.pdf"))
        >>> print(f"{len(ok)} OK, {len(errors)} failed")
        1 OK, 1 failed

        A URL source is checked with a HEAD request (needs the network):

        >>> ok, errors = DummyReader.check(  # doctest: +SKIP
        ...     "https://www.who.int/europe/news/item/..."
        ... )
        """
        import re as _re  # noqa: PLC0415
        import urllib.error as _ue  # noqa: PLC0415
        import urllib.request as _ur  # noqa: PLC0415

        _URL_RE = _re.compile(r"https?://", _re.IGNORECASE)  # noqa: N806
        ok: list = []
        errors: list = []

        for src in input_path:
            try:
                src_str = str(src)
                if _URL_RE.match(src_str):
                    # Try HEAD; fall back to GET if server returns 405/501
                    # BUG-07 fix: use urllib.error.HTTPError.code for clean
                    # status checking instead of fragile string matching on
                    # the error message ("405" in str(head_err) was fragile —
                    # error message format is implementation-defined).
                    try:
                        req = _ur.Request(  # noqa: S310
                            src_str,
                            method="HEAD",
                            headers={"User-Agent": "scikitplot-corpus/1.0"},
                        )
                        _ur.urlopen(req, timeout=timeout)  # noqa: S310
                    except _ue.HTTPError as head_err:
                        # 405 Method Not Allowed or 501 Not Implemented:
                        # server doesn't support HEAD — retry with GET.
                        if head_err.code in (405, 501):
                            req2 = _ur.Request(  # noqa: S310
                                src_str,
                                headers={"User-Agent": "scikitplot-corpus/1.0"},
                            )
                            with _ur.urlopen(  # noqa: S310
                                req2, timeout=timeout
                            ) as _resp:
                                pass  # opened successfully
                        else:
                            raise
                else:
                    p = pathlib.Path(src)
                    if not p.exists():
                        raise ValueError(f"File does not exist: {p!r}")
                    if not p.is_file():
                        raise ValueError(f"Path is not a regular file: {p!r}")
                ok.append(src)
                logger.debug("DummyReader.check: OK %s", src)
            except Exception as exc:  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
                logger.debug("DummyReader.check: FAIL %s — %s", src, exc)
                if raise_on_first:
                    raise
                errors.append((src, exc))

        return ok, errors

    # ------------------------------------------------------------------
    # Reader implementation — always yields zero documents
    # ------------------------------------------------------------------

    def get_raw_chunks(self) -> Generator[dict[str, Any], None, None]:
        """Validate then yield nothing.

        Raises
        ------
        ValueError
            If the source file does not exist or is not accessible.
        urllib.error.URLError
            If ``source_uri`` is set and the URL is unreachable.
        """
        self.validate_input()
        return
        yield  # marks this as a generator

    def validate_input(self) -> None:
        """Check source accessibility without reading content.

        For file-based input_path sources verifies existence and is_file.
        For URL-based input_path sources (``source_uri`` set) sends a HEAD request.

        Raises
        ------
        ValueError
            File does not exist or is not a regular file.
        urllib.error.URLError
            URL is not reachable (network error, DNS failure, etc.).
        urllib.error.HTTPError
            Server returned a 4xx/5xx status code.
        """
        uri = getattr(self, "source_uri", None)
        if uri:
            import urllib.request as _ur  # noqa: PLC0415

            req = _ur.Request(  # noqa: S310
                uri,
                method="HEAD",  # noqa: S310
                headers={"User-Agent": "scikitplot-corpus/1.0"},
            )
            _ur.urlopen(req, timeout=10)  # noqa: S310
        else:
            super().validate_input()


# ===========================================================================
# PipelineGuard — resilient iteration with ErrorPolicy, dedup, checkpoint
# ===========================================================================


class PipelineGuard:
    """
    Wrap any document stream with resilience, deduplication, and checkpointing.

    :class:`PipelineGuard` is a thin, composable layer you place around
    any :meth:`DocumentReader.get_documents` call (or any
    ``Iterable[CorpusDocument]``) to get:

    - **Error isolation** — per-document failures are handled according to
      :class:`~scikitplot.corpus._schema.ErrorPolicy` instead of crashing
      the whole pipeline.
    - **Content deduplication** — documents with identical ``content_hash``
      are dropped after the first occurrence.
    - **Checkpoint / resume** — progress is periodically saved to a JSONL
      file so that a failed pipeline can resume from the last safe point.
    - **Retry with back-off** — transient errors (I/O, network) are retried
      up to ``max_retries`` times with exponential back-off.

    Parameters
    ----------
    policy : ErrorPolicy, optional
        How to handle per-document exceptions.
        Default: :attr:`~ErrorPolicy.COLLECT` (record and continue).
    dedup : bool, optional
        Drop documents with duplicate ``content_hash``.
        Default: ``True``.
    checkpoint_path : pathlib.Path or None, optional
        Path to a JSONL file for checkpoint/resume.  When set, every
        ``checkpoint_every`` documents are written; on restart, already-seen
        ``doc_id`` values are skipped.  Each line records the document
        ``schema_version``; a checkpoint written by another generation (or
        before lines carried one) raises ``IncompatibleSchemaError`` on load,
        because its ids would match nothing.  Under ``doc_id_scheme="uuid7"``
        the ids are new on every build, so apply the guard to documents
        before ids are minted, or resume by ``content_hash`` (``dedup``).
        Default: ``None`` (no checkpoint).
    checkpoint_every : int, optional
        Flush checkpoint every N yielded documents.  Default: 500.
    max_retries : int, optional
        Maximum retry attempts for :attr:`~ErrorPolicy.RETRY` policy.
        Default: 3.
    retry_delay : float, optional
        Initial back-off in seconds between retries (doubles each attempt).
        Default: 1.0.

    Notes
    -----
    **Zero-dependency design:** :class:`PipelineGuard` uses only
    ``pathlib``, ``json``, ``time``, and ``hashlib`` from the stdlib.
    It does not require the corpus schema module at import time (it
    reads ``content_hash`` and ``doc_id`` as plain attributes).

    **Thread safety:** Not thread-safe.  Use one guard per thread when
    processing sources in parallel.

    Examples
    --------
    Basic error isolation — skip broken documents:

    >>> from pathlib import Path
    >>> from scikitplot.corpus._schema import ErrorPolicy
    >>> _ = Path("a.txt").write_text(
    ...     "A first document of plain text.", encoding="utf-8"
    ... )
    >>> reader = DocumentReader.create(Path("a.txt"))
    >>> guard = PipelineGuard(policy=ErrorPolicy.SKIP)
    >>> docs = list(guard.iter(reader.get_documents()))
    >>> len(docs)
    1

    Full pipeline with dedup and checkpoint:

    >>> guard = PipelineGuard(
    ...     policy=ErrorPolicy.COLLECT,
    ...     dedup=True,
    ...     checkpoint_path=Path("corpus.ckpt.jsonl"),
    ...     checkpoint_every=200,
    ... )
    >>> texts = [doc.text for doc in guard.iter(reader.get_documents())]
    >>> guard.close()
    >>> texts
    ['A first document of plain text.']

    Context manager (auto-close):

    >>> with PipelineGuard(checkpoint_path=Path("run.ckpt")) as guard:
    ...     docs = list(guard.iter(reader.get_documents()))

    Wrap :class:`_MultiSourceReader`:

    >>> _ = Path("b.md").write_text("A second document, in Markdown.", encoding="utf-8")
    >>> reader = DocumentReader.create(Path("a.txt"), Path("b.md"))
    >>> guard = PipelineGuard(policy=ErrorPolicy.SKIP)
    >>> len(list(guard.iter(reader.get_documents())))
    2
    """

    def __init__(
        self,
        policy: Any | None = None,
        *,
        dedup: bool = True,
        checkpoint_path: pathlib.Path | None = None,
        checkpoint_every: int = 500,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        """Initialise with error policy, dedup, and checkpoint settings.

        Parameters
        ----------
        policy : ErrorPolicy or None, optional
            Per-document error handling.  ``None`` defaults to
            :attr:`~ErrorPolicy.COLLECT`.  Default: ``None``.
        dedup : bool, optional
            Drop documents with duplicate ``content_hash``.  Default: ``True``.
        checkpoint_path : pathlib.Path or None, optional
            JSONL checkpoint file.  ``None`` disables checkpointing.
            Default: ``None``.
        checkpoint_every : int, optional
            Checkpoint flush frequency in documents.  Default: 500.
        max_retries : int, optional
            Retry attempts for :attr:`~ErrorPolicy.RETRY`.  Default: 3.
        retry_delay : float, optional
            Initial back-off in seconds (doubles each attempt).  Default: 1.0.
        """
        # Import here to avoid circular import at module level
        try:
            from ._schema import (  # noqa: N814, PLC0415
                ErrorPolicy as _EP,
            )

            _default_policy = _EP.COLLECT
        except ImportError:
            _default_policy = None  # type: ignore[assignment]

        self.policy = policy if policy is not None else _default_policy
        self.dedup = dedup
        self.checkpoint_path = (
            pathlib.Path(checkpoint_path) if checkpoint_path else None
        )
        self.checkpoint_every = max(1, checkpoint_every)
        self.max_retries = max(0, max_retries)
        self.retry_delay = max(0.0, retry_delay)

        # Runtime state
        self._seen_hashes: set[str] = set()
        self._seen_ids: set[str] = set()
        # IDs loaded from the checkpoint file — kept separate from _seen_ids
        # so that the checkpoint resume skip does not accidentally trigger on
        # IDs that were added to _seen_ids by the dedup block in the same run.
        self._checkpoint_ids: set[str] = set()
        self._n_yielded: int = 0
        self._n_skipped_dedup: int = 0
        self._n_errors: int = 0
        #: Structured diagnostics accumulated under COLLECT / RETRY / FALLBACK.
        #: Deliberately holds ``ErrorRecord`` rather than live exceptions --
        #: see :mod:`scikitplot.corpus._diagnostics` (findings F-R02-03, F-R11-02).
        self._errors: list = []
        self._ckpt_file: Any | None = None  # open file handle

        # Load checkpoint if it exists
        if self.checkpoint_path and self.checkpoint_path.exists():
            self._load_checkpoint()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def iter(
        self,
        source: Any,  # Iterable[CorpusDocument]
    ) -> Generator[Any, None, None]:
        """
        Iterate *source* with resilience, dedup, and checkpoint.

        Parameters
        ----------
        source : Iterable[CorpusDocument]
            Any document iterable — typically ``reader.get_documents()``,
            a list, or another ``iter()`` call.

        Yields
        ------
        CorpusDocument
            Documents that passed dedup and error policy filters.

        Notes
        -----
        The guard opens the checkpoint file lazily on the first call to
        :meth:`iter`.  Call :meth:`close` (or use as context manager) to
        ensure the file is flushed and closed.
        """
        import time  # noqa: F401, PLC0415

        from ._diagnostics import ErrorCategory, ErrorRecord  # noqa: PLC0415
        from ._schema import ErrorPolicy  # noqa: PLC0415

        for item in self._safe_iter(source):
            # item is either a CorpusDocument or an Exception
            if isinstance(item, BaseException):
                exc = item
                self._n_errors += 1
                policy = ErrorPolicy(self.policy)

                if policy is ErrorPolicy.RAISE:
                    raise exc

                if policy is ErrorPolicy.SKIP:
                    continue  # discard, keep no record

                # RETRY reaching here means the retries were exhausted; its
                # terminal state is COLLECT, so an exhausted retry is visible in
                # `errors` rather than only as a log line (ADR-R02-001).
                code = (
                    "RETRIES_EXHAUSTED"
                    if policy is ErrorPolicy.RETRY
                    else "DOCUMENT_FAILED"
                )
                category = (
                    ErrorCategory.RESOURCE
                    if policy is ErrorPolicy.RETRY
                    else ErrorCategory.PARSE
                )
                self._errors.append(
                    ErrorRecord.from_exception(
                        exc,
                        code=code,
                        category=category,
                        stage="read",
                        details=(
                            {"max_retries": self.max_retries}
                            if policy is ErrorPolicy.RETRY
                            else {}
                        ),
                    )
                )
                logger.warning(
                    "PipelineGuard: document error (policy=%s): %s: %s",
                    policy.value,
                    type(exc).__name__,
                    exc,
                )
                continue

            doc = item

            # ── Deduplication ─────────────────────────────────────────
            if self.dedup:
                h = getattr(doc, "content_hash", None)
                did = getattr(doc, "doc_id", None)
                if h and h in self._seen_hashes:
                    self._n_skipped_dedup += 1
                    continue
                if h:
                    self._seen_hashes.add(h)
                if did:
                    self._seen_ids.add(did)

            # ── Checkpoint skip (resume) ───────────────────────────────
            did = getattr(doc, "doc_id", None)
            if self._checkpoint_ids and did and did in self._checkpoint_ids:
                # This doc was already processed in a previous run — skip it.
                # _checkpoint_ids is populated exclusively by _load_checkpoint
                # and is disjoint from _seen_ids (which tracks dedup state
                # within the current run only).
                continue

            self._n_yielded += 1
            yield doc

            # ── Write checkpoint ───────────────────────────────────────
            if self.checkpoint_path and self._n_yielded % self.checkpoint_every == 0:
                self._append_checkpoint(doc)

    def close(self) -> None:
        """Flush and close the checkpoint file handle.

        Notes
        -----
        Called automatically when used as a context manager.
        Call manually when using :meth:`iter` without ``with``.
        """
        if self._ckpt_file is not None:
            try:
                self._ckpt_file.flush()
                self._ckpt_file.close()
            except OSError as _ckpt_exc:
                # SEV-1.4: Only OS-level I/O errors are expected here (disk full,
                # file descriptor already closed, etc.). Log so operators can act.
                logger.warning(
                    "PipelineGuard.close: could not flush/close checkpoint"
                    " file handle: %s",
                    _ckpt_exc,
                )
            self._ckpt_file = None

    @property
    def stats(self) -> dict[str, int]:
        """Runtime statistics: yielded, skipped (dedup), errors."""
        return {
            "n_yielded": self._n_yielded,
            "n_skipped_dedup": self._n_skipped_dedup,
            "n_errors": self._n_errors,
            "errors": [r.to_dict() for r in self._errors],
        }

    def __repr__(self) -> str:
        policy = getattr(self.policy, "value", str(self.policy))
        return (
            f"PipelineGuard(policy={policy!r}, dedup={self.dedup}, "
            f"checkpoint={self.checkpoint_path}, "
            f"yielded={self._n_yielded})"
        )

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> Self:
        """Enter the context manager.

        Returns
        -------
        PipelineGuard
            Returns ``self`` — enables ``with PipelineGuard(...) as guard:``.
        """
        return self

    def __exit__(self, *args: object) -> None:
        """Exit the context manager and flush the checkpoint file.

        Calls :meth:`close` unconditionally, even when an exception
        occurred during iteration, to ensure the JSONL checkpoint is
        fully flushed and the file handle is released.
        """
        self.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _safe_iter(self, source: Any) -> Generator[Any, None, None]:
        """Yield documents or exceptions (retry logic for RETRY policy)."""
        import time  # noqa: PLC0415

        try:
            from ._schema import (  # noqa: N814, PLC0415
                ErrorPolicy as _EP,
            )

            _RETRY = _EP.RETRY  # noqa: N806
        except ImportError:
            _RETRY = None  # type: ignore[assignment]  # noqa: N806

        try:
            for doc in source:
                yield doc
        except Exception as exc:  # noqa: BLE001
            if self.policy in (_RETRY,) or str(self.policy) == "retry":  # noqa: FURB171
                for attempt in range(self.max_retries):
                    delay = self.retry_delay * (2**attempt)
                    logger.debug(
                        "PipelineGuard: retry %d/%d after %.1fs: %s",
                        attempt + 1,
                        self.max_retries,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    try:
                        for doc in source:  # type: ignore[assignment]
                            yield doc
                        return  # success
                    except Exception as retry_exc:  # noqa: BLE001
                        exc = retry_exc
            yield exc  # propagate as exception-item

    def _load_checkpoint(self) -> None:
        """Load seen doc_ids from a checkpoint JSONL file."""
        import json  # noqa: PLC0415

        if not self.checkpoint_path:
            return
        try:
            with self.checkpoint_path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()  # noqa: PLW2901
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as _json_exc:
                        # SEV-1.4: Malformed checkpoint line — log at DEBUG so
                        # operators can diagnose corrupted checkpoint files.
                        logger.debug(
                            "PipelineGuard: skipping malformed checkpoint"
                            " line in %s: %s",
                            self.checkpoint_path,
                            _json_exc,
                        )
                        continue
                    if not isinstance(obj, dict):
                        logger.debug(
                            "PipelineGuard: skipping malformed checkpoint"
                            " line in %s: not a JSON object",
                            self.checkpoint_path,
                        )
                        continue
                    # R2-3: a line written by another schema generation holds
                    # ids that match nothing now, so a resume would silently
                    # redo everything; refuse the checkpoint instead.
                    CorpusDocument._check_schema_version(
                        obj,
                        f"PipelineGuard checkpoint {self.checkpoint_path} "
                        "(delete it to start the run afresh)",
                    )
                    did = obj.get("doc_id")
                    h = obj.get("content_hash")
                    if did:
                        self._seen_ids.add(did)
                        # _checkpoint_ids is the authoritative set for
                        # resume skip — kept separate from _seen_ids so
                        # the dedup block cannot pollute it.
                        self._checkpoint_ids.add(did)
                    if h:
                        self._seen_hashes.add(h)
            logger.info(
                "PipelineGuard: loaded checkpoint with %d seen doc_ids from %s",
                len(self._seen_ids),
                self.checkpoint_path,
            )
        except OSError as exc:
            logger.warning(
                "PipelineGuard: could not load checkpoint %s: %s",
                self.checkpoint_path,
                exc,
            )

    def _append_checkpoint(self, doc: Any) -> None:
        """Append a doc_id + content_hash line to the checkpoint file."""
        import json  # noqa: PLC0415

        if not self.checkpoint_path:
            return
        try:
            if self._ckpt_file is None:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                self._ckpt_file = self.checkpoint_path.open("a", encoding="utf-8")
            record = {
                "doc_id": getattr(doc, "doc_id", None),
                "content_hash": getattr(doc, "content_hash", None),
                "input_path": getattr(doc, "input_path", None),
                # R2-3: the generation that wrote the ids, read back on resume.
                _SCHEMA_VERSION_KEY: _SCHEMA_VERSION,
            }
            self._ckpt_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._ckpt_file.flush()
        except OSError as exc:
            logger.warning("PipelineGuard: checkpoint write failed: %s", exc)
