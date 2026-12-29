# scikitplot/corpus/_corpus_builder.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Unified corpus builder — single entry point for end-to-end pipelines.

:class:`CorpusBuilder` orchestrates every submodule in
``scikitplot.corpus`` through a fluent, user-friendly API.  It wraps
the existing ``CorpusPipeline``, ``DocumentReader``, normaliser,
enricher, embedding, similarity, and adapter layers into one object.

.. code-block:: text

   Source (file / URL / dir / manifest)
       │
       ▼  ① Auto-detect format, route to reader
   DocumentReader
       │
       ▼  ② Split text into chunks
   Chunker (sentence / paragraph / fixed-window / word)
       │
       ▼  ③ Filter short / empty / low-confidence chunks
   Filter
       │
       ▼  ④ Clean text for embedding quality
   TextNormalizer                           ← optional
       │
       ▼  ⑤ Populate tokens / lemmas / stems / keywords
   NLPEnricher                              ← optional
       │
       ▼  ⑥ Embed with sentence-transformers / OpenAI / custom
   EmbeddingEngine                          ← optional
       │
       ▼  ⑦ Build similarity index
   RetrievalIndex                          ← optional
       │
       ▼  ⑧ Export / adapt for downstream consumers
   Export / Adapters
       ├── LangChain Documents
       ├── LangGraph state
       ├── MCP resources / tools
       ├── HuggingFace Dataset
       ├── RAG vector-store tuples
       ├── JSONL / CSV / Parquet
       └── MLflow logging

.. admonition:: Design principles

   1. **One object, full pipeline** — no manual wiring.
   2. **Sane defaults, full control** — every component is optional
      and configurable.
   3. **Lazy evaluation** — heavy components (embedder, spaCy, FAISS)
      load only when first needed.
   4. **Immutable documents** — the builder never mutates input
      documents; each stage yields new instances via ``replace()``.
   5. **Format-agnostic** — text, PDF, image, video, audio, web,
      XML, ALTO all enter through the same API.

.. code-block:: python

    from scikitplot.corpus import CorpusBuilder, BuilderConfig

    # Simple: process a directory of PDFs
    builder = CorpusBuilder()
    result = builder.build("./papers/")

    # Full pipeline
    config = BuilderConfig(
        chunker="paragraph",
        normalize=True,
        enrich=True,
        embed=True,
        build_index=True,
        collection_id="shakespeare-corpus",
    )
    builder = CorpusBuilder(config)
    result = builder.build(["hamlet.txt", "othello.txt"])

    # Search
    results = builder.search("To be or not to be")

    # Export to LangChain / MCP / HuggingFace / RAG
    lc_docs = builder.to_langchain()
    mcp_response = builder.to_mcp_tool_result("death soliloquy")

Supports Python 3.8 through 3.15.
"""

from __future__ import annotations

import glob as _glob
import logging
import os  # noqa: F401
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath

# Only imports when type checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sys
    from typing import (  # noqa: F401
        Any,
        Callable,
        ClassVar,
        Dict,
        Final,
        Generator,
        Iterator,
        List,
        Literal,
        Optional,
        Protocol,
        Sequence,
        Tuple,
        Type,
        TypeVar,
        Union,
    )

    from ._schema import SourceType

    if sys.version_info >= (3, 11):
        from typing import Self
    else:
        try:
            from typing_extensions import Self
        except ImportError:
            Self = object

    from ._base import ChunkerBase
    from ._reuse import ReuseReport, SourceStore
    from ._similarity import RetrievalConfig
from ._diagnostics import ErrorCategory, ErrorRecord
from ._identity import DocIdScheme, assign_doc_ids

logger = logging.getLogger(__name__)

__all__ = [
    "BuildResult",
    "BuilderConfig",
    "CorpusBuilder",
]


_DEFAULT_BUILDER_MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024
_DEFAULT_BUILDER_DOWNLOAD_TIMEOUT = 120
_DEFAULT_BUILDER_DOWNLOAD_MAX_RETRIES = 3
_DEFAULT_BUILDER_DOWNLOAD_RETRY_BACKOFF = 1.0


# =====================================================================
# Configuration
# =====================================================================


@dataclass
class BuilderConfig:
    """Configuration for :class:`CorpusBuilder`.

    Parameters
    ----------
    chunker : str or object
        Chunker to use: a name registered in the component registry
        (``"sentence"``, ``"paragraph"``, ``"fixed_window"``, ``"word"``,
        ``"semantic"``, or one added with ``registry.register_chunker``), or a
        pre-configured chunker instance (``ChunkerBase`` subclass or
        new-style chunker, auto-bridged).
    chunker_kwargs : dict[str, Any]
        Fields of the named chunker's config (for example
        ``{"overlap": 1}`` for ``"sentence"``); an unknown field raises
        ``TypeError`` listing the valid ones. Refused (``ValueError``) when
        *chunker* is an instance.
    normalize : bool
        Run normalisation pipeline after filtering.
    normalizer_steps : list[str]
        Normaliser names registered in the component registry:
        ``"unicode"``, ``"whitespace"``, ``"html_strip"``, ``"lowercase"``,
        ``"dedup_lines"``, ``"language_detect"``, or one added with
        ``registry.register_normalizer``. An unknown name raises
        ``ValueError`` when the build starts.
        Default: ``["unicode", "whitespace"]``.
    normalizer_kwargs : dict[str, dict[str, Any]]
        Options per normaliser step, ``{step: {option: value}}`` (for
        example ``{"unicode": {"form": "NFKC"}}``). A key that is not in
        *normalizer_steps* raises ``ValueError``; an option the step does not
        take raises ``TypeError``.
    enrich : bool
        Run ``NLPEnricher`` after normalisation.
    enricher_kwargs : dict[str, Any]
        Kwargs for ``EnricherConfig``.
    embed : bool
        Run ``EmbeddingEngine`` after enrichment.
    embedding_model : str
        Model name for ``EmbeddingEngine``.
    embedding_kwargs : dict[str, Any]
        Kwargs for ``EmbeddingEngine`` constructor.
    build_index : bool
        Build a ``RetrievalIndex`` after embedding.
    retrieval_config : RetrievalConfig or None
        Canonical retrieval/index configuration. New code should prefer this
        field so backend constructor options can use
        ``RetrievalConfig(index_kwargs={...})`` directly.
    index_kwargs : dict[str, Any]
        Backward-compatible kwargs used to construct ``RetrievalConfig`` when
        ``retrieval_config`` is not supplied. Do not provide both forms.
    source_title : str or None
        Default ``source_title`` for all documents.
    source_author : str or None
        Default ``source_author`` for all documents.
    source_type : str or None
        Default ``source_type`` (e.g., ``"book"``, ``"movie"``).
    collection_id : str or None
        Group identifier for this corpus build.
    default_language : str or None
        ISO 639-1 language code.
    filter_kwargs : dict[str, Any]
        Kwargs for the ``DefaultFilter`` that judges prose; code is kept when
        it is not blank (``CodeAwareFilter``).
    max_workers : int
        Parallelism for multi-file ingestion.
    probe_url_content_type : bool
        When ``True`` (default), extensionless URLs are probed with an
        HTTP HEAD request to infer the correct reader before downloading.
        Disable to save a round-trip when all URLs have file extensions.
    probe_url_timeout : int
        HTTP timeout in seconds for :func:`~scikitplot.corpus._url_handler.probe_url_kind`
        calls.  Default: 15.
    reader_kwargs : dict[str, dict[str, Any]]
        Reader options per file extension, applied wherever the builder
        makes a reader (local files, downloads, archive members, and the
        members a ``ZipReader`` reads itself), for example
        ``{".txt": {"encoding": "detect"}, ".md": {"encoding": "detect"}}``.
        Keys are normalised as in ``ZipReader.reader_kwargs`` (lower case,
        leading dot). An option the reader does not take fails that file
        (recorded in the result's errors). Provenance options the builder
        sets itself take precedence.
    downloader_kwargs : dict[str, Any]
        Advanced keyword overrides forwarded to :class:`AnyDownloader` (and to
        ``downloader_factory``). Use this for explicit transport policy such as
        ``verify_ssl``, ``block_private_ips``, ``max_redirects``, YouTube
        settings, headers or a GitHub token without replacing the downloader.
        Values here override the builder's ordinary download defaults.
    download_policy : DownloadPolicy, str, mapping or None
        Optional immutable transport/resource preset.  When supplied it becomes
        the authority for timeout/size/TLS/SSRF/redirect/retry defaults;
        ``downloader_kwargs`` still provides deliberate per-build overrides.
    doc_id_scheme : DocIdScheme or str
        How documents are named. ``"sha256"`` (default): the content-addressed
        64-hex :meth:`CorpusDocument.make_doc_id`, identical on every rebuild.
        ``"uuid7"``: one RFC 9562 UUIDv7 per document, minted per source in
        reading order right after the source is read; time-ordered, but new on
        every build (deduplicate by ``content_hash``). An unknown value raises
        ``ValueError`` when it is set, at construction or later.
    security_filter : SecurityFilter or None
        Scope bound to every index this builder builds (R2-2): AND-ed with
        every search's ``filter``, so a caller can narrow but never widen what
        it sees. Default ``None``.
    reuse_dir : str, pathlib.Path or None
        A folder in which the builder keeps what it read from local files, in
        readable form. The next build with this folder reads only files that
        are new or changed, and gives the same result as a full build;
        ``BuildResult.reuse`` has the counts. A change of the settings, of
        scikit-plots or of a package that reads files reads them again.
        Default ``None``: nothing is written.

    Notes
    -----
    **User note:** Most users need only::

        config = BuilderConfig(chunker="sentence", embed=True)

    Everything else has sensible defaults.
    """

    # Chunking
    chunker: str | ChunkerBase | None = "sentence"
    chunker_kwargs: dict[str, Any] = field(default_factory=dict)

    # Normalisation
    normalize: bool = True
    normalizer_steps: list[str] = field(
        default_factory=lambda: ["unicode", "whitespace"]
    )
    normalizer_kwargs: dict[str, Any] = field(default_factory=dict)

    # NLP enrichment
    enrich: bool = False
    enricher_kwargs: dict[str, Any] = field(default_factory=dict)

    # Embedding
    embed: bool = False
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_kwargs: dict[str, Any] = field(default_factory=dict)

    # Similarity index / retrieval
    build_index: bool = False
    retrieval_config: RetrievalConfig | None = None
    index_kwargs: dict[str, Any] = field(default_factory=dict)

    # Provenance defaults
    source_title: str | None = None
    source_author: str | None = None
    source_type: SourceType | str | None = None
    collection_id: str | None = None
    default_language: str | list[str] | None = None

    # Filter
    filter_kwargs: dict[str, Any] = field(default_factory=dict)

    # Download / URL handling
    max_download_bytes: int = _DEFAULT_BUILDER_MAX_DOWNLOAD_BYTES
    """Maximum download size per URL in bytes. Default: 500 MB."""

    download_timeout: int = _DEFAULT_BUILDER_DOWNLOAD_TIMEOUT
    """HTTP timeout for URL downloads in seconds. Default: 120."""

    download_max_retries: int = _DEFAULT_BUILDER_DOWNLOAD_MAX_RETRIES
    """Maximum retry attempts for transient HTTP errors (429, 500, 502,
    503, 504) during URL downloads.  Set to ``0`` to disable retries.
    Default: 3."""

    download_retry_backoff: float = _DEFAULT_BUILDER_DOWNLOAD_RETRY_BACKOFF
    """Base delay in seconds for exponential back-off between download
    retries.  Actual wait = ``download_retry_backoff * 2 ** attempt``.
    Default: 1.0."""

    max_archive_files: int = 10_000
    """Maximum file count inside a single archive. Default: 10,000."""

    max_archive_bytes: int = 2 * 1024 * 1024 * 1024
    """Maximum cumulative extracted size per archive. Default: 2 GB."""

    # URL content-type probing
    probe_url_content_type: bool = True
    """Probe extensionless URLs with a HEAD request to determine the correct
    reader.  When ``True`` (default), any URL that :func:`classify_url`
    classifies as ``WEB_PAGE`` *and* has no file extension in its path
    is probed via :func:`probe_url_kind` before routing.  Set to
    ``False`` to skip the extra network round-trip (e.g. when all your
    URLs already carry file extensions or you want pure-offline
    operation).  Default: ``True``."""

    probe_url_timeout: int = 15
    """HTTP timeout in seconds for the URL-probing HEAD request.
    Default: 15."""

    # Parallelism
    max_workers: int = 1

    # Advanced downloader overrides. Appended deliberately so existing
    # positional BuilderConfig construction keeps its historical field order.
    reader_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    downloader_kwargs: dict[str, Any] = field(default_factory=dict)

    # Immutable transport/resource preset. Appended to preserve the historical
    # positional order of every pre-existing BuilderConfig field.
    download_policy: object | None = None

    # Document identity scheme (R2-3). Appended last, like the two above.
    doc_id_scheme: DocIdScheme | str = DocIdScheme.SHA256

    # Retrieval scope (R2-2), bound to every index the builder builds.
    security_filter: object | None = None

    # Folder with what earlier builds read from local files.
    reuse_dir: str | Path | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        """Coerce ``doc_id_scheme`` whenever it is set.

        Notes
        -----
        The dataclass ``__init__`` assigns through here too, so a typo fails at
        construction or at the assignment, never after an ingestion.
        """
        if name == "doc_id_scheme":
            value = DocIdScheme.coerce(value)
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        """Validate ``reader_kwargs``; reject ambiguous download policy.

        ``download_policy`` is the canonical transport/resource policy.  The
        legacy scalar fields remain supported when no policy is supplied, but
        silently ignoring a non-default legacy value beside an explicit policy
        makes user intent impossible to determine.  Deliberate per-build
        overrides belong in ``downloader_kwargs``.
        """
        # Same key rule as ZipReader.reader_kwargs: lower case, leading dot.
        normalised: dict[str, dict[str, Any]] = {}
        for ext, options in self.reader_kwargs.items():
            if not isinstance(ext, str) or not ext.strip("."):
                raise ValueError(
                    "BuilderConfig.reader_kwargs keys must be file extensions"
                    f" ('.txt' or 'txt'); got {ext!r}."
                )
            if not isinstance(options, Mapping):
                raise TypeError(
                    f"BuilderConfig.reader_kwargs[{ext!r}] must be a mapping of"
                    f" reader options; got {type(options).__name__}."
                )
            key = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            if key in normalised:
                raise ValueError(
                    f"BuilderConfig.reader_kwargs names {key!r} twice ({ext!r})."
                )
            normalised[key] = dict(options)
        self.reader_kwargs = normalised
        if self.download_policy is None:
            return

        conflicts: list[str] = []
        if self.max_download_bytes != _DEFAULT_BUILDER_MAX_DOWNLOAD_BYTES:
            conflicts.append("max_download_bytes")
        if self.download_timeout != _DEFAULT_BUILDER_DOWNLOAD_TIMEOUT:
            conflicts.append("download_timeout")
        if self.download_max_retries != _DEFAULT_BUILDER_DOWNLOAD_MAX_RETRIES:
            conflicts.append("download_max_retries")
        if self.download_retry_backoff != _DEFAULT_BUILDER_DOWNLOAD_RETRY_BACKOFF:
            conflicts.append("download_retry_backoff")

        if conflicts:
            joined = ", ".join(conflicts)
            raise ValueError(
                "BuilderConfig.download_policy cannot be combined with customized "
                f"legacy download field(s): {joined}. Put transport/resource "
                "settings in DownloadPolicy and use downloader_kwargs only for "
                "deliberate per-build overrides."
            )


# =====================================================================
# Build result
# =====================================================================


@dataclass
class BuildResult:
    """Result of a corpus build operation.

    Parameters
    ----------
    documents : list[CorpusDocument]
        The processed documents.
    n_sources : int
        Number of source files/URLs processed.
    n_raw : int
        Total raw chunks before filtering.
    n_filtered : int
        Chunks removed by filtering.
    n_normalised : int
        Chunks that were text-normalised.
    n_enriched : int
        Chunks that were NLP-enriched.
    n_embedded : int
        Chunks that were embedded.
    index : RetrievalIndex or None
        Built similarity index (if ``build_index=True``).
    errors : list[ErrorRecord]
        ``(input_path, exception)`` pairs for failed sources.
    reuse : ReuseReport or None
        What was taken from ``BuilderConfig.reuse_dir`` and what was read;
        ``None`` when no folder is set.

    Notes
    -----
    **User note:** Access documents directly::

        result = builder.build("./data/")
        for doc in result.documents:
            print(doc.text[:80])
    """

    documents: list[Any] = field(default_factory=list)
    n_sources: int = 0
    n_raw: int = 0
    n_filtered: int = 0
    n_normalised: int = 0
    n_enriched: int = 0
    n_embedded: int = 0
    index: Any = None
    errors: list = field(default_factory=list)
    """Structured diagnostics, one per failed source.

    Holds :class:`~scikitplot.corpus._diagnostics.ErrorRecord`, not live
    exceptions.  A live exception is not JSON-serialisable (F-R02-03) and
    retains its traceback's frame locals -- measured at 139x the necessary
    memory for 2000 failures (F-R11-02).
    """
    reuse: ReuseReport | None = None

    @property
    def n_documents(self) -> int:
        """Number of :class:`~scikitplot.corpus.CorpusDocument` instances in :attr:`documents`.

        Returns
        -------
        int
        """
        return len(self.documents)

    @property
    def success_rate(self) -> float:
        """Fraction of ingested sources that completed without error.

        Returns
        -------
        float
            ``(n_sources - len(errors)) / n_sources`` in ``[0.0, 1.0]``.
            Returns ``1.0`` when no sources were processed.
        """
        total = self.n_sources
        if total == 0:
            return 1.0
        return (total - len(self.errors)) / total

    def summary(self) -> str:
        """Return a multi-line human-readable build summary.

        Returns
        -------
        str
            Multi-line string reporting sources, documents, normalisation,
            enrichment, embedding counts, and any errors.
        """
        lines = [
            "CorpusBuilder result:",
            f"  Sources:    {self.n_sources}",
            f"  Raw chunks: {self.n_raw}",
            f"  Filtered:   {self.n_filtered}",
            f"  Documents:  {self.n_documents}",
            f"  Normalised: {self.n_normalised}",
            f"  Enriched:   {self.n_enriched}",
            f"  Embedded:   {self.n_embedded}",
            f"  Index:      {'built' if self.index else 'none'}",
            f"  Errors:     {len(self.errors)}",
        ]
        if self.reuse is not None:
            lines.append(f"  Reuse:      {self.reuse.summary()}")
        return "\n".join(lines)


# =====================================================================
# CorpusBuilder
# =====================================================================


_GLOB_CHARS = ("*", "?", "[")


def _glob_base(pattern: str, path_cls: type[PurePath] = Path) -> PurePath:
    """
    Return the wildcard-free prefix of a glob pattern: the directory it names.

    Parameters
    ----------
    pattern : str
        Glob pattern, absolute or relative (``"docs/**/*.md"``).
    path_cls : type of pathlib.PurePath, default pathlib.Path
        Path flavour, so Windows patterns can be tested on any system.

    Returns
    -------
    pathlib.PurePath
        Leading parts with no ``*``, ``?`` or ``[`` (``docs``); ``.`` when
        the first part already has one. Matches of the pattern start with
        this prefix as written, so ``match.relative_to(base)`` holds.
    """
    parts = []
    for part in path_cls(pattern).parts:
        if any(c in part for c in _GLOB_CHARS):
            break
        parts.append(part)
    return path_cls(*parts) if parts else path_cls(".")


@dataclass
class _ReadingNote:
    """What the store must know of one source beside its documents."""

    omitted: int = 0
    problem: str | None = None


#: ``note`` of the source that this thread reads. One source is read by one
#: thread, so builds that run at the same time do not mix their notes.
_READING = threading.local()


def _note_problem(problem: str) -> None:
    """Note that the source being read did not give all that is in it."""
    note = getattr(_READING, "note", None)
    if note is not None:
        note.problem = note.problem or problem


def _local_bases(sources: Sequence[str | Path]) -> list[Path]:
    """Return the file or folder that each source names; none for an address."""
    bases = []
    for source in map(str, sources):
        if source.startswith(("http://", "https://")) or not source.strip():
            continue
        is_glob = any(char in source for char in _GLOB_CHARS)
        bases.append(Path(_glob_base(source)) if is_glob else Path(source))
    return bases


def _skip_reason(path: Path, base: PurePath, supported: set[str]) -> str | None:
    """
    Return why a file found under *base* is left out of a corpus, or ``None``.

    One rule for directory and glob sources. Reasons: ``"symlink"``;
    ``"hidden"`` when a part *below* ``base`` starts with ``.`` or is
    ``__pycache__`` (parts of ``base`` itself are the caller's choice);
    ``"unsupported"`` when no reader is registered for the extension (an
    empty *supported* set means no reader list is known: nothing is
    refused for that reason).
    """
    if path.is_symlink():
        logger.debug("Skipping symlink: %s", path)
        return "symlink"
    try:
        below = path.relative_to(base).parts if str(base) != "." else path.parts
    except ValueError:  # not written below base (should not happen for a match)
        below = path.parts
    if any(part.startswith(".") or part == "__pycache__" for part in below):
        return "hidden"
    if supported and path.suffix.lower() not in supported:
        logger.debug("Skipping unsupported extension: %s", path)
        return "unsupported"
    return None


def _reader_takes(ext: str, name: str) -> bool:
    """Return whether the reader registered for *ext* has a field *name*."""
    import dataclasses  # noqa: PLC0415

    from ._base import DocumentReader  # noqa: PLC0415

    cls = DocumentReader._registry.get(ext)
    return bool(
        cls is not None
        and dataclasses.is_dataclass(cls)
        and any(f.name == name for f in dataclasses.fields(cls))
    )


class CorpusBuilder:
    """Unified corpus builder — end-to-end pipeline orchestrator.

    Parameters
    ----------
    config : BuilderConfig or None, optional
        Pipeline configuration.  ``None`` uses defaults.

    Notes
    -----
    **User note:** Typical usage::

        from scikitplot.corpus import CorpusBuilder, BuilderConfig

        # Simple: process a directory of PDFs
        builder = CorpusBuilder()
        result = builder.build("./papers/")

        # Full pipeline: chunk → normalise → enrich → embed → index
        config = BuilderConfig(
            chunker="paragraph",
            normalize=True,
            enrich=True,
            embed=True,
            build_index=True,
            collection_id="shakespeare-corpus",
        )
        builder = CorpusBuilder(config)
        result = builder.build(["hamlet.txt", "othello.txt"])

        # Search
        results = builder.search("To be or not to be")

        # Export to LangChain
        lc_docs = builder.to_langchain()

        # Export to MCP
        mcp_result = builder.to_mcp_tool_result("death soliloquy")

    **Developer note:** The builder is the single orchestration
    point.  It lazily creates component instances on first use
    and caches them.  Each ``build()`` call produces an independent
    ``BuildResult``.

    See Also
    --------
    scikitplot.corpus._pipeline.CorpusPipeline : Lower-level
        pipeline (used internally by the builder).
    scikitplot.corpus._adapters : Conversion functions for
        downstream consumers.
    scikitplot.corpus._similarity.RetrievalIndex : Search engine.

    Examples
    --------
    >>> builder = CorpusBuilder(BuilderConfig(embed=True))
    >>> result = builder.build("./data/books/")
    >>> print(result.summary())
    >>> lc_docs = builder.to_langchain()
    """

    def __init__(
        self,
        config: BuilderConfig | None = None,
        *,
        factories: Any | None = None,
    ) -> None:
        """Initialise the builder with a :class:`BuilderConfig`.

        Parameters
        ----------
        config : BuilderConfig or None, optional
            Configuration object controlling every stage of the pipeline.
            When ``None``, defaults are used:
            ``BuilderConfig(chunker="sentence", normalize=True)``.
        factories : BuilderFactories or None, optional
            User construction policy for readers, filters, downloaders,
            chunkers, normalizers, enrichers and embedding engines. The type is
            imported lazily so ordinary CorpusBuilder construction remains
            dependency-light. ``FactoryCorpusBuilder`` is a compatibility
            facade over this native seam.

        Notes
        -----
        Heavy components (embedder, enricher, similarity index) are
        **lazily initialised** — the first call to :meth:`build` loads
        them.  Constructing a :class:`CorpusBuilder` is therefore fast
        and does not import optional dependencies.
        """
        self.config = config or BuilderConfig()
        self.factories = factories
        if factories is not None:
            # Keep the core builder independent from the customization module at
            # import time, but validate eagerly when the feature is requested.
            from ._custom_hooks import BuilderFactories  # noqa: PLC0415

            if not isinstance(factories, BuilderFactories):
                raise TypeError(
                    "factories must be BuilderFactories or None; "
                    f"got {type(factories).__name__}"
                )
        self._result: BuildResult | None = None

        # Lazy-initialised components
        self._chunker: Any = None
        self._filter: Any = None
        self._normalizer_pipeline: Any = None
        self._enricher: Any = None
        self._embedding_engine: Any = None
        self._index: Any = None

        # Accumulates omitted-chunk count during a single build() call.
        # Reset to 0 at the start of each build() and read after ingestion.
        self._n_filtered_current_build: int = 0

        # The settings from which the kept chunker and filter were made.
        self._chunker_spec: tuple[Any, dict[str, Any]] = (None, {})
        self._filter_spec: dict[str, Any] = {}

        # Temporary directory for downloaded/extracted files.
        # Created lazily on first use; cleaned up by close() or __exit__.
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    # ------------------------------------------------------------------
    # Context manager — auto-cleanup of temp files
    # ------------------------------------------------------------------

    def __enter__(self) -> Self:
        """Enter the context manager.

        Enables ``with CorpusBuilder(config) as builder:`` pattern.
        Resources are lazy-loaded on the first :meth:`build` call.

        Returns
        -------
        CorpusBuilder
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit the context manager.

        Notes
        -----
        Cleans up any temporary directories created during URL ingestion.
        The internal ``_result`` and lazy-loaded components remain usable
        after the ``with`` block.
        """
        self.close()

    def close(self) -> None:
        """Clean up temporary files created during downloads/extraction.

        Notes
        -----
        Safe to call multiple times. After calling, the builder can
        still be used — a new temp directory will be created on next
        download.
        """
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Temp dir cleanup error: %s", exc)
            self._temp_dir = None

    def _get_temp_dir(self) -> Path:
        """Get or create the temporary directory for downloads/extraction.

        Returns
        -------
        Path
            Absolute path to the temporary directory.
        """
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="skplt_corpus_")
        return Path(self._temp_dir.name)

    # ==================================================================
    # Primary API: build
    # ==================================================================

    def build(  # noqa: PLR0912
        self,
        input_path: str | Path | Sequence[str | Path],
        *,
        source_title: str | None = None,
        source_author: str | None = None,
        collection_id: str | None = None,
    ) -> BuildResult:
        """Build a corpus from one or more sources.

        Parameters
        ----------
        input_path : str, Path, or Sequence[str | Path]
            File path(s), directory path(s), or URL(s).  Accepts:

            - A single file path: ``"hamlet.txt"``
            - A directory: ``"./papers/"`` (recursive)
            - A URL: ``"https://example.com/article"``
            - A list of any mix: ``["a.pdf", "b.mp4", "https://..."]``
        source_title : str or None, optional
            Override ``config.source_title`` for this build.
        source_author : str or None, optional
            Override ``config.source_author``.
        collection_id : str or None, optional
            Override ``config.collection_id``.

        Returns
        -------
        BuildResult
            The build result with documents, counts, and index.

        Raises
        ------
        ValueError
            If no valid input_path sources are found.
        """
        cfg = self.config
        title = source_title or cfg.source_title
        author = source_author or cfg.source_author
        coll_id = collection_id or cfg.collection_id

        # Resolve the configured components before any source is read (R3-1,
        # R3-4): a bad chunker name or option, or an unknown normaliser step,
        # raises here instead of failing once per source inside the per-source
        # error handler (which logged it and returned no documents).
        self._get_chunker()
        if cfg.normalize:
            self._get_normalizer_pipeline()

        # Normalise sources to a list
        if isinstance(input_path, (str, Path)):  # noqa: SIM108
            source_list = [input_path]
        else:
            source_list = list(input_path)

        # Expand directories
        expanded = self._expand_sources(source_list)
        if not expanded:
            raise ValueError(f"No valid input_path sources found in: {source_list!r}")

        store: SourceStore | None = None
        if cfg.reuse_dir is not None:
            from ._reuse import SourceStore  # noqa: PLC0415

            store = SourceStore(cfg.reuse_dir, _local_bases(source_list))

        result = BuildResult(n_sources=len(expanded))

        # ① Ingest: source → reader → raw chunks → documents
        # Reset per-build omitted counter before ingestion starts.
        self._n_filtered_current_build = 0
        all_docs: list[Any] = []

        if cfg.max_workers > 1 and len(expanded) > 1:
            # Parallel ingestion via ThreadPoolExecutor.
            # IO-bound work (downloads, OCR, ASR) benefits from threads.
            # self._n_filtered_current_build is protected by the GIL:
            # reads/writes to a Python int are atomic at the bytecode level.
            import concurrent.futures  # noqa: PLC0415

            n_workers = min(cfg.max_workers, len(expanded))
            logger.info(
                "build(): parallel ingestion of %d input_path sources with %d workers.",
                len(expanded),
                n_workers,
            )

            def _ingest_one(src: Any) -> tuple[Any, list[Any], Exception | None]:
                try:
                    docs = self._ingest_named(
                        src,
                        store=store,
                        source_title=title,
                        source_author=author,
                        collection_id=coll_id,
                    )
                    return src, docs, None
                except Exception as exc:  # noqa: BLE001
                    return src, [], exc

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=n_workers,
                thread_name_prefix="skplt_corpus_",
            ) as executor:
                futures = {executor.submit(_ingest_one, src): src for src in expanded}
                for future in concurrent.futures.as_completed(futures):
                    src, docs, exc = future.result()
                    if exc is not None:
                        logger.error("Failed to ingest %s: %s", src, exc)
                        result.errors.append(
                            ErrorRecord.from_exception(
                                exc,
                                code="SOURCE_INGEST_FAILED",
                                category=ErrorCategory.SOURCE,
                                stage="ingest",
                                source_id=str(src),
                            )
                        )
                    else:
                        all_docs.extend(docs)
        else:
            # Serial ingestion (default, max_workers=1).
            for src in expanded:
                try:
                    docs = self._ingest_named(
                        src,
                        store=store,
                        source_title=title,
                        source_author=author,
                        collection_id=coll_id,
                    )
                    all_docs.extend(docs)
                except (  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
                    Exception  # ruff: ignore[blind-except]
                ) as exc:
                    logger.error("Failed to ingest %s: %s", src, exc)
                    result.errors.append(
                        ErrorRecord.from_exception(
                            exc,
                            code="SOURCE_INGEST_FAILED",
                            category=ErrorCategory.SOURCE,
                            stage="ingest",
                            source_id=str(src),
                        )
                    )

        result.n_raw = len(all_docs)
        if store is not None:
            result.reuse = store.finish()

        # ② Filter count — the reader's get_documents() already filtered
        # chunks and stored the omitted count in _last_n_omitted.  Collect
        # it from every reader that was created during _ingest_source.
        # _last_n_omitted is set on each DocumentReader after get_documents()
        # completes.  We sum it here so BuildResult.n_filtered is accurate.
        result.n_filtered = self._n_filtered_current_build

        documents = all_docs

        # ④ Normalise (using existing _normalizers.NormalizationPipeline)
        if cfg.normalize and documents:
            # normalizer = self._get_normalizer()
            pipeline = self._get_normalizer_pipeline()
            documents = pipeline.normalize_batch(documents)
            result.n_normalised = sum(
                1 for d in documents if getattr(d, "normalized_text", None) is not None
            )

        # ⑤ Enrich (NLPEnricher — new component)
        if cfg.enrich and documents:
            enricher = self._get_enricher()
            documents = enricher.enrich_documents(documents)
            result.n_enriched = sum(
                1 for d in documents if getattr(d, "tokens", None) is not None
            )

        # ⑥ Embed
        if cfg.embed and documents:
            documents, n_embedded = self._embed_documents(documents)
            result.n_embedded = n_embedded

        result.documents = documents

        # ⑦ Build index
        if cfg.build_index and documents:
            from ._similarity import (  # noqa: PLC0415
                RetrievalIndex,
            )

            idx_cfg = self._get_index_config()
            self._index = RetrievalIndex(
                config=idx_cfg, security_filter=self.config.security_filter
            )
            self._index.build(documents)
            result.index = self._index

        self._result = result
        logger.info(result.summary())
        return result

    def add(
        self,
        input_path: str | Path | Sequence[str | Path],
        *,
        source_title: str | None = None,
        source_author: str | None = None,
        source_type: str | None = None,
        collection_id: str | None = None,
        rebuild_index: bool = True,
    ) -> BuildResult:
        """Add sources to an existing corpus without re-processing.

        Incrementally ingests new sources and appends their documents to
        the existing :attr:`BuildResult`. Optionally rebuilds the
        similarity index to include the new documents.

        Parameters
        ----------
        input_path : str, Path, or Sequence[str | Path]
            File path(s), directory path(s), or URL(s) to add.
        source_title : str or None, optional
            Override title for new sources.
        source_author : str or None, optional
            Override author for new sources.
        source_type : str or None, optional
            Override ``source_type`` for new sources (e.g. ``"audio"``).
            When ``None`` the type is inferred from each file extension.
            Default: ``None``.
        collection_id : str or None, optional
            Override collection id for new sources.
        rebuild_index : bool, optional
            When ``True`` and ``config.build_index`` is enabled,
            rebuild the similarity index with all documents (existing +
            new). Default: ``True``.

        Returns
        -------
        BuildResult
            The updated result containing all documents.

        Raises
        ------
        RuntimeError
            If :meth:`build` has not been called yet.
        ValueError
            If no valid sources are found.

        Notes
        -----
        **User note:** Use this to extend a corpus after the initial
        ``build()``::

            builder = CorpusBuilder(config)
            result = builder.build("./initial_data/")
            result = builder.add("./new_data/")
            result = builder.add("https://example.com/article")

        **Developer note:** Normalisation, enrichment, and embedding
        are applied to the new documents only. The index is rebuilt
        from scratch over all documents because incremental index
        updates are not supported by all backends.
        """
        if self._result is None:
            raise RuntimeError(
                "No corpus built yet. Call build() first, then add() to extend."
            )

        # Save existing documents before build() replaces _result
        existing_docs = list(self._result.documents)
        existing_counts = (
            self._result.n_sources,
            self._result.n_raw,
            self._result.n_filtered,
            self._result.n_normalised,
            self._result.n_enriched,
            self._result.n_embedded,
            list(self._result.errors),
        )

        # Temporarily override source_type in config when the caller
        # supplies an explicit value.  Restore it after build() returns
        # (or raises) so the builder's config remains consistent.
        _prev_source_type = self.config.source_type
        if source_type is not None:
            self.config.source_type = source_type
        try:
            # Build new sources (this replaces self._result)
            new_result = self.build(
                input_path,
                source_title=source_title,
                source_author=source_author,
                collection_id=collection_id,
            )
        finally:
            self.config.source_type = _prev_source_type

        # Merge: prepend existing docs, accumulate counts
        merged_docs = existing_docs + new_result.documents
        new_result.documents = merged_docs
        new_result.n_sources += existing_counts[0]
        new_result.n_raw += existing_counts[1]
        new_result.n_filtered += existing_counts[2]
        new_result.n_normalised += existing_counts[3]
        new_result.n_enriched += existing_counts[4]
        new_result.n_embedded += existing_counts[5]
        new_result.errors = existing_counts[6] + new_result.errors

        # Rebuild index over all documents if configured
        if rebuild_index and self.config.build_index and merged_docs:
            from ._similarity import (  # noqa: PLC0415
                RetrievalIndex,
            )

            idx_cfg = self._get_index_config()
            self._index = RetrievalIndex(
                config=idx_cfg, security_filter=self.config.security_filter
            )
            self._index.build(merged_docs)
            new_result.index = self._index

        self._result = new_result
        logger.info(
            "add(): merged %d existing + %d new = %d total documents.",
            len(existing_docs),
            len(new_result.documents) - len(existing_docs),
            len(merged_docs),
        )
        return self._result

    # ==================================================================
    # Search API
    # ==================================================================

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        match_mode: str = "hybrid",
        filter: Any | None = None,  # noqa: A002
        **kwargs: Any,
    ) -> list[Any]:
        """Search the built corpus.

        Parameters
        ----------
        query : str
            Natural language query.
        top_k : int, optional
            Maximum results.
        match_mode : str, optional
            ``"strict"``, ``"keyword"``, ``"semantic"``, or
            ``"hybrid"``.
        filter : Filter, mapping or None, optional
            Restrict the search to matching documents (R2-2); see
            :meth:`~scikitplot.corpus.RetrievalIndex.search`.
        **kwargs
            Additional ``RetrievalConfig`` parameters.

        Returns
        -------
        list[RetrievalHit]
            Ranked results.

        Raises
        ------
        RuntimeError
            If no index has been built.
        RuntimeError
            If ``match_mode`` is ``"semantic"`` or ``"hybrid"`` and
            no embedding engine is configured.
        """
        if self._index is None:
            raise RuntimeError(
                "No index built. Call build() with config.build_index=True first."
            )

        if match_mode in ("semantic", "hybrid") and not self.config.embed:
            raise RuntimeError(
                f"match_mode={match_mode!r} requires embeddings. "
                f"Set embed=True in BuilderConfig and rebuild."
            )

        from ._similarity import RetrievalConfig  # noqa: PLC0415

        cfg = RetrievalConfig(
            top_k=top_k,
            match_mode=match_mode,
            **kwargs,
        )

        # Auto-embed query for SEMANTIC/HYBRID
        qe = None
        if match_mode in ("semantic", "hybrid"):
            engine = self._get_embedding_engine()
            if engine is not None:
                embs = engine.embed([query])
                if embs is not None and len(embs) > 0:
                    qe = embs[0]

        return self._index.search(
            query,
            config=cfg,
            query_embedding=qe,
            filter=filter,
        )

    # ==================================================================
    # Export / adapter API
    # ==================================================================

    def to_langchain(self) -> list[Any]:
        """Export documents as LangChain ``Document`` objects.

        Returns
        -------
        list[langchain_core.documents.Document] or list[dict]
        """
        from ._adapters import to_langchain_documents  # noqa: PLC0415

        return to_langchain_documents(self._get_documents())

    def to_langgraph_state(
        self,
        query: str = "",
        match_mode: str = "",
    ) -> dict[str, Any]:
        """Export as LangGraph-compatible state dict.

        Returns
        -------
        dict[str, Any]
        """
        from ._adapters import to_langgraph_state  # noqa: PLC0415

        return to_langgraph_state(
            self._get_documents(),
            query=query,
            match_mode=match_mode,
        )

    def to_mcp_resources(
        self,
        uri_prefix: str = "corpus://",
    ) -> list[dict[str, Any]]:
        """Export as MCP resources.

        Returns
        -------
        list[dict[str, Any]]
        """
        from ._adapters import to_mcp_resources  # noqa: PLC0415

        return to_mcp_resources(
            self._get_documents(),
            uri_prefix=uri_prefix,
        )

    def to_mcp_tool_result(
        self,
        query: str,
        *,
        top_k: int = 10,
        match_mode: str = "hybrid",
    ) -> dict[str, Any]:
        """Search and format result as MCP tool response.

        Parameters
        ----------
        query : str
            Search query.
        top_k : int, optional
            Maximum results.
        match_mode : str, optional
            Match mode.

        Returns
        -------
        dict[str, Any]
            MCP ``tools/call`` response.
        """
        from ._adapters import to_mcp_tool_result  # noqa: PLC0415

        results = self.search(
            query,
            top_k=top_k,
            match_mode=match_mode,
        )
        return to_mcp_tool_result([r.doc for r in results])

    def to_mcp_server(
        self,
        server_name: str = "corpus-search",
        *,
        policy: Any = None,
    ) -> Any:
        """Create an MCP server adapter.

        Parameters
        ----------
        server_name : str, optional
            MCP server name.
        policy : AccessPolicy, str, mapping or None, optional
            What a client may see, and how much of it.  ``None`` is the
            preset ``"open"``.

        Returns
        -------
        MCPCorpusServer
        """
        from ._adapters import MCPCorpusServer  # noqa: PLC0415

        if self._index is None:
            raise RuntimeError(
                "No index built. Call build() with config.build_index=True first."
            )
        return MCPCorpusServer(
            index=self._index,
            embedding_fn=self._make_embed_fn(),
            server_name=server_name,
            policy=policy,
        )

    def to_langchain_retriever(self) -> Any:
        """Create a LangChain-compatible retriever.

        Returns
        -------
        LangChainCorpusRetriever
        """
        from ._adapters import (  # noqa: PLC0415
            LangChainCorpusRetriever,
        )

        if self._index is None:
            raise RuntimeError(
                "No index built. Call build() with config.build_index=True first."
            )
        return LangChainCorpusRetriever(
            index=self._index,
            embedding_fn=self._make_embed_fn(),
            config=self._index.config,
        )

    def to_huggingface(self) -> Any:
        """Export as HuggingFace Dataset.

        Returns
        -------
        datasets.Dataset or dict[str, list]
        """
        from ._adapters import to_huggingface_dataset  # noqa: PLC0415

        return to_huggingface_dataset(self._get_documents())

    def to_rag_tuples(self) -> list[tuple[str, dict[str, Any], Any]]:
        """Export as ``(text, metadata, embedding)`` tuples.

        Returns
        -------
        list[tuple[str, dict, Any]]
        """
        from ._adapters import to_rag_tuples  # noqa: PLC0415

        return to_rag_tuples(self._get_documents())

    def to_jsonl(self) -> Iterator[str]:
        """Export as JSONL lines.

        Yields
        ------
        str
        """
        from ._adapters import to_jsonl  # noqa: PLC0415

        return to_jsonl(self._get_documents())

    def export(
        self,
        path: str | Path,
        *,
        format: str = "parquet",
        **kwargs: Any,
    ) -> Path:
        """Export documents to a file.

        Parameters
        ----------
        path : str or Path
            Output file path.
        format : str, optional
            ``"csv"``, ``"parquet"``, ``"jsonl"``, ``"json"``,
            ``"pickle"``.
        **kwargs
            Additional kwargs for the export function.

        Returns
        -------
        Path
            The output file path.
        """
        from ._export._export import export_documents  # noqa: PLC0415

        docs = self._get_documents()
        out_path = Path(path)
        export_documents(docs, out_path, format=format, **kwargs)
        logger.info("Exported %d documents to %s", len(docs), out_path)
        return out_path

    # ==================================================================
    # Internal: source expansion
    # ==================================================================

    @staticmethod
    def _expand_sources(  # noqa: PLR0912
        input_path: list[str | Path],
    ) -> list[str | Path]:
        """Expand directories, glob patterns, and validate paths.

        Handles four kinds of source entries:

        1. **URLs** — passed through unchanged (``http://`` or ``https://``).
        2. **Glob patterns** — expanded via ``glob.glob`` with recursive
           support (``**`` is honoured), then filtered exactly like the
           directory before the first wildcard (``_glob_base``). A string
           is treated as a glob if it contains ``*``, ``?``, or ``[`` and
           is *not* a URL. When every match is filtered out, one warning
           gives the counts by reason.
        3. **Directories** — recursively expanded. Only files with
           extensions registered in the ``DocumentReader`` registry are
           included.
        4. **Files** — included directly (even if their extension is not
           registered — the reader will fail later with a clear error).

        Hidden files/directories (starting with ``"."``) and
        ``__pycache__`` *below* the directory or the glob's fixed prefix
        are excluded, so ``~/.cache/docs`` and ``~/.cache/docs/*`` give the
        same files and ``docs/.notes/*.md`` reads the folder it names.
        Symlinks are skipped to prevent traversal loops (``_skip_reason``).
        """
        from ._base import DocumentReader  # noqa: PLC0415

        supported = set(DocumentReader.supported_types())
        expanded: list[str | Path] = []

        for src in input_path:
            src_str = str(src)

            # 1. URL — pass through
            if src_str.startswith(("http://", "https://")):
                expanded.append(src_str)
                continue

            # 2. Glob pattern — expand and filter like the directory it names
            if any(c in src_str for c in _GLOB_CHARS):
                matches = sorted(_glob.glob(src_str, recursive=True))
                if not matches:
                    logger.warning("Glob pattern matched no files: %s", src_str)
                    continue
                base = _glob_base(src_str)
                skipped: dict[str, int] = {}
                kept = 0
                for m in matches:
                    mp = Path(m)
                    if not mp.is_file():
                        continue
                    reason = _skip_reason(mp, base, supported)
                    if reason:
                        skipped[reason] = skipped.get(reason, 0) + 1
                        continue
                    expanded.append(mp)
                    kept += 1
                if not kept and skipped:
                    logger.warning(
                        "Glob pattern %s matched only skipped files (%s).",
                        src_str,
                        ", ".join(f"{n} {r}" for r, n in sorted(skipped.items())),
                    )
                continue

            # 3 / 4. Path (file or directory)
            # Guard: empty or whitespace-only strings silently resolve to CWD
            # via Path("").is_dir() == True.  Treat them as invalid sources.
            if not src_str.strip():
                logger.warning(
                    "_expand_sources: ignoring empty or whitespace-only source %r.",
                    src_str,
                )
                continue

            p = Path(src_str)
            if p.is_file():
                expanded.append(p)
            elif p.is_dir():
                kept, skipped = 0, {}
                for fp in sorted(p.rglob("*")):
                    if not fp.is_file():
                        continue
                    reason = _skip_reason(fp, p, supported)
                    if reason:
                        skipped[reason] = skipped.get(reason, 0) + 1
                        continue
                    expanded.append(fp)
                    kept += 1
                if skipped:
                    # One line per folder, never per file (CX-49): skipped
                    # files are not in the corpus.
                    log = logger.warning if not kept else logger.info
                    log(
                        "Folder %s: %d file(s) kept, %s skipped.",
                        src_str,
                        kept,
                        ", ".join(f"{n} {r}" for r, n in sorted(skipped.items())),
                    )
            else:
                logger.warning("Source not found: %s", src)

        return expanded

    # ==================================================================
    # Internal: source ingestion
    # ==================================================================

    def _ingest_named(
        self, src: Any, *, store: SourceStore | None = None, **kwargs: Any
    ) -> list[Any]:
        """Ingest one source and name its documents by ``config.doc_id_scheme``.

        Notes
        -----
        **Developer.**  R2-3: the scheme is applied once per source, right
        after reading and before any later stage can record an id, the same
        scope as :class:`CorpusPipeline`. ``"sha256"`` keeps the readers'
        content addresses; a failure here is that source's ingest error. The
        store keeps pieces without the scheme, so ``"uuid7"`` names are new on
        every build with it too.
        """
        if store is None:
            documents = self._ingest_source(src, **kwargs)
        elif str(src).startswith(("http://", "https://")):
            store.pass_by(str(src), "an address on the web is always read")
            documents = self._ingest_source(src, **kwargs)
        else:
            documents = self._ingest_stored(Path(src), store, **kwargs)
        return assign_doc_ids(documents, self.config.doc_id_scheme)

    def _ingest_stored(self, src: Path, store: SourceStore, **kwargs: Any) -> list[Any]:
        """Take the pieces of a local file from *store*, or read and store them."""
        from ._reuse import settings_of  # noqa: PLC0415

        note: _ReadingNote | None = None

        def settings() -> dict[str, Any]:
            chunker = self._get_chunker()
            self._get_filter()
            return settings_of(
                src,
                config=self.config,
                builder=self,
                chunker=chunker,
                chunker_spec=self._chunker_spec,
                filter_spec=self._filter_spec,
                options=kwargs,
            )

        def read() -> tuple[list[Any], int, str | None]:
            nonlocal note
            outer = getattr(_READING, "note", None)
            _READING.note = note = _ReadingNote()
            try:
                documents = self._ingest_source(src, **kwargs)
            finally:
                _READING.note = outer
            return documents, note.omitted, note.problem

        documents, omitted = store.documents(src, settings, read)
        if note is None:  # not read, so not counted yet
            self._n_filtered_current_build += omitted
        return documents

    def _note_read(self, reader: Any, *, omitted: int = 0) -> None:
        """Count what the filter left out, and note what did not work."""
        self._n_filtered_current_build += omitted
        note = getattr(_READING, "note", None)
        if note is not None:
            from ._reuse import read_problem  # noqa: PLC0415

            note.omitted += omitted
            note.problem = note.problem or read_problem(reader)

    def _ingest_source(
        self,
        source: str | Path,
        *,
        source_title: str | None = None,
        source_author: str | None = None,
        collection_id: str | None = None,
    ) -> list[Any]:
        """Ingest a single source file or URL into documents.

        Handles three categories of source:

        1. **URLs** — classified via :func:`~._url_handler.classify_url`.
           ``WEB_PAGE`` and ``YOUTUBE`` URLs are routed to
           ``DocumentReader.from_url`` as before. All other URL kinds
           (downloadable file, Google Drive, GitHub) are downloaded to
           a temp file and then processed via ``DocumentReader.create``.
        2. **Archive files** (zip, tar, tar.gz, etc.) — extracted to a
           temp directory, and each supported file inside is processed
           individually via ``DocumentReader.create``.
        3. **Regular files** — processed via ``DocumentReader.create``
           using the extension-based reader registry.

        Parameters
        ----------
        source : str or Path
            File path or URL.
        source_title : str or None, optional
            Override title for provenance.
        source_author : str or None, optional
            Override author for provenance.
        collection_id : str or None, optional
            Override collection id for provenance.

        Returns
        -------
        list[CorpusDocument]
            Documents ingested from the source.
        """
        from ._base import DocumentReader  # noqa: PLC0415

        cfg = self.config
        source_str = str(source)
        is_url = source_str.startswith(("http://", "https://"))

        reader_kwargs: dict[str, Any] = {}
        if source_title:
            reader_kwargs["source_title"] = source_title
        if source_author:
            reader_kwargs["source_author"] = source_author
        if collection_id:
            reader_kwargs["collection_id"] = collection_id
        if cfg.source_type:
            reader_kwargs["source_type"] = cfg.source_type
        if cfg.default_language:
            reader_kwargs["default_language"] = cfg.default_language

        chunker = self._get_chunker()

        # ── URL handling ─────────────────────────────────────────────
        if is_url:
            return self._ingest_url(
                source_str,
                chunker=chunker,
                reader_kwargs=reader_kwargs,
            )

        # ── Archive handling ─────────────────────────────────────────
        # Archives (zip, tar, etc.) are extracted and each file inside
        # is processed individually.  However, some archive extensions
        # have a *dedicated* reader registered (e.g. ALTOReader for
        # .zip).  In that case, try the dedicated reader first — only
        # fall back to generic extraction when the reader yields zero
        # documents (meaning the archive contents didn't match the
        # reader's expected format).
        from ._archive_handler import is_archive  # noqa: PLC0415

        local_path = Path(source_str)
        if local_path.is_file() and is_archive(local_path):
            ext = local_path.suffix.lower()
            has_dedicated_reader = ext in DocumentReader._registry

            if has_dedicated_reader:
                try:
                    reader = self._make_reader(
                        source_str,
                        chunker=chunker,
                        **reader_kwargs,
                    )
                    documents = list(reader.get_documents())
                    self._note_read(reader)
                    if documents:
                        logger.debug(
                            "Ingested %d documents from %s via dedicated reader (%s)",
                            len(documents),
                            source_str,
                            type(reader).__name__,
                        )
                        return documents
                    logger.debug(
                        "Dedicated reader for %s yielded 0 documents; "
                        "falling back to archive extraction.",
                        source_str,
                    )
                except Exception as exc:  # noqa: BLE001
                    _note_problem("its own reader failed")
                    logger.debug(
                        "Dedicated reader for %s failed (%s); "
                        "falling back to archive extraction.",
                        source_str,
                        exc,
                    )

            return self._ingest_archive(
                local_path,
                chunker=chunker,
                reader_kwargs=reader_kwargs,
            )

        # ── Regular file ─────────────────────────────────────────────
        reader = self._make_reader(
            source_str,
            chunker=chunker,
            **reader_kwargs,
        )
        documents = list(reader.get_documents())
        self._note_read(reader, omitted=getattr(reader, "_last_n_omitted", 0))
        logger.debug(
            "Ingested %d documents from %s",
            len(documents),
            source_str,
        )
        return documents

    def _ingest_url(
        self,
        url: str,
        *,
        chunker: Any,
        reader_kwargs: dict[str, Any],
    ) -> list[Any]:
        """Ingest a URL source with automatic classification and download.

        Parameters
        ----------
        url : str
            HTTP/HTTPS URL.
        chunker : ChunkerBase or None
            Chunker to inject into the reader.
        reader_kwargs : dict
            Provenance keyword arguments for the reader.

        Returns
        -------
        list[CorpusDocument]
            Ingested documents.

        Notes
        -----
        **URL classification logic (two-stage):**

        Stage 1 — :func:`classify_url` (extension-based, no network):

        - ``YOUTUBE`` → :class:`YouTubeReader` (always)
        - ``GOOGLE_DRIVE`` → resolve → download → :class:`DocumentReader.create`
        - ``GITHUB_BLOB`` / ``GITHUB_RAW`` → resolve/download → :class:`DocumentReader.create`
        - ``DOWNLOADABLE`` (path has known extension) → download → :class:`DocumentReader.create`
        - ``WEB_PAGE`` (no extension in path) → Stage 2

        Stage 2 — :func:`probe_url_kind` (HEAD request, only for extensionless
        ``WEB_PAGE`` results when :attr:`BuilderConfig.probe_url_content_type`
        is ``True``):

        - ``DOWNLOADABLE`` (Content-Type != text/html) → download → :class:`DocumentReader.create`
        - ``WEB_PAGE`` (Content-Type is text/html or probe failed) → :class:`WebReader`

        This two-stage design means a single extra HEAD request correctly routes
        API endpoints like ``https://iris.who.int/.../content`` (returns
        ``application/pdf``) to :class:`PDFReader` instead of :class:`WebReader`.

        Downloaded files that are archives (ZIP, TAR) are further expanded
        via :meth:`_ingest_archive`.

        Developer note
        --------------
        Stage 2 is only triggered when ALL of:

        1. ``kind == WEB_PAGE`` after stage 1.
        2. ``config.probe_url_content_type is True``.
        3. The URL path has no recognisable file extension — checked via
           ``os.path.splitext(urllib.parse.urlparse(url).path)[1]``.

        Condition 3 avoids redundant HEAD requests for URLs that already carry
        a known extension (e.g. ``https://example.com/article.html``).
        """
        import os as _os  # noqa: PLC0415
        import urllib.parse as _up  # noqa: PLC0415

        from ._base import DocumentReader  # noqa: PLC0415
        from ._url_handler import (  # noqa: PLC0415
            URLKind,
            classify_url,
            probe_url_kind,
        )

        cfg = self.config
        kind = classify_url(url)
        logger.debug("URL classified as %s: %s", kind.value, url)

        # ── Stage 2: probe extensionless WEB_PAGE URLs ──────────────────────
        # Only activate when the initial classification is WEB_PAGE, the
        # config enables probing, and the URL path truly has no extension.
        # This correctly reclassifies API endpoints that serve binary files
        # (PDFs, images, audio) without a file-extension suffix in the path.
        if (
            kind == URLKind.WEB_PAGE
            and cfg.probe_url_content_type
            and not _os.path.splitext(_up.urlparse(url).path)[1]
        ):
            probed = probe_url_kind(url, timeout=cfg.probe_url_timeout)
            if probed != kind:
                logger.info(
                    "probe_url_kind reclassified %s: %s → %s",
                    url,
                    kind.value,
                    probed.value,
                )
                kind = probed

        # ── YouTube: direct transcript fetch ────────────────────────────────
        _tuple = (
            "source_title",
            "source_author",
            "collection_id",
            "source_type",
            "default_language",
        )
        if kind == URLKind.YOUTUBE:
            from_url_kwargs = {k: v for k, v in reader_kwargs.items() if k in _tuple}
            reader = DocumentReader.from_url(
                url,
                chunker=chunker,
                **from_url_kwargs,
            )
            documents = list(reader.get_documents())
            self._n_filtered_current_build += getattr(reader, "_last_n_omitted", 0)
            logger.debug(
                "Ingested %d documents from YouTube URL %s", len(documents), url
            )
            return documents

        # ── WEB_PAGE: HTML scraping ──────────────────────────────────────────
        _tuple = (
            "source_title",
            "source_author",
            "collection_id",
            "source_type",
            "default_language",
        )
        if kind == URLKind.WEB_PAGE:
            from_url_kwargs = {k: v for k, v in reader_kwargs.items() if k in _tuple}
            reader = DocumentReader.from_url(
                url,
                chunker=chunker,
                **from_url_kwargs,
            )
            documents = list(reader.get_documents())
            self._n_filtered_current_build += getattr(reader, "_last_n_omitted", 0)
            logger.debug("Ingested %d documents from web URL %s", len(documents), url)
            return documents

        # ── Downloadable file: centralized downloader → reader ──────────────
        # AnyDownloader owns specialist routing (GDrive/GitHub/direct HTTP),
        # retry policy and DownloadResult metadata.  CorpusBuilder owns only
        # orchestration and reader dispatch.
        downloader = self._make_downloader(url)
        download_result = downloader.download()
        if isinstance(download_result, list):  # defensive: single URL must be scalar
            if len(download_result) != 1:
                raise RuntimeError(
                    "CorpusBuilder downloader returned multiple results for one URL"
                )
            download_result = download_result[0]
        local_path = Path(download_result.output_path)

        # If the downloaded file is an archive, apply the same
        # reader-first logic as _ingest_source: try a dedicated reader
        # (e.g. ALTOReader for .zip) before generic extraction.
        from ._archive_handler import is_archive  # noqa: PLC0415

        if is_archive(local_path):
            ext = local_path.suffix.lower()
            has_dedicated_reader = ext in DocumentReader._registry

            if has_dedicated_reader:
                try:
                    reader = self._make_reader(
                        local_path,
                        chunker=chunker,
                        filename_override=url,
                        **reader_kwargs,
                    )
                    documents = list(reader.get_documents())
                    if documents:
                        logger.debug(
                            "Ingested %d documents from downloaded "
                            "archive %s via dedicated reader (%s)",
                            len(documents),
                            url,
                            type(reader).__name__,
                        )
                        return documents
                    logger.debug(
                        "Dedicated reader for downloaded %s yielded "
                        "0 documents; falling back to extraction.",
                        url,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Dedicated reader for downloaded %s failed "
                        "(%s); falling back to extraction.",
                        url,
                        exc,
                    )

            return self._ingest_archive(
                local_path,
                chunker=chunker,
                reader_kwargs=reader_kwargs,
            )

        # Regular downloaded file → create reader by extension.
        # download_url already inferred the correct extension from Content-Type
        # headers (via _infer_extension_from_headers), so the file on disk has
        # the right suffix even when the URL path had none.
        reader = self._make_reader(
            local_path,
            chunker=chunker,
            filename_override=url,
            **reader_kwargs,
        )
        documents = list(reader.get_documents())
        self._n_filtered_current_build += getattr(reader, "_last_n_omitted", 0)
        logger.debug(
            "Ingested %d documents from downloaded %s → %s",
            len(documents),
            url,
            local_path,
        )
        return documents

    def _ingest_archive(
        self,
        archive_path: Path,
        *,
        chunker: Any,
        reader_kwargs: dict[str, Any],
    ) -> list[Any]:
        """Extract an archive and ingest each file inside.

        Parameters
        ----------
        archive_path : Path
            Path to the archive file.
        chunker : ChunkerBase or None
            Chunker to inject.
        reader_kwargs : dict
            Provenance keyword arguments.

        Returns
        -------
        list[CorpusDocument]
            Documents ingested from all files in the archive.
        """
        from ._archive_handler import (  # noqa: PLC0415
            extract_archive,
        )
        from ._base import DocumentReader  # noqa: PLC0415

        cfg = self.config
        supported = set(DocumentReader.supported_types()) or None
        temp_dir = self._get_temp_dir()
        extract_dir = temp_dir / f"archive_{archive_path.stem}"

        extracted_files = extract_archive(
            archive_path,
            extract_dir,
            supported_extensions=(frozenset(supported) if supported else None),
            max_files=cfg.max_archive_files,
            max_total_bytes=cfg.max_archive_bytes,
        )

        all_docs: list[Any] = []
        for fp in extracted_files:
            try:
                reader = self._make_reader(
                    fp,
                    chunker=chunker,
                    filename_override=f"{archive_path.name}/{fp.relative_to(extract_dir)}",
                    **reader_kwargs,
                )
                docs = list(reader.get_documents())
                self._note_read(reader)
                all_docs.extend(docs)
                logger.debug(
                    "Ingested %d documents from archive member %s",
                    len(docs),
                    fp.name,
                )
            except Exception as exc:  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
                _note_problem("a file in it could not be read")
                logger.warning(
                    "Failed to ingest archive member %s: %s",
                    fp,
                    exc,
                )

        logger.info(
            "Ingested %d documents from %d files in archive %s",
            len(all_docs),
            len(extracted_files),
            archive_path.name,
        )
        return all_docs

    # ==================================================================
    # Internal: lazy component creation
    # ==================================================================

    def _factory(self, name: str) -> Any:
        """Return one configured construction factory, or ``None``.

        The helper keeps factory precedence centralized instead of scattering
        ``getattr(self.factories, ...)`` across ingestion branches.
        """
        if self.factories is None:
            return None
        return getattr(self.factories, name)

    def _get_filter(self) -> Any:
        """Get or create the configured document filter.

        ``BuilderConfig.filter_kwargs`` was historically documented but not
        applied by :class:`CorpusBuilder`.  Centralising filter construction
        here makes that configuration effective and creates a supported seam
        for :class:`FactoryCorpusBuilder`.
        """
        if self._filter is None:
            self._filter_spec = dict(self.config.filter_kwargs)
            factory = self._factory("filter_factory")
            if factory is not None:
                self._filter = factory()
            else:
                from ._base import CodeAwareFilter, DefaultFilter  # noqa: PLC0415

                # filter_kwargs configure the prose rules; code is kept when
                # it is not blank, as every reader does by default.
                self._filter = CodeAwareFilter(
                    prose=DefaultFilter(**dict(self.config.filter_kwargs))
                )
        return self._filter

    def _make_reader(
        self,
        source: str | Path,
        *,
        chunker: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Construct one reader through the builder's single reader seam.

        Subclasses/factory adapters may override this method without
        monkey-patching every ingestion branch.  The configured filter is
        injected consistently for local, downloaded and archive-member files.
        """
        kwargs.setdefault("filter_", self._get_filter())
        # Per-extension options from the config; the builder's own keyword
        # arguments (provenance, filter) win on a clash.
        per_ext = self.config.reader_kwargs
        ext = Path(str(source)).suffix.lower()
        for key, value in per_ext.get(ext, {}).items():
            kwargs.setdefault(key, value)
        # An archive reader that reads its members itself (ZipReader) takes
        # the same per-extension mapping, so members get the same options.
        if per_ext and _reader_takes(ext, "reader_kwargs"):
            kwargs.setdefault("reader_kwargs", {k: dict(v) for k, v in per_ext.items()})
        factory = self._factory("reader_factory")
        if factory is not None:
            return factory(source, chunker=chunker, **kwargs)

        from ._base import DocumentReader  # noqa: PLC0415

        return DocumentReader.create(source, chunker=chunker, **kwargs)

    def _make_downloader(self, url: str, **kwargs: Any) -> Any:
        """Construct the URL downloader through one customizable seam."""
        from ._downloader import AnyDownloader  # noqa: PLC0415

        cfg = self.config
        if cfg.download_policy is None:
            options = {
                "timeout": cfg.download_timeout,
                "max_bytes": cfg.max_download_bytes,
                "max_retries": cfg.download_max_retries,
                "retry_backoff": cfg.download_retry_backoff,
            }
        else:
            from ._downloader import download_policy  # noqa: PLC0415

            options = download_policy(cfg.download_policy).to_kwargs()
        options["output_path"] = self._get_temp_dir()
        options.update(dict(cfg.downloader_kwargs))
        options.update(kwargs)
        factory = self._factory("downloader_factory")
        if factory is not None:
            # The factory receives the same resolved resource/security limits
            # as the built-in downloader. It may deliberately override them,
            # but cannot accidentally miss the builder configuration.
            return factory(url, **options)
        return AnyDownloader(input_url=url, **options)

    def _get_index_config(self) -> Any:
        """Return the canonical ``RetrievalConfig`` for index construction.

        ``BuilderConfig.index_kwargs`` is retained as the legacy constructor
        path.  Supplying both representations is ambiguous and therefore
        rejected instead of silently choosing one.
        """
        from ._similarity import RetrievalConfig  # noqa: PLC0415

        explicit = self.config.retrieval_config
        legacy = self.config.index_kwargs
        if explicit is not None and legacy:
            raise ValueError(
                "BuilderConfig.retrieval_config and legacy index_kwargs cannot "
                "both be supplied; use retrieval_config with "
                "RetrievalConfig(index_kwargs={...}) for new code."
            )
        if explicit is not None:
            if not isinstance(explicit, RetrievalConfig):
                raise TypeError(
                    "BuilderConfig.retrieval_config must be RetrievalConfig or None, "
                    f"got {type(explicit).__name__!r}."
                )
            return explicit
        return RetrievalConfig(**legacy)

    def _get_chunker(self) -> Any:
        """Get or create the chunker, auto-bridging if needed."""
        if self._chunker is not None:
            return self._chunker
        self._chunker_spec = (self.config.chunker, dict(self.config.chunker_kwargs))

        factory = self._factory("chunker_factory")
        if factory is not None:
            if self.config.chunker_kwargs:
                # R3-1: an option is never silently ignored.
                raise ValueError(
                    "BuilderConfig.chunker_kwargs cannot apply when a "
                    "chunker_factory is set; configure the chunker in the "
                    f"factory. Got {sorted(self.config.chunker_kwargs)}."
                )
            self._chunker = factory()
            return self._chunker

        cfg = self.config
        chunker_spec = cfg.chunker
        kwargs = dict(cfg.chunker_kwargs)

        from ._chunkers._chunker_bridge import bridge_chunker  # noqa: PLC0415

        if chunker_spec is None:
            # No chunker: each reader's own default chunking applies.
            if kwargs:
                raise ValueError(
                    "BuilderConfig.chunker_kwargs needs a chunker name; "
                    f"chunker is None. Got {sorted(kwargs)}."
                )
            return None

        # Already an instance
        if not isinstance(chunker_spec, str):
            if kwargs:
                # R3-1: an option is never silently ignored.
                raise ValueError(
                    "BuilderConfig.chunker_kwargs cannot apply to a chunker "
                    f"instance ({type(chunker_spec).__name__}); configure the "
                    f"instance itself, or pass a name. Got {sorted(kwargs)}."
                )
            self._chunker = bridge_chunker(chunker_spec)
            return self._chunker

        # By name, through the one name table (R3-1): the ComponentRegistry,
        # where `word` and `semantic` are registered too, and where a user's
        # register_chunker(...) makes a chunker reachable by name. Its config
        # class is built from chunker_kwargs; an unknown key raises TypeError
        # naming the valid fields.
        from ._registry import registry  # noqa: PLC0415

        registry.register_builtins()
        try:
            registry.get_chunker(chunker_spec)
        except KeyError:
            raise ValueError(
                f"Unknown chunker: {chunker_spec!r}. Registered: "
                f"{registry.list_chunkers()}; register one with "
                "registry.register_chunker(...), or pass an instance."
            ) from None
        self._chunker = bridge_chunker(registry.build_chunker(chunker_spec, **kwargs))
        return self._chunker

    def _get_normalizer_pipeline(self) -> Any:
        """Build normalisation pipeline from existing _normalizers module."""
        if self._normalizer_pipeline is not None:
            return self._normalizer_pipeline

        factory = self._factory("normalizer_factory")
        if factory is not None:
            self._normalizer_pipeline = factory()
            return self._normalizer_pipeline

        from ._normalizers import NormalizationPipeline  # noqa: PLC0415
        from ._registry import registry  # noqa: PLC0415

        # R3-4: step names resolve through the registry (the one table, which
        # also has `language_detect` and the user's own normalizers); an
        # unknown step raises instead of being dropped with a warning
        # (`["unicode", "lowercsae"]` used to lose `lowercase` silently).
        registry.register_builtins()
        known = registry.list_normalizers()
        unknown = [
            name
            for name in self.config.normalizer_steps
            if not isinstance(name, str) or name not in known
        ]
        if unknown:
            raise ValueError(
                f"Unknown normalizer step(s) {unknown}; registered: {known}."
            )
        # normalizer_kwargs: {step: {option: value}} for the steps listed
        # (review of R3-1, F4: the field existed, was documented, and was read
        # nowhere). A key that is not a listed step raises; an option the
        # step's constructor does not take raises its own TypeError.
        options = dict(self.config.normalizer_kwargs)
        stray = sorted(map(str, set(options) - set(self.config.normalizer_steps)))
        if stray:
            raise ValueError(
                f"normalizer_kwargs names step(s) {stray} that are not in "
                f"normalizer_steps {list(self.config.normalizer_steps)}; it maps "
                "a step name to that step's options."
            )
        bad = sorted(k for k, v in options.items() if not isinstance(v, Mapping))
        if bad:
            raise TypeError(
                f"normalizer_kwargs[{bad[0]!r}] must be a mapping of options."
            )
        steps = [
            registry.build_normalizer(name, **dict(options.get(name, {})))
            for name in self.config.normalizer_steps
        ]
        self._normalizer_pipeline = NormalizationPipeline(steps=steps)
        return self._normalizer_pipeline

    def _get_enricher(self) -> Any:
        """Get or create the NLP enricher."""
        if self._enricher is not None:
            return self._enricher

        factory = self._factory("enricher_factory")
        if factory is not None:
            self._enricher = factory()
            return self._enricher

        from ._enrichers._nlp_enricher import (  # noqa: PLC0415
            EnricherConfig,
            NLPEnricher,
        )

        ecfg = EnricherConfig(**self.config.enricher_kwargs)
        self._enricher = NLPEnricher(config=ecfg)
        return self._enricher

    def _get_embedding_engine(self) -> Any:
        """Get or create the embedding engine."""
        if self._embedding_engine is not None:
            return self._embedding_engine

        if not self.config.embed:
            return None

        factory = self._factory("embedding_engine_factory")
        if factory is not None:
            self._embedding_engine = factory()
            return self._embedding_engine

        try:
            from ._embeddings import (  # noqa: PLC0415
                EmbeddingEngine,
            )

            self._embedding_engine = EmbeddingEngine(
                model_name=self.config.embedding_model,
                **self.config.embedding_kwargs,
            )
        except ImportError:
            logger.warning(
                "EmbeddingEngine not available. Embeddings will not be computed."
            )
            self._embedding_engine = None

        return self._embedding_engine

    def _embed_documents(
        self,
        documents: list[Any],
    ) -> tuple[list[Any], int]:
        """Embed documents, returning (updated_docs, n_embedded).

        Notes
        -----
        **Developer.** An :class:`EmbeddingEngine` embeds through its own
        ``embed_documents``, which is where the disk cache and the embedding
        manifest live. This method used to call ``engine.embed`` and attach
        the vectors itself, so builder corpora were never cached and never
        stamped with ``embedding_manifest_id``. Engines from a factory that are
        not an ``EmbeddingEngine`` keep the plain ``embed`` path.
        """
        engine = self._get_embedding_engine()
        if engine is None:
            return documents, 0

        from ._embeddings import EmbeddingEngine  # noqa: PLC0415

        if isinstance(engine, EmbeddingEngine):
            try:
                out = engine.embed_documents(list(documents))
            except Exception as exc:  # noqa: BLE001
                logger.error("Embedding failed: %s", exc)
                return documents, 0
            return out, sum(
                1 for doc in out if getattr(doc, "embedding", None) is not None
            )

        texts = []
        for doc in documents:
            nt = getattr(doc, "normalized_text", None)
            texts.append(nt or getattr(doc, "text", ""))

        try:
            embeddings = engine.embed(texts)
        except Exception as exc:  # noqa: BLE001
            logger.error("Embedding failed: %s", exc)
            return documents, 0

        out = []
        n_embedded = 0
        for doc, emb in zip(documents, embeddings):
            if emb is not None:
                out.append(doc.replace(embedding=emb))
                n_embedded += 1
            else:
                out.append(doc)

        return out, n_embedded

    def _make_embed_fn(self):
        """Create a query embedding function for adapters."""
        engine = self._get_embedding_engine()
        if engine is None:
            return None

        def fn(text: str) -> Any:
            """Embed a single query string using the configured engine."""
            embs = engine.embed([text])
            return embs[0] if embs is not None and len(embs) > 0 else None

        return fn

    # ==================================================================
    # Internal: result access
    # ==================================================================

    def _get_documents(self) -> list[Any]:
        """Get documents from the last build result."""
        if self._result is None:
            raise RuntimeError("No corpus built yet. Call build() first.")
        return self._result.documents

    # ==================================================================
    # Repr
    # ==================================================================

    def __repr__(self) -> str:
        """Return a concise summary of the builder state."""
        cfg = self.config
        parts = [
            f"chunker={cfg.chunker!r}",
            f"normalize={cfg.normalize}",
            f"enrich={cfg.enrich}",
            f"embed={cfg.embed}",
            f"build_index={cfg.build_index}",
        ]
        n_docs = self._result.n_documents if self._result else 0
        return f"CorpusBuilder({', '.join(parts)}, n_docs={n_docs})"
