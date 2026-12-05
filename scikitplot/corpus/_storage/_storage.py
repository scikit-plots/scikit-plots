# scikitplot/corpus/_storage/_storage.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
scikitplot.corpus._storage._storage
====================================

Storage backend implementations for persisting and retrieving
:class:`~scikitplot.corpus._schema.CorpusDocument` collections.

Design invariants:

* ``StorageBase`` defines the minimum contract: ``save``, ``save_batch``,
  ``get``, ``query``. All implementations must satisfy it exactly.
* Documents are stored and returned as validated
  :class:`~scikitplot.corpus._schema.CorpusDocument` instances — never
  as raw dicts. Serialisation/deserialisation is an implementation detail
  of each backend.
* Writes are always atomic (temp-file-then-rename or transaction commit).
  Partial writes are not possible from the caller's perspective.
* ``query`` returns a ``QueryResult`` so callers can inspect total count
  separately from the page slice without a second round-trip.
* All backends are thread-safe for concurrent reads; write serialisation
  is the caller's responsibility for ``InMemoryStorage`` and
  ``JSONLStorage`` (SQLiteStorage uses WAL and is safer for concurrent
  writes).

Python compatibility:

Python 3.8-3.15. Only stdlib used: ``json``, ``sqlite3``, ``threading``,
``pathlib``, ``dataclasses``.
"""  # noqa: D205, D400

from __future__ import annotations

import abc
import contextlib
import json
import logging
import os
import pathlib
import re
import sqlite3
import threading
from dataclasses import dataclass, field  # noqa: F401
from enum import unique
from typing import (  # noqa: F401
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
)

if TYPE_CHECKING:
    import sys

    if sys.version_info >= (3, 11):
        from typing import Self
    else:
        try:
            from typing_extensions import Self
        except ImportError:
            Self = object

from .._atomic import atomic_write_path
from .._schema import (  # noqa: F401
    ChunkingStrategy,
    CorpusDocument,
    IncompatibleSchemaError,
    SectionType,
    SourceType,
    _StrEnumBase,
)

logger = logging.getLogger(__name__)

__all__ = [
    "FilterSupport",
    "InMemoryStorage",
    "JSONLStorage",
    "QueryResult",
    "SQLiteStorage",
    "StorageBase",
    "StorageQuery",
]


# ===========================================================================
# Query / result containers
# ===========================================================================


@dataclass(frozen=True)
class StorageQuery:
    """
    Query parameters for :meth:`StorageBase.query`.

    Parameters
    ----------
    input_path : str or None, optional
        Filter to documents from this source file. Default: ``None`` (all).
    source_type : str or None, optional
        Filter to documents with this ``source_type`` value. Default: ``None``.
    language : str or None, optional
        Filter by ISO 639-1 language code. Default: ``None``.
    section_type : str or None, optional
        Filter by ``SectionType`` value string. Default: ``None``.
    collection_id : str or None, optional
        Filter by corpus collection identifier. Default: ``None``.
    parent_doc_id : str or None, optional
        Filter to the direct children of this ``doc_id``.  Without this the
        document hierarchy was recorded but unqueryable -- "give me the
        children of X" was inexpressible (finding F-R08-02). Default: ``None``.
    full_text : str or None, optional
        Full-text search string, matched as a whole: native FTS5 phrase
        matching on ``SQLiteStorage``, a case-insensitive substring scan
        elsewhere (reported as ``EMULATED``). Never read as FTS5 syntax; on
        ``SQLiteStorage`` a NUL character or a lone surrogate, which no FTS5
        query can carry, matches as a space. For ranked retrieval by any of
        the words, use :meth:`SQLiteStorage.search_text`. Default: ``None``.
    limit : int, optional
        Maximum number of results to return. Default: ``100``.
    offset : int, optional
        Zero-based result offset for pagination. Default: ``0``.
    """

    input_path: str | None = None
    source_type: str | None = None
    language: str | None = None
    section_type: str | None = None
    collection_id: str | None = None
    parent_doc_id: str | None = None
    full_text: str | None = None
    limit: int = 100
    offset: int = 0


@unique
class FilterSupport(_StrEnumBase):
    """How a backend handled one requested filter.

    Notes
    -----
    **User-focused.**  Every backend answers, per filter, exactly one of these.
    ``SUPPORTED`` and ``EMULATED`` both mean the filter *was applied*; they
    differ in ranking quality and cost.  ``REJECTED`` means the query did not
    run.

    **Developer-focused.**  Silently ignoring a filter is deliberately **not**
    one of the options.  ``StorageQuery.full_text`` used to be documented as
    *"ignored by InMemoryStorage and JSONLStorage"*, and on a three-document
    corpus where one matched, both returned **all three** with no exception,
    warning or status (finding F-R07-01).

    That is worse than the empty-result collapse found elsewhere in this
    codebase: an unsupported filter *over*-reports, which looks like success,
    and any downstream ``top_k`` or threshold then operates on the wrong
    candidate set.

    ``EMULATED`` is a first-class state rather than a hidden detail because
    ``InMemoryStorage`` genuinely *can* answer ``full_text`` -- it holds the
    text.  The honest answer is "supported by substring scan, not FTS5
    ranking", and hiding that difference is how F-R07-01 happened.
    """

    SUPPORTED = "supported"
    """Executed natively by the backend."""

    EMULATED = "emulated"
    """Executed with equivalent semantics by a fallback path, declared here."""

    REJECTED = "rejected"
    """Refused; the query did not run."""


@dataclass(frozen=True)
class QueryResult:
    """
    Result container returned by :meth:`StorageBase.query`.

    Parameters
    ----------
    documents : list[CorpusDocument]
        Page of results matching the query.
    total : int
        Total number of matching documents (before ``limit``/``offset``).
    query : StorageQuery
        The query that produced this result (for traceability).
    filter_support : dict[str, FilterSupport], optional
        Per-filter account of how each *requested* filter was handled.  Filters
        the caller did not set do not appear.

    Notes
    -----
    **Developer.**  ``filter_support`` is a required part of the result rather
    than an optional courtesy, so a backend cannot quietly drop a filter it does
    not implement (ADR-R07-002).

    Examples
    --------
    >>> # a caller can assert the filter actually ran
    >>> # result.filter_support["full_text"] is FilterSupport.EMULATED
    """

    documents: list[CorpusDocument]
    total: int
    query: StorageQuery
    filter_support: dict[str, FilterSupport] = field(default_factory=dict)

    @property
    def has_more(self) -> bool:
        """Return ``True`` if there are more pages beyond this one."""
        return self.query.offset + len(self.documents) < self.total

    @property
    def emulated_filters(self) -> list[str]:
        """Names of filters answered by a fallback path rather than natively."""
        return sorted(
            name
            for name, support in self.filter_support.items()
            if support is FilterSupport.EMULATED
        )

    def require_native(self) -> None:
        """Raise if any requested filter was emulated rather than native.

        Raises
        ------
        RuntimeError
            If any filter reports :attr:`FilterSupport.EMULATED`.

        Notes
        -----
        **User.**  Call this when emulation is not acceptable -- for example
        when comparing ranking quality across backends, where a substring scan
        and an FTS5 index are not interchangeable.
        """
        emulated = self.emulated_filters
        if emulated:
            raise RuntimeError(
                f"query filters {emulated} were emulated, not executed "
                f"natively by this backend"
            )


# ===========================================================================
# Abstract base
# ===========================================================================


class StorageBase(abc.ABC):
    """
    Abstract base class for all corpus storage backends.

    All implementations must be safe to construct and use without holding
    any external resource until the first ``save``/``get`` call.

    See Also
    --------
    InMemoryStorage : Dict-backed, testing only.
    JSONLStorage    : Flat JSONL file, zero dependencies.
    SQLiteStorage   : SQLite with FTS5, no external dependencies.
    """

    @abc.abstractmethod
    def save(self, doc: CorpusDocument) -> None:
        """
        Persist a single document.

        Parameters
        ----------
        doc : CorpusDocument
            Document to store. Must be validated before calling.
        """

    @abc.abstractmethod
    def save_batch(self, docs: Sequence[CorpusDocument]) -> None:
        """
        Persist a batch of documents atomically.

        Parameters
        ----------
        docs : sequence of CorpusDocument
            Documents to store. May be empty (no-op).
        """

    @abc.abstractmethod
    def get(self, doc_id: str) -> CorpusDocument | None:
        """
        Retrieve a document by its identifier.

        Parameters
        ----------
        doc_id : str
            The ``CorpusDocument.doc_id`` to look up.

        Returns
        -------
        CorpusDocument or None
            The stored document, or ``None`` if not found.
        """

    @abc.abstractmethod
    def query(self, q: StorageQuery) -> QueryResult:
        """
        Retrieve documents matching the query parameters.

        Parameters
        ----------
        q : StorageQuery
            Query specification.

        Returns
        -------
        QueryResult
        """

    def count(self) -> int:
        """
        Return the total number of stored documents.

        Default implementation uses a ``StorageQuery`` with no filters.
        Override for backends that can compute this more efficiently.

        Returns
        -------
        int
        """
        return self.query(StorageQuery(limit=0, offset=0)).total

    def close(self) -> None:  # noqa: B027 (optional hook; default holds nothing)
        """Release the backend's resources; safe to call more than once.

        The default holds nothing and does nothing. A backend that holds a
        connection or a file (:class:`SQLiteStorage`) overrides it.

        Notes
        -----
        **User.** Prefer ``with SQLiteStorage(path) as store: ...``: the
        connection is closed when the block ends, also on an error. An
        unclosed SQLite connection is reported as a ``ResourceWarning`` by
        Python 3.13 and later when it is garbage-collected (R3-8).
        """

    def __enter__(self) -> Self:
        """Return the store, for ``with``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the store when the ``with`` block ends."""
        self.close()

    def __repr__(self) -> str:  # noqa: D105
        return f"{self.__class__.__name__}()"


# ===========================================================================
# Helper: doc → dict / dict → doc
# ===========================================================================


def _doc_to_dict(doc: CorpusDocument) -> dict[str, Any]:
    """Serialise ``doc`` to a JSON-safe dict (no embedding)."""
    return doc.to_dict(include_embedding=False)


#: A lone surrogate (U+D800 to U+DFFF): a valid ``str`` value that UTF-8
#: cannot encode.
_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _lone_surrogate_path(tree: Any, path: str = "$") -> str | None:
    """
    Return the path of the first string holding a lone surrogate, else ``None``.

    Parameters
    ----------
    tree : object
        A serialised document (dicts, lists and scalars).
    path : str, optional
        Path of ``tree``, written as the export records write it
        (``$.metadata.k``, ``$.tokens[3]``). Default ``"$"``.

    Returns
    -------
    str or None
        The path; a dictionary key holding one is named as ``path`` with
        ``" (a key)"``.

    Notes
    -----
    **Developer note:** The same check as ``export_problem`` makes for the
    JSON, JSON Lines and TOML exports, plus dictionary keys, which a UTF-8
    file or SQLite cannot encode either (finding CX-06).
    """
    if isinstance(tree, str):
        return path if _LONE_SURROGATE.search(tree) else None
    if isinstance(tree, dict):
        for key, value in tree.items():
            if isinstance(key, str) and _LONE_SURROGATE.search(key):
                return f"{path}.{key!a} (a key)"
            found = _lone_surrogate_path(value, f"{path}.{key}")
            if found:
                return found
    elif isinstance(tree, (list, tuple)):
        for index, value in enumerate(tree):
            found = _lone_surrogate_path(value, f"{path}[{index}]")
            if found:
                return found
    return None


def _encodable_dict(doc: CorpusDocument, backend: str) -> dict[str, Any]:
    """
    Serialise ``doc`` for a UTF-8 backend, or refuse it before any write.

    Parameters
    ----------
    doc : CorpusDocument
        The document to store.
    backend : str
        The storage class, named in the error.

    Returns
    -------
    dict
        ``_doc_to_dict(doc)``.

    Raises
    ------
    ValueError
        If a string in the document holds a lone surrogate. The message names
        the document and the path, as an export does; :class:`InMemoryStorage`
        keeps such a document, as the YAML export does.
    """
    data = _doc_to_dict(doc)
    path = _lone_surrogate_path(data)
    if path is not None:
        raise ValueError(
            f"{backend}: document {doc.doc_id!r}: {path} holds a lone"
            f" surrogate, which {backend} cannot encode as UTF-8"
        )
    return data


def _dict_to_doc(data: dict[str, Any]) -> CorpusDocument:
    """Deserialise a dict produced by ``_doc_to_dict``."""
    return CorpusDocument.from_dict(data)


def _matches_query(  # ruff: ignore[too-many-return-statements]
    doc: CorpusDocument,
    q: StorageQuery,
) -> bool:
    """Return ``True`` if ``doc`` satisfies every requested filter.

    Notes
    -----
    **Developer.**  ``full_text`` is applied here as a case-insensitive
    substring scan over the document text.  It is *emulation*, not FTS5: there
    is no stemming, no tokenisation and no relevance ranking.  Backends using
    this matcher must therefore report ``full_text`` as
    :attr:`FilterSupport.EMULATED`, never ``SUPPORTED`` (finding F-R07-01).
    """
    if q.input_path and doc.input_path != q.input_path:
        return False
    if q.source_type and doc.source_type.value != q.source_type:
        return False
    if q.language and doc.language != q.language:
        return False
    if q.section_type and doc.section_type.value != q.section_type:
        return False
    if q.collection_id and doc.collection_id != q.collection_id:
        return False
    if q.parent_doc_id and doc.parent_doc_id != q.parent_doc_id:
        return False
    if q.full_text:
        text = getattr(doc, "text", "") or ""
        if q.full_text.lower() not in text.lower():
            return False
    return True


#: Filters handled natively by the attribute matcher above.
_NATIVE_ATTRIBUTE_FILTERS = (
    "input_path",
    "parent_doc_id",
    "source_type",
    "language",
    "section_type",
    "collection_id",
)


def _filter_support(
    q: StorageQuery, *, full_text: FilterSupport
) -> dict[str, FilterSupport]:
    """Report how each *requested* filter was handled.

    Parameters
    ----------
    q : StorageQuery
        The query, inspected for which filters the caller actually set.
    full_text : FilterSupport
        How this backend handled ``full_text``.

    Returns
    -------
    dict of str to FilterSupport
        One entry per requested filter.  Unset filters are omitted, so a caller
        can distinguish "not asked for" from "asked for and emulated".
    """
    support = {
        name: FilterSupport.SUPPORTED
        for name in _NATIVE_ATTRIBUTE_FILTERS
        if getattr(q, name)
    }
    if q.full_text:
        support["full_text"] = full_text
    return support


# ===========================================================================
# InMemoryStorage
# ===========================================================================


class InMemoryStorage(StorageBase):
    """
    Thread-safe in-memory dict store.

    Stores documents as :class:`~scikitplot.corpus._schema.CorpusDocument`
    objects directly in a ``dict`` keyed by ``doc_id``. Insertion order is
    preserved (Python 3.7+ dict guarantee).

    .. warning::
       This backend is intended for testing and prototyping only. Data is
       lost when the process exits.

    Parameters
    ----------
    None

    Examples
    --------
    >>> store = InMemoryStorage()
    >>> store.save(doc)
    >>> store.count()
    1
    >>> store.get(doc.doc_id).text == doc.text
    True
    """

    def __init__(self) -> None:
        self._store: dict[str, CorpusDocument] = {}
        self._lock: threading.Lock = threading.Lock()

    def save(self, doc: CorpusDocument) -> None:  # noqa: D417
        """
        Store ``doc`` by ``doc_id``. Overwrites if already present.

        Parameters
        ----------
        doc : CorpusDocument
        """
        if not hasattr(doc, "doc_id"):
            raise TypeError(
                "InMemoryStorage.save: object must have attribute 'doc_id', "
                f"got {type(doc).__name__}."
            )
        with self._lock:
            self._store[doc.doc_id] = doc

    def save_batch(self, docs: Sequence[CorpusDocument]) -> None:  # noqa: D417
        """
        Store a batch of documents atomically (single lock acquisition).

        Parameters
        ----------
        docs : sequence of CorpusDocument
        """
        if not docs:
            return
        with self._lock:
            for doc in docs:
                self._store[doc.doc_id] = doc

    def get(self, doc_id: str) -> CorpusDocument | None:  # noqa: D417
        """
        Return the document with the given ``doc_id``, or ``None``.

        Parameters
        ----------
        doc_id : str
        """
        with self._lock:
            return self._store.get(doc_id)

    def query(self, q: StorageQuery) -> QueryResult:  # noqa: D417
        """
        Filter documents by the query parameters.

        Full-text search (``q.full_text``) is **emulated** by a case-insensitive
        substring scan and reported as :attr:`FilterSupport.EMULATED` -- there
        is no stemming, tokenisation or relevance ranking.  It is never
        silently ignored (finding F-R07-01).

        Parameters
        ----------
        q : StorageQuery

        Returns
        -------
        QueryResult
        """
        with self._lock:
            docs = list(self._store.values())

        matching = [d for d in docs if _matches_query(d, q)]
        total = len(matching)
        page = matching[q.offset : q.offset + q.limit] if q.limit > 0 else []
        return QueryResult(
            documents=page,
            total=total,
            query=q,
            filter_support=_filter_support(q, full_text=FilterSupport.EMULATED),
        )

    def count(self) -> int:
        """Return total stored document count in O(1)."""
        with self._lock:
            return len(self._store)

    def clear(self) -> None:
        """Remove all documents from the store."""
        with self._lock:
            self._store.clear()

    def __repr__(self) -> str:  # noqa: D105
        return f"InMemoryStorage(n_docs={len(self._store)})"


# ===========================================================================
# JSONLStorage
# ===========================================================================


class JSONLStorage(StorageBase):
    """
    Append-friendly JSONL (newline-delimited JSON) flat-file store.

    Documents are written one JSON object per line. On construction the
    file is read into an in-memory index keyed by ``doc_id`` for O(1)
    ``get`` performance. Writes append to the file and update the index.

    .. warning::
       ``save_batch`` writes all documents atomically to a temporary file
       then renames it over the original. This reorders existing documents
       on disk (puts new documents at the end). Concurrent writers would
       corrupt the file; use one writer at a time.

    Parameters
    ----------
    path : pathlib.Path or str
        Path to the ``.jsonl`` file. Created if absent.

    Examples
    --------
    >>> store = JSONLStorage(Path("corpus.jsonl"))
    >>> store.save(doc)
    >>> store.count()
    1
    """

    def __init__(self, path: pathlib.Path | str) -> None:
        self._path = pathlib.Path(path)
        self._lock: threading.Lock = threading.Lock()
        self._index: dict[str, dict[str, Any]] = {}
        self._load()

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Read the JSONL file into the in-memory index."""
        if not self._path.exists():
            return
        n = 0
        errors = 0
        with self._path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()  # noqa: PLW2901
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    # R2-3: a row of another schema generation makes the
                    # whole file unreadable; refuse at open (IncompatibleSchemaError
                    # is not caught below), never skip it as malformed.
                    CorpusDocument._check_schema_version(
                        data, f"JSONLStorage {self._path.as_posix()} line {lineno}"
                    )
                    self._index[data["doc_id"]] = data
                    n += 1
                except (json.JSONDecodeError, KeyError) as exc:
                    logger.warning(
                        "JSONLStorage: skipping malformed line %d in %s: %s.",
                        lineno,
                        self._path,
                        exc,
                    )
                    errors += 1
        logger.info(
            "JSONLStorage: loaded %d documents from %s (%d errors).",
            n,
            self._path,
            errors,
        )

    def _rewrite(self, index: dict[str, Any] | None = None) -> None:
        """Atomically rewrite the JSONL file from ``index`` (default: current).

        Passing an explicit ``index`` enables copy-on-write saves: the caller
        writes the *next* generation to disk and only commits it to
        ``self._index`` after the atomic replace succeeds (CORPUS-STO-002).
        """
        source = self._index if index is None else index

        def _write(tmp: pathlib.Path) -> None:
            with tmp.open("w", encoding="utf-8") as fh:
                for data in source.values():
                    fh.write(json.dumps(data, ensure_ascii=False))
                    fh.write("\n")

        atomic_write_path(self._path, _write, suffix=".jsonl")

    # ------------------------------------------------------------------
    # StorageBase contract
    # ------------------------------------------------------------------

    def save(self, doc: CorpusDocument) -> None:  # noqa: D417
        """
        Append or update a document.

        If the ``doc_id`` already exists, the file is rewritten (update
        semantics). If new, the doc is appended (O(1) write).

        Parameters
        ----------
        doc : CorpusDocument
        """
        data = _encodable_dict(doc, "JSONLStorage")
        with self._lock:
            if doc.doc_id in self._index:
                # Update rewrites the whole file. Copy-on-write: build the next
                # generation, publish it atomically, and only then swap it in.
                # A failed write leaves both memory and disk at the previous
                # generation (CORPUS-STO-002) — no memory-ahead-of-disk.
                new_index = dict(self._index)
                new_index[doc.doc_id] = data
                self._rewrite(new_index)
                self._index = new_index
            else:
                # Append fast-path (O(1)): write + fsync to disk FIRST, update
                # memory only after. On failure the doc never enters memory, so
                # a query can never return a document that is not durable. A
                # partial trailing line is tolerated by ``_load`` on reload.
                self._path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(data, ensure_ascii=False) + "\n"
                with self._path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
                    fh.flush()
                    os.fsync(fh.fileno())
                self._index[doc.doc_id] = data

    def save_batch(self, docs: Sequence[CorpusDocument]) -> None:  # noqa: D417
        """
        Save a batch, rewriting the file atomically once.

        Parameters
        ----------
        docs : sequence of CorpusDocument
        """
        if not docs:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            # Copy-on-write: serialize into the next generation, publish it
            # atomically, and commit to memory only on success. A failed write
            # (or an unserializable doc) leaves memory and disk unchanged
            # (CORPUS-STO-002).
            new_index = dict(self._index)
            for doc in docs:
                new_index[doc.doc_id] = _encodable_dict(doc, "JSONLStorage")
            self._rewrite(new_index)
            self._index = new_index

    def get(self, doc_id: str) -> CorpusDocument | None:  # noqa: D417
        """
        Retrieve a document by ``doc_id``.

        Parameters
        ----------
        doc_id : str
        """
        with self._lock:
            data = self._index.get(doc_id)
        if data is None:
            return None
        return _dict_to_doc(data)

    def query(self, q: StorageQuery) -> QueryResult:  # noqa: D417
        """
        Filter documents by query parameters.

        Full-text search is not supported and is ignored.

        Parameters
        ----------
        q : StorageQuery
        """
        with self._lock:
            all_dicts = list(self._index.values())

        matching: list[CorpusDocument] = []
        for data in all_dicts:
            try:
                doc = _dict_to_doc(data)
                if _matches_query(doc, q):
                    matching.append(doc)
            except IncompatibleSchemaError:  # ruff: ignore[try-except-in-loop]
                raise
            except Exception as exc:  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
                logger.warning(
                    "JSONLStorage.query: skipping malformed record %r: %s.",
                    data.get("doc_id", "?"),
                    exc,
                )

        total = len(matching)
        page = matching[q.offset : q.offset + q.limit] if q.limit > 0 else []
        return QueryResult(
            documents=page,
            total=total,
            query=q,
            filter_support=_filter_support(q, full_text=FilterSupport.EMULATED),
        )

    def count(self) -> int:
        """Return total stored document count in O(1)."""
        with self._lock:
            return len(self._index)

    def __repr__(self) -> str:  # noqa: D105
        return f"JSONLStorage(path={self._path!r}, n_docs={len(self._index)})"


# ===========================================================================
# SQLiteStorage
# ===========================================================================

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS corpus_documents (
    doc_id          TEXT PRIMARY KEY,
    input_path     TEXT NOT NULL,
    source_type     TEXT,
    section_type    TEXT,
    language        TEXT,
    collection_id   TEXT,
    chunk_index     INTEGER,
    char_start      INTEGER,
    char_end        INTEGER,
    json_data       TEXT NOT NULL
);
"""


def _sqlite_has_fts5() -> bool:
    """Return whether this SQLite build provides the FTS5 extension.

    Notes
    -----
    **Developer.**  FTS5 is a *compile-time* SQLite option, not a guarantee
    (unknown U-10).  A build without it cannot create ``corpus_fts``, so
    ``full_text`` cannot be served natively -- and reporting ``SUPPORTED``
    unconditionally would be exactly the unverified capability claim this
    codebase has been correcting.  The probe is cheap and cached by the caller.
    """
    try:
        conn = sqlite3.connect(":memory:")
    except Exception:  # ruff: ignore[blind-except]  # pragma: no cover - defensive
        return False
    try:
        conn.execute("CREATE VIRTUAL TABLE _probe USING fts5(x);")
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


_CREATE_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts
USING fts5(doc_id UNINDEXED, text);
"""

_CREATE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_input_path ON corpus_documents(input_path);",
    "CREATE INDEX IF NOT EXISTS idx_source_type ON corpus_documents(source_type);",
    "CREATE INDEX IF NOT EXISTS idx_language    ON corpus_documents(language);",
    "CREATE INDEX IF NOT EXISTS idx_collection  ON corpus_documents(collection_id);",
]


_UPSERT_DOC_SQL = """
INSERT OR REPLACE INTO corpus_documents
    (doc_id, input_path, source_type, section_type,
     language, collection_id, chunk_index, char_start,
     char_end, json_data)
VALUES
    (:doc_id, :input_path, :source_type, :section_type,
     :language, :collection_id, :chunk_index, :char_start,
     :char_end, :json_data)
"""

_DELETE_FTS_SQL = "DELETE FROM corpus_fts WHERE doc_id = ?;"
_INSERT_FTS_SQL = "INSERT INTO corpus_fts(doc_id, text) VALUES (?, ?);"

# FTS5 virtual tables do not enforce uniqueness for ``UNINDEXED`` columns, so
# legacy ``INSERT OR REPLACE`` writes may have left several rows for one doc_id.
# Keep only the newest row when opening an existing store.
_DEDUP_FTS_SQL = """
DELETE FROM corpus_fts
WHERE rowid NOT IN (
    SELECT MAX(rowid)
    FROM corpus_fts
    GROUP BY doc_id
);
"""


#: What no FTS5 query can carry: SQLite ends a string at a NUL, and a lone
#: surrogate is not a character, so it cannot be encoded for SQLite at all.
#: Every other code point can stand inside an FTS5 string (all were checked).
#: Neither is a token character, so each becomes a separating space.
_FTS5_UNREPRESENTABLE = re.compile(r"[\x00\ud800-\udfff]")


def _fts5_phrase(text: str) -> str:
    r"""
    Return ``text`` as one FTS5 phrase string, safe to pass to ``MATCH``.

    Parameters
    ----------
    text : str
        Free text as a person or an agent typed it.

    Returns
    -------
    str
        ``text`` in double quotes, inner quotes doubled — the FTS5 string
        literal. FTS5 tokenises it with the table's tokenizer, so it matches
        the same token sequence anywhere in a document. A NUL character or a
        lone surrogate becomes a space.

    Notes
    -----
    **Developer.**  ``StorageQuery.full_text`` is documented as a search
    *string*, and the emulating backends treat it as a substring; passing it to
    ``MATCH`` verbatim made it an FTS5 *expression*, where ``:`` names a column,
    ``-`` and ``NOT`` are operators and ``(``, ``+``, ``?`` are syntax errors.
    ``roc_auc_score()``, ``C++``, ``random-state`` and every pasted error
    message failed (finding CX-01). A quoted phrase can never be a syntax
    error, and a phrase with no token characters simply matches nothing.

    A quoted phrase still could not carry a NUL or a lone surrogate (U+D800
    to U+DFFF), and a JSON request can hold either (finding CX-05). A NUL made
    SQLite raise ``OperationalError: unterminated string``; a lone surrogate
    raised ``UnicodeEncodeError`` before SQLite saw the query, which CPython
    3.11 and newer report as the connection's previous error when an earlier
    statement failed. Every other code point can stand inside an FTS5 string
    (all 1,114,112 were checked). Neither is a token character, and FTS5
    already splits stored text at a NUL, so each becomes a space.

    Examples
    --------
    >>> _fts5_phrase('a "b" c')
    '"a ""b"" c"'
    >>> _fts5_phrase("a\x00b")
    '"a b"'
    """
    return '"' + _FTS5_UNREPRESENTABLE.sub(" ", text).replace('"', '""') + '"'


#: What FTS5's default ``unicode61`` tokenizer keeps as token characters:
#: letters and digits. Everything else — ``_``, ``.``, ``:``, ``(`` — separates.
_FTS5_TOKEN = re.compile(r"[^\W_]+")


def _fts5_any(text: str) -> str | None:
    r"""
    Return an FTS5 expression matching any word of ``text``, ranked by BM25.

    Parameters
    ----------
    text : str
        Free text.

    Returns
    -------
    str or None
        Terms joined by ``OR``, each a quoted phrase: every whitespace-separated
        word, and — for a compound word such as ``sklearn.metrics:auc`` — each
        of its parts. A document need not contain every term; one containing
        more, rarer terms scores higher, and one containing a compound in its
        exact order also matches its phrase, so it outranks one holding the
        parts elsewhere. A NUL character or a lone surrogate separates words
        like whitespace (finding CX-05). ``None`` when ``text`` has no word.

    Examples
    --------
    >>> _fts5_any("what is roc_auc_score()")
    '"what" OR "is" OR "roc_auc_score()" OR "roc" OR "auc" OR "score"'
    >>> _fts5_any("roc\x00auc")
    '"roc" OR "auc"'
    >>> _fts5_any("   ") is None
    True
    """
    terms: list[str] = []
    seen: set[str] = set()
    for word in _FTS5_UNREPRESENTABLE.sub(" ", text).split():
        parts = _FTS5_TOKEN.findall(word)
        for term in ([word] if parts != [word] else []) + parts:
            key = term.casefold()
            if key not in seen:
                seen.add(key)
                terms.append(_fts5_phrase(term))
    return " OR ".join(terms) if terms else None


class SQLiteStorage(StorageBase):
    r"""
    SQLite-backed corpus store with FTS5 full-text search.

    Uses stdlib ``sqlite3`` — no external dependencies. Full-text search
    is available via FTS5 (``StorageQuery.full_text``).

    The database uses WAL (Write-Ahead Logging) mode for better concurrent
    read throughput. A single connection is held per ``SQLiteStorage``
    instance; use separate instances for multiple threads if needed.

    Parameters
    ----------
    db_path : pathlib.Path or str
        Path to the SQLite database file. Created if absent.
        Pass ``\":memory:\"`` for a purely in-memory database.

    Examples
    --------
    >>> with SQLiteStorage(":memory:") as store:
    ...     store.count()
    0
    """

    def __init__(self, db_path: pathlib.Path | str = ":memory:") -> None:
        self._db_path: str = str(db_path) if str(db_path) != ":memory:" else ":memory:"
        if self._db_path != ":memory:":
            pathlib.Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock: threading.Lock = threading.Lock()
        self._conn: sqlite3.Connection = self._connect()
        try:
            self._init_schema()
            self._refuse_other_generation()
        except BaseException:
            self._conn.close()
            raise

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        """Open and configure the SQLite connection."""
        conn = sqlite3.connect(
            self._db_path,
            check_same_thread=False,
            isolation_level=None,  # autocommit; we manage transactions explicitly
        )
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        except BaseException:
            # A file that is not a database fails here (R3-8): close the
            # connection instead of leaving it to the garbage collector.
            conn.close()
            raise
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create tables and indexes if they don't exist.

        Notes
        -----
        **Developer.**  FTS5 availability is probed and recorded rather than
        assumed, so ``query()`` can report ``full_text`` support truthfully on a
        SQLite build compiled without the extension (unknown U-10).
        """
        #: Whether this SQLite build provides FTS5 (compile-time option).
        self._has_fts5 = _sqlite_has_fts5()
        with self._lock, self._conn:
            self._conn.execute(_CREATE_TABLE_SQL)
            if self._has_fts5:
                self._conn.execute(_CREATE_FTS_SQL)
                self._conn.execute(_DEDUP_FTS_SQL)
            for idx_sql in _CREATE_INDEXES_SQL:
                self._conn.execute(idx_sql)

    def _refuse_other_generation(self) -> None:
        """Refuse, at open, a store whose rows another schema generation wrote.

        Raises
        ------
        IncompatibleSchemaError
            If the first stored row declares no ``schema_version`` or another
            MAJOR generation (R2-3: 3.0 widened every id to 64 hex characters).

        Notes
        -----
        **Developer.**  One row is read so that opening stays O(1); a builder
        writes a store with one generation. Every read path re-raises the same
        error for any row it decodes, so a mixed store cannot be read as a
        partial or empty one either.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT json_data FROM corpus_documents LIMIT 1"
            ).fetchone()
        if row is None:
            return
        try:
            data = json.loads(row["json_data"])
        except json.JSONDecodeError:
            return  # a malformed row is reported by the read that meets it
        if isinstance(data, dict):
            CorpusDocument._check_schema_version(data, f"SQLiteStorage {self._db_path}")

    def _doc_to_row(self, doc: CorpusDocument) -> dict[str, Any]:
        """Convert doc to a sqlite row dict."""
        return {
            "doc_id": doc.doc_id,
            "input_path": doc.input_path,
            "source_type": doc.source_type.value,
            "section_type": doc.section_type.value,
            "language": doc.language,
            "collection_id": doc.collection_id,
            "chunk_index": doc.chunk_index,
            "char_start": doc.char_start,
            "char_end": doc.char_end,
            "json_data": json.dumps(
                _encodable_dict(doc, "SQLiteStorage"), ensure_ascii=False
            ),
        }

    def _row_to_doc(self, row: sqlite3.Row) -> CorpusDocument:
        """Deserialise a sqlite row back to a CorpusDocument."""
        return _dict_to_doc(json.loads(row["json_data"]))

    def _upsert(self, doc: CorpusDocument, cursor: sqlite3.Cursor) -> None:
        """INSERT OR REPLACE a single document row (documents + FTS)."""
        cursor.execute(_UPSERT_DOC_SQL, self._doc_to_row(doc))
        cursor.execute(_DELETE_FTS_SQL, (doc.doc_id,))
        cursor.execute(_INSERT_FTS_SQL, (doc.doc_id, doc.text))

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Explicit all-or-nothing transaction over the autocommit connection.

        The connection uses ``isolation_level=None`` (autocommit), so a plain
        ``with self._conn:`` block does NOT open a transaction — each statement
        commits immediately. This issues ``BEGIN IMMEDIATE`` up front (reserving
        the write lock so the batch cannot be interleaved), commits on success,
        and rolls back on any exception. A batch is therefore truly atomic and
        the ``corpus_documents`` / ``corpus_fts`` tables never diverge
        (CORPUS-STO-001).
        """
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    # ------------------------------------------------------------------
    # StorageBase contract
    # ------------------------------------------------------------------

    def save(self, doc: CorpusDocument) -> None:  # noqa: D417
        """
        Persist a single document (upsert by ``doc_id``).

        Parameters
        ----------
        doc : CorpusDocument
        """
        # Serialize BEFORE mutating so a bad doc raises before any write.
        row = self._doc_to_row(doc)
        with self._lock, self._transaction() as conn:
            conn.execute(_UPSERT_DOC_SQL, row)
            conn.execute(_DELETE_FTS_SQL, (doc.doc_id,))
            conn.execute(_INSERT_FTS_SQL, (doc.doc_id, doc.text))

    def save_batch(self, docs: Sequence[CorpusDocument]) -> None:  # noqa: D417
        """
        Persist a batch of documents atomically (all-or-nothing).

        All rows are serialized and validated before any write; the documents
        and FTS rows are then committed inside one explicit transaction, so a
        failure at any point leaves the database exactly as before the batch
        (CORPUS-STO-001). If a ``doc_id`` occurs more than once, the final
        occurrence wins consistently in both tables.

        Parameters
        ----------
        docs : sequence of CorpusDocument
        """
        if not docs:
            return

        # Match the primary-table upsert contract when a batch contains the same
        # doc_id more than once: the last document wins in both the documents and
        # FTS tables. Without this normalization, all duplicate FTS rows would be
        # inserted even though ``corpus_documents`` retains only the final row.
        latest_by_id: dict[str, CorpusDocument] = {}
        for doc in docs:
            latest_by_id[doc.doc_id] = doc
        unique_docs = list(latest_by_id.values())

        # 1. Serialize/validate every final row up front. An unserializable doc
        #    raises here, before the transaction opens, so nothing is persisted.
        doc_rows = [self._doc_to_row(doc) for doc in unique_docs]
        fts_rows = [(doc.doc_id, doc.text) for doc in unique_docs]
        fts_ids = [(doc.doc_id,) for doc in unique_docs]

        # 2. One real transaction covering documents + FTS together.
        with self._lock, self._transaction() as conn:
            conn.executemany(_UPSERT_DOC_SQL, doc_rows)
            conn.executemany(_DELETE_FTS_SQL, fts_ids)
            conn.executemany(_INSERT_FTS_SQL, fts_rows)
        logger.info("SQLiteStorage: saved %d documents.", len(unique_docs))

    def get(self, doc_id: str) -> CorpusDocument | None:  # noqa: D417
        """
        Retrieve a document by ``doc_id``.

        Parameters
        ----------
        doc_id : str
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT json_data FROM corpus_documents WHERE doc_id = ?;",
                (doc_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return _dict_to_doc(json.loads(row["json_data"]))

    def search_text(
        self,
        text: str,
        limit: int = 10,
        *,
        collection_id: str | None = None,
    ) -> list[tuple[CorpusDocument, float]]:
        """
        Rank documents against free text with BM25, best first.

        Parameters
        ----------
        text : str
            Free text: a question, an identifier, an error message. Never
            interpreted as FTS5 syntax. A NUL character or a lone surrogate,
            which no FTS5 query can carry, separates words like a space.
        limit : int, optional
            Most results to return; must be a positive integer. Default ``10``.
        collection_id : str or None, optional
            Restrict to one collection. Default: ``None``.

        Returns
        -------
        list of (CorpusDocument, float)
            Each document with its BM25 score, higher meaning more relevant.
            Empty when ``text`` has no word or nothing matches.

        Raises
        ------
        TypeError
            If ``text`` is not a string or ``limit`` is not an integer.
        ValueError
            If ``limit`` is below one.
        RuntimeError
            If this SQLite build has no FTS5, so no BM25 ranking exists.

        Notes
        -----
        **User.**  Unlike ``StorageQuery.full_text`` — a filter that asks for
        the whole string — this is ranked retrieval: a document containing
        some of the words is returned, ordered by how strongly it matches.
        That is what a lexical leg of hybrid search needs; ``what is
        roc_auc_score()`` finds the document about ``roc_auc_score``.

        **Developer.**  Built from :func:`_fts5_any`, so it is never an FTS5
        syntax error (finding CX-01). The score is ``-bm25(corpus_fts)``:
        SQLite reports stronger matches as more negative, and a leg that feeds
        fusion or a reader should see "higher is better".
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError(f"limit must be an int, got {type(limit).__name__}")
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if not self._has_fts5:
            raise RuntimeError(
                "this SQLite build has no FTS5, so BM25 search is unavailable; "
                "use a Python whose sqlite3 is compiled with FTS5"
            )
        expression = _fts5_any(text)
        if expression is None:
            return []
        sql = (
            "SELECT docs.json_data, bm25(corpus_fts) AS rank "
            "FROM corpus_documents AS docs "
            "JOIN corpus_fts ON corpus_fts.doc_id = docs.doc_id "
            "WHERE corpus_fts MATCH ?"
            + (" AND docs.collection_id = ?" if collection_id else "")
            + " ORDER BY rank, docs.rowid LIMIT ?;"
        )
        params: list[Any] = [expression]
        if collection_id:
            params.append(collection_id)
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        ranked: list[tuple[CorpusDocument, float]] = []
        for row in rows:
            try:
                document = _dict_to_doc(json.loads(row["json_data"]))
            except IncompatibleSchemaError:
                raise
            except Exception as exc:  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
                logger.warning(
                    "SQLiteStorage.search_text: skipping malformed row: %s.", exc
                )
                continue
            ranked.append((document, -float(row["rank"])))
        return ranked

    def query(self, q: StorageQuery) -> QueryResult:  # noqa: D417
        """
        Query documents with optional full-text search (FTS5).

        Parameters
        ----------
        q : StorageQuery
        """
        conditions: list[str] = []
        params: list[Any] = []
        from_sql = "corpus_documents AS docs"
        order_sql = "docs.rowid"

        if q.full_text:
            # Join the FTS table so the result can be ordered by its native
            # BM25 rank. SQLite FTS5 returns lower values for stronger matches.
            from_sql += " JOIN corpus_fts ON corpus_fts.doc_id = docs.doc_id"
            conditions.append("corpus_fts MATCH ?")
            params.append(
                _fts5_phrase(q.full_text)
            )  # a string, not an expression (CX-01)
            order_sql = "bm25(corpus_fts), docs.rowid"
        if q.input_path:
            conditions.append("docs.input_path = ?")
            params.append(q.input_path)
        if q.source_type:
            conditions.append("docs.source_type = ?")
            params.append(q.source_type)
        if q.language:
            conditions.append("docs.language = ?")
            params.append(q.language)
        if q.section_type:
            conditions.append("docs.section_type = ?")
            params.append(q.section_type)
        if q.collection_id:
            conditions.append("docs.collection_id = ?")
            params.append(q.collection_id)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        count_sql = f"SELECT COUNT(*) FROM {from_sql} {where};"  # noqa: S608
        select_sql = (
            f"SELECT docs.json_data FROM {from_sql} {where} "  # noqa: S608
            f"ORDER BY {order_sql} LIMIT ? OFFSET ?;"
        )

        with self._lock:
            total = self._conn.execute(count_sql, params).fetchone()[0]
            if q.limit > 0:
                rows = self._conn.execute(
                    select_sql, [*params, q.limit, q.offset]
                ).fetchall()
            else:
                rows = []

        docs: list[CorpusDocument] = []
        for row in rows:
            try:
                docs.append(_dict_to_doc(json.loads(row["json_data"])))
            except IncompatibleSchemaError:  # ruff: ignore[try-except-in-loop]
                raise
            except Exception as exc:  # noqa: BLE001  # ruff: ignore[try-except-in-loop]
                logger.warning("SQLiteStorage.query: skipping malformed row: %s.", exc)

        return QueryResult(
            documents=docs,
            total=total,
            query=q,
            # FTS5 is a compile-time option (U-10); report what this build
            # actually provides rather than assuming it.
            filter_support=_filter_support(
                q,
                full_text=(
                    FilterSupport.SUPPORTED
                    if self._has_fts5
                    else FilterSupport.EMULATED
                ),
            ),
        )

    def count(self) -> int:
        """Return total stored document count via fast SQL COUNT."""
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM corpus_documents;"
            ).fetchone()[0]

    def close(self) -> None:
        """Close the database connection; safe to call more than once.

        Notes
        -----
        **Developer.** ``sqlite3.Connection.close`` is itself idempotent; any
        call that needs the connection afterwards raises
        ``sqlite3.ProgrammingError`` ("Cannot operate on a closed database").
        """
        with self._lock:
            self._conn.close()

    def __repr__(self) -> str:  # noqa: D105
        return f"SQLiteStorage(db_path={self._db_path!r})"
