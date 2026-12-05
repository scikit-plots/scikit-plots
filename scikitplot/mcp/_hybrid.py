# scikitplot/mcp/_hybrid.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Hybrid retrieval for :mod:`scikitplot.mcp`.

Combines several :class:`~scikitplot.mcp._core.DocsRetriever` legs into one,
fusing their ranked lists with **Reciprocal Rank Fusion (RRF)**. The three
intended legs, each already a plain ``DocsRetriever``:

* **Dense** — :class:`~scikitplot.mcp._corpus_annoy.CorpusAnnoyRetriever`
  (embeddings via ``scikitplot.corpus`` + ANN via ``scikitplot.annoy``); good at
  paraphrase / synonymy.
* **Sparse / lexical (BM25)** — :class:`Bm25Retriever` over
  ``scikitplot.corpus.SQLiteStorage`` FTS5, whose default ranking *is* BM25; good
  at exact terms, API names, error strings.
* **Graph** *(optional, designed)* — a retriever that expands seed hits along the
  documentation graph (cross-references, ``see also`` links, section hierarchy)
  and re-ranks; captures relationships neither dense nor lexical see. Its exact
  wiring depends on the relationship metadata the corpus exposes, so it is
  specified but not bound here (see ``DESIGN.md`` §Hybrid).

Why RRF:

Dense scores (cosine) and BM25 scores are not comparable, and min/max
normalisation is brittle. RRF ignores raw scores and fuses by *rank*:
``score(d) = Σ_legs weight_leg / (rrf_k + rank_leg(d))``. It is parameter-light
(``rrf_k≈60``), robust to one leg being miscalibrated, and a documented standard
for hybrid search. A document found by several legs is naturally boosted.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import sys

    if sys.version_info >= (3, 11):
        from typing import Self
    else:
        try:
            from typing_extensions import Self
        except ImportError:
            Self = object

from ._core import DocsRetriever, RetrievedChunk, _coerce_finite_score
from ._fusion import FusionPolicy
from ._outcome import (
    DEGRADED,
    EMPTY,
    FAILED,
    SUCCESS,
    LegRecord,
    RetrievalOutcome,
    status_of,
)

__all__ = [
    "DEFAULT_RRF_K",
    "Bm25Retriever",
    "HybridRetriever",
    "reciprocal_rank_fusion",
]

#: Standard RRF constant; dampens the contribution of lower ranks.
DEFAULT_RRF_K: int = 60

_MAX_RETRIEVAL_K: int = 50
#: Evidence-path label reported in :class:`~scikitplot.mcp._outcome.LegRecord`.
_LEXICAL_LEG = "lexical"
#: Cap on how many per-hit mapping errors are joined into one leg explanation.
_MAX_LEG_ERRORS = 3
logger = logging.getLogger(__name__)


def _chunk_key(chunk: RetrievedChunk) -> str:
    """Stable identity for dedup/fusion: doc_id, else (uri + text prefix).

    ``doc_id`` is read as text, as :class:`Bm25Retriever` stores it, so a leg
    whose chunks carry an ``int`` id still fuses (R2-1 review M1).
    """
    if chunk.doc_id:
        return str(chunk.doc_id)
    return (chunk.source_uri or "") + "::" + (chunk.text or "")[:128]


def _deduplicate(items: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    output: list[RetrievedChunk] = []
    for item in items:
        if not isinstance(item, RetrievedChunk):
            continue
        key = _chunk_key(item)
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def reciprocal_rank_fusion(
    ranked_lists: Sequence[tuple[float, Sequence[Any]]],
    *,
    k: int = DEFAULT_RRF_K,
    key: Callable[[Any], str] = _chunk_key,
) -> dict[str, float]:
    """
    Fuse weighted ranked lists into a single ``key -> score`` map.

    Parameters
    ----------
    ranked_lists : sequence of (weight, items)
        Each leg's weight and its best-first ranked items.
    k : int, optional
        RRF constant, an ``int`` of at least 1 (default :data:`DEFAULT_RRF_K`).
    key : callable, optional
        Maps an item to its fusion identity, a non-empty ``str`` (default
        :func:`_chunk_key`).

    Returns
    -------
    dict
        ``identity -> fused score`` (higher is better), in fused order:
        descending score, ties by ascending identity.

    Raises
    ------
    TypeError
        If ``k`` or a weight has the wrong type, or ``key`` returns a non-str.
    ValueError
        If ``k < 1``, a weight is negative or not finite, or an identity is
        empty.

    Notes
    -----
    R2-1: a thin adapter over :class:`FusionPolicy`, the rule shared byte for
    byte with ``scikitplot.corpus``. Each leg is named by its position, so legs
    of equal weight stay distinct. The per-leg contributions the contract
    returns are not carried: an MCP result is a :class:`RetrievedChunk`, which
    has no field for them.
    """
    legs = list(ranked_lists)
    policy = FusionPolicy(
        k=k,
        weights={str(i): weight for i, (weight, _items) in enumerate(legs)},
        default_weight=0.0,
    )
    fused = policy.fuse(
        (str(i), [key(item) for item in items or ()])
        for i, (_weight, items) in enumerate(legs)
    )
    return {item.key: item.score for item in fused}


def _metadata_richness(chunk: RetrievedChunk) -> tuple[int, int, int, int]:
    return (
        int(bool(chunk.source_uri)),
        len(chunk.title or "") + len(chunk.anchor or ""),
        len(chunk.text or ""),
        len(chunk.extra or {}),
    )


class HybridRetriever(DocsRetriever):
    """
    Fuse several retrievers into one via Reciprocal Rank Fusion.

    Parameters
    ----------
    retrievers : sequence of DocsRetriever
        The legs to fuse (e.g. dense, BM25, graph).
    weights : sequence of float, optional
        Per-leg weight (default all ``1.0``). Length must match ``retrievers``.
    rrf_k : int, optional
        RRF constant (default :data:`DEFAULT_RRF_K`).
    fanout : int, optional
        Over-fetch factor: each leg is asked for ``fanout * k`` candidates so
        fusion has depth to work with (default ``4``).
    strict : bool, optional
        False.

    Notes
    -----
    Resilient: a leg that raises is skipped, not fatal — one broken backend must
    not take down retrieval. Read-only; results are sanitised downstream by
    :func:`~scikitplot.mcp._core.build_search_docs_result`.

    **User.** :meth:`close` (or ``with``) closes every leg that has a
    ``close`` (a :class:`Bm25Retriever` built on a SQLite store, R3-8).
    """

    def close(self) -> None:
        """Close every leg that has a ``close``; safe to call more than once.

        Notes
        -----
        **Developer.** Every leg is closed even when one raises; the first
        error is then re-raised.
        """
        first: BaseException | None = None
        for leg in self._retrievers:
            close = getattr(leg, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except BaseException as exc:  # noqa: BLE001 (re-raised below)
                first = first or exc
        if first is not None:
            raise first

    def __enter__(self) -> Self:
        """Return the retriever, for ``with``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the legs when the ``with`` block ends."""
        self.close()

    def __init__(
        self,
        retrievers: Sequence[DocsRetriever],
        *,
        weights: Sequence[float] | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        fanout: int = 4,
        strict: bool = False,
    ) -> None:
        self._retrievers = list(retrievers)
        if not self._retrievers:
            raise ValueError("at least one retriever is required")

        if weights is None:
            weights = [1.0] * len(self._retrievers)
        if len(weights) != len(self._retrievers):
            raise ValueError("weights length must match retrievers length")

        # R2-1: the fusion contract validates the weights and rrf_k, so the
        # retriever and reciprocal_rank_fusion refuse the same inputs.
        try:
            FusionPolicy(k=rrf_k)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"rrf_k: {exc}") from None
        try:
            policy = FusionPolicy(
                k=rrf_k,
                weights={str(i): weight for i, weight in enumerate(weights)},
                default_weight=0.0,
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"weights: {exc}") from None
        self._weights = [policy.weight(str(i)) for i in range(len(weights))]
        if not any(weight > 0 for weight in self._weights):
            raise ValueError("at least one weight must be positive")

        self._rrf_k = policy.k
        self._fanout = max(1, min(int(fanout), 20))
        self._strict = bool(strict)

    def search(  # ruff: ignore[too-many-branches]
        self,
        query: str,
        k: int = 5,
    ) -> list[RetrievedChunk]:
        """Query every leg, fuse by RRF, and return the top-``k`` fused chunks."""
        if not isinstance(query, str) or not query.strip():
            return RetrievalOutcome([], legs=[LegRecord("fusion", EMPTY)])

        k = max(1, min(int(k), _MAX_RETRIEVAL_K))
        per_leg = min(_MAX_RETRIEVAL_K, max(k, self._fanout * k))
        legs: list[LegRecord] = []

        ranked_lists: list[tuple[float, list[RetrievedChunk]]] = []
        best_chunk: dict[str, RetrievedChunk] = {}

        for index, (retriever, weight) in enumerate(
            zip(self._retrievers, self._weights)
        ):
            if weight == 0:
                continue
            leg_name = f"{index}:{type(retriever).__name__}"
            try:
                # NOTE: deliberately not ``... or []``. An empty
                # RetrievalOutcome is falsy, so ``or []`` would replace a
                # FAILED leg with a plain empty list and discard exactly the
                # status this fusion needs to report (M04).
                raw_hits = retriever.search(query, per_leg)
                if raw_hits is None:
                    raw_hits = []
                if not isinstance(raw_hits, list):
                    raw_hits = list(raw_hits)
                invalid = [
                    hit for hit in raw_hits if not isinstance(hit, RetrievedChunk)
                ]
                if invalid:
                    raise TypeError(
                        f"retriever leg {index} returned {len(invalid)} non-RetrievedChunk item(s)"
                    )
                hits = _deduplicate(raw_hits)
            except Exception as exc:  # resilience boundary
                logger.warning(
                    "MCP retrieval leg %s (%s) failed and was skipped: %s",
                    index,
                    type(retriever).__name__,
                    exc,
                    exc_info=self._strict,
                )
                if self._strict:
                    raise
                # M04: record the skipped leg so a fully-failed fusion is not
                # reported as an empty corpus.
                legs.append(LegRecord(leg_name, FAILED, error=str(exc)))
                continue

            # A leg that ran but returned nothing is EMPTY, not a failure; the
            # distinction is what keeps DEGRADED meaningful after fusion. When
            # the sub-retriever is itself outcome-aware, inherit its status so a
            # nested degradation survives fusion instead of being flattened.
            inner = status_of(raw_hits)
            if inner in (FAILED, DEGRADED):
                # Carry the inner status through verbatim: only if *every* leg
                # is FAILED should the fused outcome derive FAILED. Collapsing
                # FAILED to DEGRADED here would make that unreachable.
                legs.append(
                    LegRecord(
                        leg_name,
                        inner,
                        hit_count=len(hits),
                        error="; ".join(getattr(raw_hits, "errors", list)())
                        or f"leg reported {inner}",
                    )
                )
            else:
                legs.append(
                    LegRecord(
                        leg_name,
                        SUCCESS if hits else EMPTY,
                        hit_count=len(hits),
                    )
                )
            ranked_lists.append((weight, hits))
            for hit in hits:
                identity = _chunk_key(hit)
                current = best_chunk.get(identity)
                if current is None or _metadata_richness(hit) > _metadata_richness(
                    current
                ):
                    best_chunk[identity] = hit

        # R2-1: FusionPolicy orders the result (exact score, then identity).
        ordered = list(reciprocal_rank_fusion(ranked_lists, k=self._rrf_k).items())[:k]
        return RetrievalOutcome(
            [
                replace(best_chunk[identity], score=score)
                for identity, score in ordered
                if identity in best_chunk
            ],
            legs=legs,
        )


class Bm25Retriever(DocsRetriever):
    """
    Lexical retriever (FTS/BM25) leg backed by a full-text search seam.

    Parameters
    ----------
    fts_search : callable
        ``(query, k) -> list[(doc_id, score)]`` — BM25-ranked hits. In production
        this wraps ``scikitplot.corpus.SQLiteStorage`` FTS5 (whose default rank
        is BM25).
    doc_lookup : callable
        ``doc_id -> mapping`` with at least ``text`` and ``source_uri``.
    strict : bool, default=False
        Re-raise a search failure instead of returning no hits.
    close : callable or None, default=None
        Releases what the seams hold (the store of
        :meth:`from_corpus_sqlite`); called once by :meth:`close`.

    Notes
    -----
    BM25 complements dense retrieval on exact tokens — API symbols, flags, error
    messages — that embeddings often blur.

    **User.** A retriever from :meth:`from_corpus_sqlite` holds a SQLite
    connection: use ``with Bm25Retriever.from_corpus_sqlite(path) as leg:`` or
    call :meth:`close` (R3-8; Python 3.13 reports an unclosed connection as a
    ``ResourceWarning``).
    """

    def __init__(
        self,
        fts_search: Callable[[str, int], list[tuple[str, float]]],
        doc_lookup: Callable[[str], dict[str, Any]],
        *,
        strict: bool = False,
        close: Callable[[], None] | None = None,
    ) -> None:
        self._fts = fts_search
        self._lookup = doc_lookup
        self._strict = bool(strict)
        self._close = close

    def close(self) -> None:
        """Release what the retriever holds; safe to call more than once."""
        close, self._close = self._close, None
        if close is not None:
            close()

    def __enter__(self) -> Self:
        """Return the retriever, for ``with``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the retriever when the ``with`` block ends."""
        self.close()

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        """Run FTS5/BM25 and map hits to :class:`RetrievedChunk`."""
        if not isinstance(query, str) or not query.strip():
            return RetrievalOutcome([], legs=[LegRecord(_LEXICAL_LEG, EMPTY)])
        k = max(1, min(int(k), _MAX_RETRIEVAL_K))

        try:
            hits = self._fts(query, k) or []
        except Exception as exc:
            logger.warning("BM25 search failed: %s", exc, exc_info=self._strict)
            if self._strict:
                raise
            # M04: the lexical leg did not run; say so rather than returning a
            # bare [] that reads as "no such documentation".
            return RetrievalOutcome(
                [], legs=[LegRecord(_LEXICAL_LEG, FAILED, error=str(exc))]
            )

        output: list[RetrievedChunk] = []
        seen: set[str] = set()
        mapping_errors: list[str] = []
        for item in hits:
            try:
                doc_id, score = item
                doc_id = str(doc_id)
                if not doc_id or doc_id in seen:
                    continue
                record = self._lookup(doc_id) or {}
                if not isinstance(record, dict):
                    raise TypeError("doc_lookup must return a mapping")
                text = str(record.get("text", ""))
                if not text:
                    continue
            except Exception as exc:
                logger.warning(
                    "BM25 hit mapping failed: %s", exc, exc_info=self._strict
                )
                if self._strict:
                    raise
                mapping_errors.append(str(exc))
                continue

            seen.add(doc_id)
            output.append(
                RetrievedChunk(
                    text=text,
                    source_uri=str(record.get("source_uri", "")),
                    score=_coerce_finite_score(score),
                    doc_id=doc_id,
                    title=str(record.get("title", "")),
                    anchor=str(record.get("anchor", "")),
                )
            )
        if mapping_errors:
            leg = LegRecord(
                _LEXICAL_LEG,
                DEGRADED,
                hit_count=len(output),
                error="; ".join(mapping_errors[:_MAX_LEG_ERRORS]),
            )
        else:
            leg = LegRecord(
                _LEXICAL_LEG,
                SUCCESS if output else EMPTY,
                hit_count=len(output),
            )
        return RetrievalOutcome(output, legs=[leg])

    @classmethod
    def from_corpus_sqlite(
        cls,
        storage_path: str,
        *,
        strict: bool = False,
    ) -> Bm25Retriever:
        """
        Build from a corpus SQLite/FTS5 store (import-guarded).

        Wires :meth:`scikitplot.corpus.SQLiteStorage.search_text`: BM25-ranked
        retrieval over free text. Raises :class:`RuntimeError` with an
        actionable message if corpus is absent.

        Notes
        -----
        **Developer.**  This leg used to pass the query to
        ``StorageQuery.full_text``, which reached FTS5 ``MATCH`` verbatim as an
        *expression* and required *every* word: ``roc_auc_score()``, ``C++``,
        ``random-state`` and any pasted error message were FTS5 syntax errors,
        and a plain question returned nothing, so hybrid search quietly ran on
        its dense leg alone (finding CX-01). ``search_text`` never reads the
        query as syntax, matches any word, and returns the BM25 score itself
        rather than ``1 / rank``.
        """
        try:
            from scikitplot.corpus import SQLiteStorage  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - optional integration path
            raise RuntimeError(
                "scikitplot.corpus is required for the BM25/FTS5 leg."
            ) from exc

        store = SQLiteStorage(storage_path)
        recent: dict[str, dict[str, Any]] = {}

        def _row_value(row: Any, *names: str) -> Any:
            for name in names:
                value = (
                    row.get(name) if isinstance(row, dict) else getattr(row, name, None)
                )
                if value not in (None, ""):
                    return value
            return ""

        def _record(row: Any) -> dict[str, Any]:
            return {
                "text": _row_value(row, "normalized_text", "text"),
                "source_uri": _row_value(row, "source_uri", "source", "input_path"),
                "title": _row_value(row, "title", "section_title", "section"),
                "anchor": _row_value(row, "anchor", "section_id", "heading_id"),
            }

        def _fts(query: str, k: int) -> list[tuple[str, float]]:
            ranked = store.search_text(query, k)
            recent.clear()
            output: list[tuple[str, float]] = []
            for row, score in ranked:
                doc_id = str(_row_value(row, "doc_id"))
                if not doc_id:
                    continue
                recent[doc_id] = _record(row)
                output.append((doc_id, score))
            return output

        def _lookup(doc_id: str) -> dict[str, Any]:
            if doc_id in recent:
                return recent[doc_id]
            row = store.get(doc_id)
            return {} if row is None else _record(row)

        return cls(_fts, _lookup, strict=strict, close=getattr(store, "close", None))
