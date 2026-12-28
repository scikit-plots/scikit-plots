# scikitplot/corpus/_retrievers.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Independent evidence paths: retriever legs and deterministic rank fusion.

Notes
-----
**User-focused.**  Each leg answers a query on its own and reports how it went::

    lexical = LexicalRetriever(index)
    dense = DenseRetriever(index)

    result = lexical.retrieve("quantum", config)
    result.hits, result.outcome.status

    fused = fuse_by_rank([lexical_result, dense_result], top_k=5)
    hit, score, contributions = fused[0]  # which legs found it, and at what rank

    SectionRetriever(index).retrieve("quantum").hits[0].way  # "Physics > Quanta"

**Developer-focused.**  Two findings shape this module.

*Legs were private methods* (finding F-R09-03).  ``_search_keyword`` and
``_search_semantic`` lived on :class:`~scikitplot.corpus.RetrievalIndex`, a class
that already owns document storage, embedding stacking, backend selection,
generation derivation and four search modes.  Adding the graph leg would have
made it a sixth concern.  Extraction is also what makes per-leg status natural: a
leg *object* can have a status, whereas a private method can only return a list.

*Per-retriever rank was computed and discarded* (finding F-R09-02).  The fusion
loop's ``enumerate`` calls already produced exactly which leg found a hit and at
what rank; both were used to compute the score and then dropped.  A caller could
not distinguish a hit that ranked #1 in both legs from one that ranked #1 and
#40 -- very different confidence signals collapsed into a single float, and a
fused score that could not be recomputed or explained from the result.

The fusion rule is :class:`~scikitplot.corpus.FusionPolicy` (R2-1), the one
weighted reciprocal rank fusion that :meth:`RetrievalIndex.search` and the MCP
hybrid retriever also call: ``w / (k + rank)`` with ranks from 1, keyed on
``doc_id`` rather than row offset, a document once per leg at its best rank,
weight-0 legs adding nothing, exact ties to the lower identity.

See Also
--------
scikitplot.corpus._retrieval.RetrievalResponse : the envelope legs report into.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from typing import Any, Callable, Iterable, NamedTuple, Sequence

from ._diagnostics import ErrorCategory, ErrorRecord
from ._filters import ALL_OPERATORS, FilterCapability
from ._fusion import FusionPolicy
from ._retrieval import LegKind, LegOutcome, LegStatus
from ._sections import Section, derive_sections
from ._similarity._similarity import RetrievalHit, _BM25Index, _tokenize_simple

__all__: list[str] = [
    "DenseRetriever",
    "GraphRetriever",
    "LegContribution",
    "LegResult",
    "LexicalRetriever",
    "Retriever",
    "SectionHit",
    "SectionRetriever",
    "fuse_by_rank",
]


@dataclasses.dataclass(frozen=True)
class LegContribution:
    """One leg's contribution to a fused hit.

    Parameters
    ----------
    leg : LegKind
        Which evidence path contributed.
    rank : int
        Zero-based position within that leg.
    native_score : float or None
        The score that leg assigned, on its own scale.
    native_metric : str or None
        The scale, so a consumer can verify no cross-metric comparison happened.

    Notes
    -----
    **Developer.**  This is propagation, not new computation: the fusion loop
    already had all four values.
    """

    leg: LegKind
    rank: int
    native_score: float | None = None
    native_metric: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible mapping."""
        return {
            "leg": self.leg.value,
            "rank": self.rank,
            "native_score": self.native_score,
            "native_metric": self.native_metric,
        }


@dataclasses.dataclass(frozen=True)
class LegResult:
    """What one leg produced, and how it went."""

    hits: tuple[Any, ...]
    outcome: LegOutcome

    def __iter__(self):
        """Iterate the hits."""
        return iter(self.hits)

    def __len__(self) -> int:
        """Return the number of hits."""
        return len(self.hits)


class Retriever:
    """Base class for an independent evidence path.

    Notes
    -----
    Subclasses implement :meth:`retrieve` and declare :attr:`leg`.  Every leg
    returns a :class:`LegResult` rather than a bare list, so a leg that could not
    run says so instead of returning an empty list indistinguishable from a
    genuine zero-hit answer.
    """

    #: Which evidence path this retriever represents.
    leg: LegKind = LegKind.LEXICAL

    def retrieve(self, query: str, config: Any, **kwargs: Any) -> LegResult:
        """Run this leg."""
        raise NotImplementedError

    def _ok(self, hits: Iterable[Any], **extra: Any) -> LegResult:
        """Build a successful or empty outcome."""
        materialised = tuple(hits)
        return LegResult(
            hits=materialised,
            outcome=LegOutcome(
                leg=self.leg,
                status=LegStatus.SUCCESS if materialised else LegStatus.EMPTY,
                hit_count=len(materialised),
                **extra,
            ),
        )

    def _degraded(
        self, hits: Iterable[Any], record: ErrorRecord, **extra: Any
    ) -> LegResult:
        """Build an outcome that ran at reduced capability and says why."""
        materialised = tuple(hits)
        return LegResult(
            hits=materialised,
            outcome=LegOutcome(
                leg=self.leg,
                status=LegStatus.DEGRADED,
                hit_count=len(materialised),
                error=record,
                **extra,
            ),
        )

    def _failed(self, record: ErrorRecord, **extra: Any) -> LegResult:
        """Build a failed outcome carrying its explanation."""
        return LegResult(
            hits=(),
            outcome=LegOutcome(
                leg=self.leg, status=LegStatus.FAILED, error=record, **extra
            ),
        )


class LexicalRetriever(Retriever):
    """Keyword / BM25 evidence path."""

    leg = LegKind.LEXICAL

    def __init__(self, index: Any) -> None:
        self._index = index

    def retrieve(self, query: str, config: Any, **kwargs: Any) -> LegResult:
        """Run keyword retrieval against the index, within its security filter."""
        hits = self._index._search_keyword(query, config)
        return self._ok(hits, generation=self._index.index_generation)


class DenseRetriever(Retriever):
    """Vector-similarity evidence path."""

    leg = LegKind.DENSE

    def __init__(self, index: Any) -> None:
        self._index = index

    def retrieve(
        self, query: str, config: Any, *, query_embedding: Any = None, **kwargs: Any
    ) -> LegResult:
        """Run dense retrieval within the index's security filter.

        A leg that cannot run says why.
        """
        reason = self._index._dense_unavailable_reason(query_embedding)
        if reason is not None:
            return self._failed(reason, generation=self._index.index_generation)
        hits = self._index._search_semantic(query, query_embedding, config)
        # R2-5: the leg says what was asked for and why something else ran,
        # from the same source as RetrievalIndex's own dense legs.
        fields = getattr(self._index, "_backend_fields", None)
        extra = (
            fields()
            if callable(fields)
            else {"backend": getattr(self._index, "backend_name", None)}
        )
        return self._ok(hits, generation=self._index.index_generation, **extra)


class GraphRetriever(Retriever):
    """Relationship-traversal evidence path.

    Notes
    -----
    **Developer.**  Seeds come from another leg's hits: the graph answers *what
    is related to what already matched*, so it is a refinement path rather than a
    primary one.  A traversal that exhausts a budget produces a ``DEGRADED``
    leg carrying the traversal's own :class:`ErrorRecord`, so the budget that
    stopped it survives into the retrieval envelope.
    """

    leg = LegKind.GRAPH

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def retrieve(
        self, query: str, config: Any, *, graph_query: Any = None, **kwargs: Any
    ) -> LegResult:
        """Traverse the graph from the supplied seeds."""
        if graph_query is None:
            return self._failed(
                ErrorRecord(
                    code="NO_GRAPH_SEEDS",
                    category=ErrorCategory.CAPABILITY,
                    message=(
                        "graph retrieval requires seed nodes; none were supplied "
                        "and no prior leg produced any"
                    ),
                    stage="retrieve",
                )
            )
        response = self._graph.traverse(graph_query)
        if response.errors:
            return LegResult(
                hits=tuple(response.nodes),
                outcome=LegOutcome(
                    leg=self.leg,
                    status=LegStatus.DEGRADED,
                    hit_count=len(response.nodes),
                    error=response.errors[0],
                ),
            )
        return self._ok(response.nodes)


@dataclasses.dataclass(frozen=True)
class SectionHit(RetrievalHit):
    """A hit that names its way through the document.

    Parameters
    ----------
    path : tuple of str, optional
        The titles from the outermost heading down to the hit's section. ``()``
        for text before the first heading and for a document without headings.

    See Also
    --------
    RetrievalHit : The other fields.

    Notes
    -----
    **User.**  ``match_mode`` is ``"sections"`` for a hit that was found by
    walking through the sections and ``"keyword"`` for a hit from a document
    without headings. All pieces of one section have the ``score`` of the
    section.

    Examples
    --------
    >>> SectionHit(None, 1.0, "sections", path=("Guide", "Install")).way
    'Guide > Install'
    """

    path: tuple[str, ...] = dataclasses.field(default=(), compare=False)

    @property
    def way(self) -> str:
        """The path as one line, such as ``"Guide > Install > Windows"``."""
        return " > ".join(self.path)


class _Unit(NamedTuple):
    """What gets points as one text."""

    section: int
    rows: tuple[int, ...]
    walked: bool  # a section; else one piece of a document without headings


class _Outline:
    """The sections of a built index that a query may see, ready for the walk.

    It holds only the rows that the index's security filter admits, so nothing
    outside of them has a title, a point or a share in the statistics here.
    """

    def __init__(self, index: Any, title_weight: int) -> None:
        self.documents = index._documents  # to notice a rebuild
        scope = index._scope_rows()
        rows = range(len(self.documents)) if scope is None else sorted(scope)
        self.sections = tuple(
            dataclasses.replace(s, positions=tuple(rows[p] for p in s.positions))
            for s in derive_sections(self.documents[row] for row in rows)
        )
        at = {section.doc_id: i for i, section in enumerate(self.sections)}
        self.parent = [at.get(s.parent_doc_id, -1) for s in self.sections]
        self.children: list[list[int]] = [[] for _ in self.sections]
        self.section_of: dict[int, int] = {}
        for i, section in enumerate(self.sections):
            if self.parent[i] >= 0:
                self.children[self.parent[i]].append(i)
            self.section_of.update(dict.fromkeys(section.positions, i))

        self.units: list[_Unit] = []
        texts: list[list[str]] = []
        for i, section in enumerate(self.sections):
            if self.has_headings(i):
                if not section.positions or self._only_a_heading(i):
                    continue
                units = [_Unit(i, section.positions, True)]
            else:
                units = [_Unit(i, (row,), False) for row in section.positions]
            titles = _tokenize_simple(" ".join(section.path)) * title_weight
            for unit in units:
                self.units.append(unit)
                texts.append(
                    [word for row in unit.rows for word in index._token_lists[row]]
                    + titles
                )
        self.words = _BM25Index()
        self.words.build(texts)

    def has_headings(self, i: int) -> bool:
        """Whether section ``i`` belongs to a document with headings."""
        return self.parent[i] >= 0 or bool(self.children[i])

    def _only_a_heading(self, i: int) -> bool:
        """Whether section ``i`` says nothing itself but has parts that may."""
        return bool(self.children[i]) and all(
            (getattr(self.documents[row], "metadata", None) or {}).get("block")
            == "heading"
            for row in self.sections[i].positions
        )

    def holding(self, rows: Iterable[int]) -> set[int]:
        """Return the sections with one of ``rows`` in or below them."""
        found: set[int] = set()
        for row in rows:
            i = self.section_of[row]
            while i >= 0 and i not in found:
                found.add(i)
                i = self.parent[i]
        return found

    def branches(self, points: dict[int, float]) -> dict[int, float]:
        """Return the points of the best section in or below each section."""
        best = dict(points)
        for i in range(len(self.sections) - 1, -1, -1):  # parts before wholes
            above = self.parent[i]
            if above >= 0 and i in best:
                best[above] = max(best[i], best.get(above, 0.0))
        return best


class SectionRetriever(Retriever):
    r"""Find an answer by the chapters of a document, as a reader does.

    It begins at the top of the table of contents, gives each section points
    for the question, goes down into the best ones and returns the pieces of
    the smallest sections that hold the answer.

    Parameters
    ----------
    index : RetrievalIndex
        A built index. Its words and its ``security_filter`` are used; it needs
        no embeddings.
    branches : int, default=3
        How many parts of a section are followed, so that one wrong turn at the
        top does not lose the answer.
    max_sections : int, default=5
        Most sections that the hits come from.
    max_chars : int or None, default=8000
        Most characters of text in all hits together; ``None`` for no limit. A
        piece that does not fit is left out.
    title_weight : int, default=1
        How many times more the words of the titles on the way count than the
        words of the text. A heading is part of the text already.
    choose : callable or None, default=None
        ``choose(query, sections)`` gets the parts of one section and returns
        the positions of those to follow, best first, of which the first
        ``branches`` are; an empty sequence ends the walk there. A section
        where it ends is returned also when no word of the question is in it.
        This is the place for a model that reads the titles. ``None`` chooses
        by rule.
    max_choose_calls : int, default=8
        Most calls of ``choose`` for one question. The rule chooses after that,
        and the outcome is ``DEGRADED`` and says so.

    Raises
    ------
    TypeError
        If a number is not an ``int`` or ``choose`` cannot be called.
    ValueError
        If ``branches``, ``max_sections`` or ``max_chars`` is less than 1, or
        ``title_weight`` or ``max_choose_calls`` is negative.

    See Also
    --------
    derive_sections : The table of contents that it walks through.
    LexicalRetriever : Ranks single pieces by their words.
    GraphRetriever : Finds what is related to a hit.

    Notes
    -----
    **User.**  Use it when the *way* to the answer matters: every hit names it
    (:attr:`SectionHit.way`), and the text of a section stays together. It is
    not a better search: with the same amount of text, both find the right
    section about as often when the answer is short, and the search by words
    more often when it is longer (the user guide has the numbers). It does not
    help with short documents, with headings that say nothing, or with
    questions whose answer is spread over many documents.

    A document without headings has no way to walk. Its pieces are searched by
    words (``match_mode="keyword"``); when no document has headings, the hits
    are those of the search by words, and the outcome says so
    (``fallback_reason="no_headings"``).

    **Developer.**  Points are BM25 over the sections, each with its own text
    and the titles of its path as one text; a piece of a document without
    headings is a text of its own there, so all points are on one scale. A
    branch has the points of the best section in it, so a title that says
    nothing, such as "General", hides nothing below it. Each piece stands in
    one section, so no text is given twice. A section that holds only its
    heading is passed on the way down and never returned, unless nothing is
    below it. Ties go to what comes first in the index.

    The security filter is applied before the outline is derived: a title that
    may not be seen reaches neither the statistics nor ``choose``. A query's
    own ``filter`` narrows the pieces that are returned; the points of a
    section come from all of its text.

    The outline is derived at the first question, and again after a rebuild of
    the index.

    Examples
    --------
    >>> from scikitplot.corpus import (
    ...     CorpusDocument,
    ...     RetrievalConfig,
    ...     RetrievalIndex,
    ...     StructureChunker,
    ... )
    >>> text = "# Guide\n\nHi.\n\n## Install\n\nUse pip.\n\n## Use\n\nCall it.\n"
    >>> chunks = StructureChunker().chunk(text).chunks
    >>> index = RetrievalIndex(RetrievalConfig(match_mode="keyword"))
    >>> index.build(
    ...     [
    ...         CorpusDocument.create("g.md", i, c.text, metadata=dict(c.metadata))
    ...         for i, c in enumerate(chunks)
    ...     ]
    ... )
    >>> result = SectionRetriever(index).retrieve("how to install with pip")
    >>> [(hit.way, hit.doc.text) for hit in result]
    [('Guide > Install', '## Install\n\nUse pip.')]
    """

    leg = LegKind.GRAPH

    def __init__(
        self,
        index: Any,
        *,
        branches: int = 3,
        max_sections: int = 5,
        max_chars: int | None = 8000,
        title_weight: int = 1,
        choose: Callable[[str, Sequence[Section]], Sequence[int]] | None = None,
        max_choose_calls: int = 8,
    ) -> None:
        for name, value, least in (
            ("branches", branches, 1),
            ("max_sections", max_sections, 1),
            ("max_chars", 1 if max_chars is None else max_chars, 1),
            ("title_weight", title_weight, 0),
            ("max_choose_calls", max_choose_calls, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"SectionRetriever: {name} must be an int, got"
                    f" {type(value).__name__}."
                )
            if value < least:
                raise ValueError(
                    f"SectionRetriever: {name} must be >= {least}, got {value}."
                )
        if choose is not None and not callable(choose):
            raise TypeError("SectionRetriever: choose must be callable or None.")
        self._index = index
        self._branches = branches
        self._max_sections = max_sections
        self._max_chars = max_chars
        self._title_weight = title_weight
        self._choose = choose
        self._max_choose_calls = max_choose_calls
        self._outline: _Outline | None = None

    def retrieve(
        self,
        query: str,
        config: Any = None,
        *,
        filter: Any = None,  # noqa: A002
        **kwargs: Any,
    ) -> LegResult:
        """Walk through the sections to the ones that answer ``query``.

        Parameters
        ----------
        query : str
            The question.
        config : RetrievalConfig or None, optional
            ``top_k`` (most hits) and ``keyword_threshold`` (least points) are
            used; ``None`` is the configuration of the index.
        filter : Filter, mapping or None, optional
            As in :meth:`RetrievalIndex.search`; it can narrow what the index's
            ``security_filter`` admits and never widen it.
        **kwargs : dict
            Ignored: the arguments of other legs.

        Returns
        -------
        LegResult
            :class:`SectionHit` objects, the best section first and each in
            document order, and how it went.

        Raises
        ------
        ValueError
            If ``choose`` returns a position that is not one of its sections,
            or one twice.
        """
        index = self._index
        cfg = config if config is not None else index.config
        outline = self._outline
        if outline is None or outline.documents is not index._documents:
            outline = self._outline = _Outline(index, self._title_weight)
        expression = index._effective_filter(filter)
        allowed = index._rows(expression)
        visible = None if allowed is None else outline.holding(allowed)

        points = {
            unit: value
            for unit, value in outline.words.query(
                _tokenize_simple(query), top_k=len(outline.units)
            )
            if value >= cfg.keyword_threshold
        }
        roots = [
            i
            for i, above in enumerate(outline.parent)
            if above < 0 and (visible is None or i in visible)
        ]
        with_headings = [i for i in roots if outline.children[i]]
        opened, spent = self._walk(query, outline, with_headings, visible, points)
        groups = self._ranked(outline, opened, allowed, points)
        hits, skipped = self._hits(outline, groups, cfg.top_k)

        extra: dict[str, Any] = {
            "generation": index.index_generation,
            "requested_backend": "sections",
            "backend": "sections",
        }
        if roots and not with_headings:
            extra.update(backend="keyword", fallback_reason="no_headings")
        if expression is not None:
            extra["filter_capability"] = FilterCapability.for_expression(
                expression, emulated=ALL_OPERATORS
            )
        if spent:
            return self._degraded(hits, self._limit("max_choose_calls"), **extra)
        if skipped and not hits:
            return self._degraded(hits, self._limit("max_chars"), **extra)
        return self._ok(hits, **extra)

    def _limit(self, name: str) -> ErrorRecord:
        """Say which limit of this retriever changed the result."""
        limit = getattr(self, f"_{name}")
        return ErrorRecord(
            code="SECTION_BUDGET_EXHAUSTED",
            category=ErrorCategory.RESOURCE,
            message=f"walk through the sections: {name} limit of {limit} reached",
            stage="retrieve",
            details={"budget": name, "limit": limit},
        )

    def _walk(
        self,
        query: str,
        outline: _Outline,
        roots: list[int],
        visible: set[int] | None,
        points: dict[int, float],
    ) -> tuple[dict[int, bool], bool]:
        """Return the opened sections, and whether ``choose`` ran out of calls.

        The value of an opened section says whether ``choose`` ended there.
        """
        best = outline.branches(
            {
                outline.units[unit].section: value
                for unit, value in points.items()
                if outline.units[unit].walked
            }
        )
        opened: dict[int, bool] = {}
        calls = 0
        spent = False
        # One document is nothing to choose from: a model begins with its parts.
        waiting = deque([roots] if self._choose is None or len(roots) != 1 else [])
        if not waiting and roots:
            opened[roots[0]] = False
            waiting.append(self._parts(outline, roots[0], visible))
        while waiting:
            options = waiting.popleft()
            asked = self._choose is not None and calls < self._max_choose_calls
            if asked:
                calls += 1
                front = self._chosen(query, outline, options)
            else:
                front = sorted(
                    (i for i in options if i in best), key=lambda i: (-best[i], i)
                )[: self._branches]
                spent = spent or (self._choose is not None and bool(front))
            for i in front:
                opened[i] = asked
                if outline.parent[i] in opened:
                    opened[outline.parent[i]] = False  # it went on from there
                parts = self._parts(outline, i, visible)
                if parts:
                    waiting.append(parts)
        return opened, spent

    @staticmethod
    def _parts(outline: _Outline, i: int, visible: set[int] | None) -> list[int]:
        """Return the parts of section ``i`` that have a piece to show."""
        return [c for c in outline.children[i] if visible is None or c in visible]

    def _chosen(self, query: str, outline: _Outline, options: list[int]) -> list[int]:
        """Ask ``choose`` which of ``options`` to follow, and check its answer."""
        picked = list(self._choose(query, tuple(outline.sections[i] for i in options)))
        if len(set(picked)) != len(picked) or not all(
            isinstance(at, int) and not isinstance(at, bool) and 0 <= at < len(options)
            for at in picked
        ):
            raise ValueError(
                "SectionRetriever: choose must return different positions from 0 to"
                f" {len(options) - 1}, got {picked!r}."
            )
        return [options[at] for at in picked[: self._branches]]

    def _ranked(
        self,
        outline: _Outline,
        opened: dict[int, bool],
        allowed: frozenset[int] | None,
        points: dict[int, float],
    ) -> list[tuple[float, _Unit]]:
        """Return what is given back, best first, with only the allowed rows."""
        sections: list[tuple[float, _Unit]] = []
        pieces: list[tuple[float, _Unit]] = []
        for at, unit in enumerate(outline.units):
            if at not in points and not opened.get(unit.section):
                continue
            rows = tuple(r for r in unit.rows if allowed is None or r in allowed)
            if not rows:
                continue
            if not unit.walked:
                pieces.append((points[at], unit))
            elif unit.section in opened:
                sections.append((points.get(at, 0.0), unit._replace(rows=rows)))

        def order(group: tuple[float, _Unit]) -> tuple[float, int]:
            return -group[0], group[1].rows[0]

        sections = sorted(sections, key=order)[: self._max_sections]
        return sorted(sections + pieces, key=order)

    def _hits(
        self, outline: _Outline, groups: list[tuple[float, _Unit]], top_k: int
    ) -> tuple[list[SectionHit], int]:
        """Return the hits within the limits, and how many pieces did not fit."""
        hits: list[SectionHit] = []
        left = self._max_chars
        skipped = 0
        for value, unit in groups:
            for row in unit.rows:
                if len(hits) == top_k:
                    return hits, skipped
                doc = outline.documents[row]
                if left is not None:
                    if len(doc.text) > left:
                        skipped += 1
                        continue
                    left -= len(doc.text)
                hits.append(
                    SectionHit(
                        doc=doc,
                        score=value,
                        match_mode="sections" if unit.walked else "keyword",
                        index_generation=self._index.index_generation,
                        native_score=value,
                        native_metric="bm25",
                        rank=len(hits),
                        path=outline.sections[unit.section].path,
                    )
                )
        return hits, skipped


def _fusion_key(hit: Any, leg: Any, rank: int) -> str:
    """Return the identity a hit is fused under: ``doc_id``, else ``node_id``."""
    key = getattr(getattr(hit, "doc", hit), "doc_id", None) or getattr(
        hit, "node_id", None
    )
    if not isinstance(key, str) or not key:
        raise ValueError(
            f"leg {leg!s} rank {rank}: a hit has no doc_id or node_id, so it has "
            "no identity to fuse under"
        )
    return key


def fuse_by_rank(
    results: Iterable[LegResult],
    *,
    rrf_k: int = 60,
    weights: dict[LegKind, float] | None = None,
    top_k: int = 10,
) -> list[tuple[Any, float, tuple[LegContribution, ...]]]:
    """Combine leg results by weighted reciprocal rank fusion.

    Parameters
    ----------
    results : iterable of LegResult
        One entry per leg. Failed legs contribute nothing but are harmless.
    rrf_k : int, optional
        The standard RRF constant, at least 1. Default 60.
    weights : dict, optional
        Per-leg weight, finite and non-negative; unlisted legs weigh ``1.0``.
        A weight-0 leg contributes nothing and adds no document.
    top_k : int, optional
        Number of fused hits to return.

    Returns
    -------
    list of (hit, fused_score, contributions)
        Descending fused score; ties by ascending identity (``doc_id`` or
        ``node_id``). ``hit`` is the first hit seen for that identity.

    Raises
    ------
    ValueError
        If a hit has neither a ``doc_id`` nor a ``node_id``, or a weight or
        ``rrf_k`` is out of range.
    TypeError
        If a weight or ``rrf_k`` has the wrong type.

    Notes
    -----
    **Developer.**  R2-1: the arithmetic and the tie-break are
    :class:`~scikitplot.corpus.FusionPolicy`, the one rule shared with
    :meth:`RetrievalIndex.search` and the MCP hybrid retriever. Rank fusion is
    the default combiner because score-space fusion needs a validated
    normalization that does not exist for most metrics (ADR-R07-003). Each
    hit's contributions are returned, so the fused score can be recomputed and
    explained from the result.

    Fusion keys on ``doc_id``, never on a row offset -- the property that kept
    F-R01-07's positional coupling out of the fusion path. A hit without an
    identity is refused: an object address is not stable across processes.
    """
    policy = FusionPolicy(
        k=rrf_k,
        weights={LegKind(kind).value: w for kind, w in (weights or {}).items()},
        default_weight=1.0,
        top_k=top_k,
    )
    # A weight-0 leg adds nothing, so its hits are not asked for an identity.
    legs = [
        (
            result.outcome.leg,
            (
                list(result.hits)
                if policy.weight(LegKind(result.outcome.leg).value)
                else []
            ),
        )
        for result in results
    ]
    first_hit: list[dict[str, Any]] = []
    keys: list[list[str]] = []
    for kind, leg_hits in legs:
        by_key: dict[str, Any] = {}
        leg_keys = []
        for rank, hit in enumerate(leg_hits, start=1):
            key = _fusion_key(hit, kind, rank)
            leg_keys.append(key)
            by_key.setdefault(key, hit)
        first_hit.append(by_key)
        keys.append(leg_keys)
    fused = policy.fuse(
        (LegKind(kind).value, leg_keys) for (kind, _hits), leg_keys in zip(legs, keys)
    )
    out = []
    for item in fused:
        contributions = []
        for part in item.contributions:
            hit = first_hit[part.position][item.key]
            contributions.append(
                LegContribution(
                    leg=LegKind(part.leg),
                    rank=part.rank - 1,
                    native_score=getattr(hit, "native_score", None),
                    native_metric=getattr(hit, "native_metric", None),
                )
            )
        hit = first_hit[item.contributions[0].position][item.key]
        out.append((hit, item.score, tuple(contributions)))
    return out
