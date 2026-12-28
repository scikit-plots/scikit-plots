# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests for :mod:`scikitplot.corpus._retrievers` — legs and fusion provenance.

Covers findings F-R09-02 (per-retriever rank computed then discarded) and
F-R09-03 (no retriever abstraction, no reranker separation).
"""

from __future__ import annotations

import json

import pytest

from .._chunkers._structure import StructureChunker, StructureChunkerConfig
from .._filters import Eq, SecurityFilter
from .._graph import GraphQuery, derive_graph
from .._retrieval import LegKind, LegStatus
from .._retrievers import (
    DenseRetriever,
    GraphRetriever,
    LegContribution,
    LexicalRetriever,
    SectionRetriever,
    fuse_by_rank,
)
from .._schema import CorpusDocument
from .._sections import derive_sections
from .._similarity._similarity import RetrievalConfig, RetrievalIndex

__all__: "list[str]" = [
    "TestLegs",
    "TestFusionProvenance",
    "TestGraphLeg",
    "TestSectionWalk",
    "TestSectionLimits",
    "TestDocumentsWithoutHeadings",
    "TestSectionsThatMayNotBeSeen",
    "TestChooser",
]


def _docs():
    texts = ["quantum physics", "classical motion", "quantum computing"]
    return [
        CorpusDocument.create(
            input_path=f"f{i}.txt",
            chunk_index=i,
            text=text,
            embedding=[float(i), 1.0, 0.0],
        )
        for i, text in enumerate(texts)
    ]


@pytest.fixture(name="index")
def _index():
    index = RetrievalIndex()
    index.build(_docs())
    return index


@pytest.fixture(name="legs")
def _legs(index):
    lexical = LexicalRetriever(index).retrieve(
        "quantum", RetrievalConfig(top_k=5, match_mode="keyword")
    )
    dense = DenseRetriever(index).retrieve(
        "quantum",
        RetrievalConfig(top_k=5, match_mode="semantic"),
        query_embedding=[1.0, 1.0, 0.0],
    )
    return lexical, dense


class TestLegs:
    """F-R09-03 — legs are objects that can carry a status."""

    def test_each_leg_declares_its_kind(self, index) -> None:
        assert LexicalRetriever(index).leg is LegKind.LEXICAL
        assert DenseRetriever(index).leg is LegKind.DENSE

    def test_a_leg_returns_an_outcome_not_a_bare_list(self, legs) -> None:
        """A bare list cannot distinguish 'found nothing' from 'could not run'."""
        lexical, _ = legs
        assert lexical.outcome.status is LegStatus.SUCCESS
        assert lexical.outcome.hit_count == len(lexical)

    def test_leg_is_iterable_and_sized(self, legs) -> None:
        lexical, _ = legs
        assert len(list(lexical)) == len(lexical)

    def test_dense_leg_reports_why_it_could_not_run(self, index) -> None:
        result = DenseRetriever(index).retrieve(
            "quantum", RetrievalConfig(match_mode="keyword"), query_embedding=None
        )
        assert result.outcome.status is LegStatus.FAILED
        assert result.outcome.error.code == "NO_QUERY_EMBEDDING"
        assert len(result) == 0

    def test_legs_carry_generation_provenance(self, legs, index) -> None:
        lexical, dense = legs
        assert lexical.outcome.generation == index.index_generation
        assert dense.outcome.backend == index.backend_name


class TestFusionProvenance:
    """F-R09-02 — rank was computed in the fusion loop, then dropped."""

    def test_contributions_name_the_leg_and_rank(self, legs) -> None:
        fused = fuse_by_rank(list(legs), top_k=3)
        _, _, contributions = fused[0]
        assert all(isinstance(c, LegContribution) for c in contributions)
        assert {c.leg for c in contributions} <= {LegKind.LEXICAL, LegKind.DENSE}
        assert all(c.rank >= 0 for c in contributions)

    def test_a_both_legs_hit_is_distinguishable_from_a_one_leg_hit(
        self, legs
    ) -> None:
        """
        The signal that used to collapse into a single float.

        A document found by both legs and one found by only one are very
        different confidence claims; the fused score alone could not tell them
        apart.
        """
        fused = fuse_by_rank(list(legs), top_k=5)
        counts = {len(contribs) for _, _, contribs in fused}
        assert counts == {1, 2}

    def test_contributions_record_the_native_metric(self, legs) -> None:
        """So a consumer can verify no cross-metric comparison happened."""
        fused = fuse_by_rank(list(legs), top_k=3)
        metrics = {
            c.native_metric for _, _, contribs in fused for c in contribs
        }
        assert metrics == {"bm25", "cosine_similarity"}

    def test_fused_score_is_recomputable_from_contributions(self, legs) -> None:
        """The point of returning provenance: the score can be explained."""
        rrf_k = 60
        fused = fuse_by_rank(list(legs), rrf_k=rrf_k, top_k=5)
        for _, score, contributions in fused:
            expected = sum(1.0 / (rrf_k + c.rank + 1) for c in contributions)
            assert score == pytest.approx(expected)

    def test_weights_are_applied_per_leg(self, legs) -> None:
        unweighted = fuse_by_rank(list(legs), top_k=5)
        weighted = fuse_by_rank(list(legs), weights={LegKind.DENSE: 0.0}, top_k=5)
        assert [s for _, s, _ in unweighted] != [s for _, s, _ in weighted]

    def test_failed_legs_contribute_nothing_harmlessly(self, index, legs) -> None:
        lexical, _ = legs
        failed = DenseRetriever(index).retrieve(
            "quantum", RetrievalConfig(match_mode="keyword"), query_embedding=None
        )
        fused = fuse_by_rank([lexical, failed], top_k=5)
        assert all(
            all(c.leg is LegKind.LEXICAL for c in contribs)
            for _, _, contribs in fused
        )

    def test_fusion_keys_on_doc_id_not_row_offset(self, legs) -> None:
        """The property that kept F-R01-07's positional coupling out of fusion."""
        fused = fuse_by_rank(list(legs), top_k=5)
        ids = [hit.doc.doc_id for hit, _, _ in fused]
        assert len(ids) == len(set(ids))

    def test_contribution_is_serialisable(self, legs) -> None:
        _, _, contributions = fuse_by_rank(list(legs), top_k=1)[0]
        json.dumps([c.to_dict() for c in contributions])


class TestGraphLeg:
    """The graph as a peer evidence path."""

    def test_traversal_succeeds(self) -> None:
        docs = _docs()
        graph = derive_graph(docs)
        result = GraphRetriever(graph).retrieve(
            "q",
            RetrievalConfig(),
            graph_query=GraphQuery(seeds=[docs[0].doc_id]),
        )
        assert result.outcome.status is LegStatus.SUCCESS
        assert len(result) > 0

    def test_budget_exhaustion_degrades_the_leg(self) -> None:
        """The budget that stopped the traversal survives into the leg outcome."""
        docs = _docs()
        graph = derive_graph(docs)
        result = GraphRetriever(graph).retrieve(
            "q",
            RetrievalConfig(),
            graph_query=GraphQuery(seeds=[docs[0].doc_id], max_total_nodes=1),
        )
        assert result.outcome.status is LegStatus.DEGRADED
        assert result.outcome.error.details["budget"] == "max_total_nodes"

    def test_missing_seeds_fail_rather_than_return_empty(self) -> None:
        """The graph refines what already matched, so no seeds is not zero hits."""
        result = GraphRetriever(derive_graph(_docs())).retrieve(
            "q", RetrievalConfig()
        )
        assert result.outcome.status is LegStatus.FAILED
        assert result.outcome.error.code == "NO_GRAPH_SEEDS"


# ===========================================================================
# The walk through the sections
# ===========================================================================

GUIDE = (
    "# Guide\n\nIntro words.\n\n## Install\n\nUse pip.\n\n### Windows\n\n"
    "Use the launcher.\n\n## Use\n\nCall it.\n"
)
WORDS = RetrievalConfig(match_mode="keyword")


def _pieces(text, path="guide.md", **config):
    chunker = StructureChunker(StructureChunkerConfig(**config))
    return [
        CorpusDocument.create(path, i, chunk.text, metadata=dict(chunk.metadata))
        for i, chunk in enumerate(chunker.chunk(text).chunks)
    ]


def _built(documents, **kwargs):
    index = RetrievalIndex(kwargs.pop("config", WORDS), **kwargs)
    index.build(documents)
    return index


def _ways(result):
    return [hit.way for hit in result]


class TestSectionWalk:
    """A question goes down the table of contents and the hit names its way."""

    def test_a_hit_names_its_way(self) -> None:
        result = SectionRetriever(_built(_pieces(GUIDE))).retrieve("launcher on windows")
        hit = result.hits[0]
        assert (hit.way, hit.path) == (
            "Guide > Install > Windows",
            ("Guide", "Install", "Windows"),
        )
        assert hit.doc.text == "### Windows\n\nUse the launcher."
        assert (hit.match_mode, hit.native_metric, hit.rank) == ("sections", "bm25", 0)
        assert result.outcome.status is LegStatus.SUCCESS
        assert result.outcome.backend == result.outcome.requested_backend == "sections"
        assert result.outcome.fallback_reason is None

    def test_the_words_of_the_whole_way_count(self) -> None:
        """Only the title of the chapter tells the two parts apart."""
        text = "# Cats\n\n## Food\n\nfish daily\n\n# Dogs\n\n## Food\n\nmeat daily\n"
        retriever = SectionRetriever(_built(_pieces(text)))
        assert _ways(retriever.retrieve("daily food of dogs"))[0] == "Dogs > Food"
        assert _ways(retriever.retrieve("daily food of cats"))[0] == "Cats > Food"

    def test_a_title_counts_more_than_the_text(self) -> None:
        text = "# A\n\n## One\n\nplain rust text\n\n## Rust\n\nplain other text\n"
        index = _built(_pieces(text))
        assert _ways(SectionRetriever(index).retrieve("rust"))[0] == "A > Rust"
        by_weight = [
            SectionRetriever(index, title_weight=w).retrieve("rust").hits[0].score
            for w in (0, 1, 3)
        ]
        assert by_weight == sorted(by_weight) and len(set(by_weight)) == 3

    def test_an_empty_title_hides_nothing(self) -> None:
        """No word of the question is above the answer."""
        text = "# General\n\nx\n\n## Notes\n\ny\n\n### Misc\n\nthe zebra sleeps\n"
        assert _ways(SectionRetriever(_built(_pieces(text))).retrieve("zebra")) == [
            "General > Notes > Misc"
        ]

    def test_a_chapter_has_the_points_of_the_best_part_in_it(self) -> None:
        """Else the only branch would go to the chapter that names it once."""
        text = "# General\n\nx\n\n## Notes\n\nzebra zebra\n\n# Other\n\na zebra and much more\n"
        retriever = SectionRetriever(_built(_pieces(text)), branches=1)
        assert _ways(retriever.retrieve("zebra")) == ["General > Notes"]

    def test_a_wrong_turn_at_the_top_is_repaired(self) -> None:
        """The first chapter looks best; the second best holds the rest."""
        text = "# Tea\n\ngreen tea tea\n\n# Pots\n\n## Clay\n\ntea in clay\n"
        index = _built(_pieces(text))
        assert "Pots > Clay" not in _ways(SectionRetriever(index, branches=1).retrieve("tea"))
        assert _ways(SectionRetriever(index, branches=2).retrieve("tea")) == [
            "Tea",
            "Pots > Clay",
        ]

    def test_no_text_is_given_twice(self) -> None:
        text = "# Tea\n\ntea one\n\n## Green\n\ntea two\n\n### Mint\n\ntea three\n"
        result = SectionRetriever(_built(_pieces(text))).retrieve("tea")
        texts = [hit.doc.text for hit in result]
        assert sorted(texts) == ["# Tea\n\ntea one", "## Green\n\ntea two", "### Mint\n\ntea three"]

    def test_a_section_stays_together_in_its_own_order(self) -> None:
        body = "alpha one here. beta two here. gamma three here."
        docs = _pieces(f"# A\n\nx\n\n## B\n\n{body}\n", chunk_size=16, include_heading=False)
        hits = SectionRetriever(_built(docs)).retrieve("gamma").hits
        own = [d.text for d in docs if d.metadata["heading_path"] == ("A", "B")]
        assert len(own) > 2
        assert [h.doc.text for h in hits] == own
        assert len({h.score for h in hits}) == 1

    def test_a_heading_alone_is_no_answer_when_something_is_below(self) -> None:
        text = "# Install\n\n## Windows\n\nUse the launcher.\n\n## Empty\n"
        retriever = SectionRetriever(_built(_pieces(text)))
        ways = sorted(_ways(retriever.retrieve("install")))
        assert ways == ["Install > Empty", "Install > Windows"]

    def test_a_question_without_known_words_finds_nothing(self) -> None:
        retriever = SectionRetriever(_built(_pieces(GUIDE)))
        for query in ("zebra", "", "?!"):
            result = retriever.retrieve(query)
            assert result.hits == ()
            assert result.outcome.status is LegStatus.EMPTY

    def test_an_index_that_was_not_built_finds_nothing(self) -> None:
        result = SectionRetriever(RetrievalIndex(WORDS)).retrieve("pip")
        assert result.outcome.status is LegStatus.EMPTY

    def test_a_rebuilt_index_has_new_sections(self) -> None:
        index = _built(_pieces(GUIDE))
        retriever = SectionRetriever(index)
        assert _ways(retriever.retrieve("pip")) == ["Guide > Install"]
        index.build(_pieces("# New\n\nUse pip.\n"))
        assert _ways(retriever.retrieve("pip")) == ["New"]

    def test_the_same_question_gives_the_same_answer(self) -> None:
        docs = _pieces(GUIDE, "a.md") + _pieces(GUIDE, "b.md")
        first = SectionRetriever(_built(docs)).retrieve("use")
        second = SectionRetriever(_built(docs)).retrieve("use")
        assert [(h.doc.doc_id, h.score) for h in first] == [
            (h.doc.doc_id, h.score) for h in second
        ]
        assert first.hits[0].doc.input_path == "a.md"  # ties: what comes first

    def test_it_can_be_joined_with_the_search_by_words(self) -> None:
        index = _built(_pieces(GUIDE))
        fused = fuse_by_rank(
            [
                LexicalRetriever(index).retrieve("launcher", WORDS),
                SectionRetriever(index).retrieve("launcher", WORDS),
            ]
        )
        assert [c.leg for c in fused[0][2]] == [LegKind.LEXICAL, LegKind.GRAPH]
        json.dumps([c.to_dict() for c in fused[0][2]])


@pytest.fixture(name="large", scope="module")
def _large():
    docs = [
        CorpusDocument.create(
            "large.md",
            i,
            f"apple number {i}",
            metadata={
                "heading_path": [f"C{i // 100}", f"S{i}"],
                "heading_starts": [i // 100 * 2000, i * 20],
            },
        )
        for i in range(10_000)
    ]
    return _built(docs)


class TestSectionLimits:
    def test_ten_thousand_sections(self, large) -> None:
        assert len(derive_sections(large._documents)) == 1 + 100 + 10_000
        config = RetrievalConfig(match_mode="keyword", top_k=1000)
        hits = SectionRetriever(large, branches=9, max_sections=7).retrieve("apple", config)
        assert len(hits) == 7
        letters = SectionRetriever(large, max_sections=99, max_chars=40, branches=9)
        kept = letters.retrieve("apple", config).hits
        assert 0 < sum(len(h.doc.text) for h in kept) <= 40
        assert SectionRetriever(large).retrieve("9876").hits[0].way == "C98 > S9876"

    def test_top_k_is_a_limit_too(self, large) -> None:
        config = RetrievalConfig(match_mode="keyword", top_k=2)
        assert len(SectionRetriever(large).retrieve("apple", config)) == 2

    def test_a_piece_that_does_not_fit_is_left_out(self) -> None:
        text = f"# A\n\ntea {'x' * 90}\n\n# B\n\nblack tea\n"
        result = SectionRetriever(_built(_pieces(text)), max_chars=50).retrieve("tea")
        assert _ways(result) == ["B"]
        assert result.outcome.status is LegStatus.SUCCESS

    def test_the_limit_is_reached_exactly(self) -> None:
        docs = _pieces("# A\n\ntea\n")
        size = len(docs[0].text)
        assert len(SectionRetriever(_built(docs), max_chars=size).retrieve("tea")) == 1
        assert len(SectionRetriever(_built(docs), max_chars=None).retrieve("tea")) == 1

    def test_when_nothing_fits_the_outcome_says_so(self) -> None:
        """An empty answer would say that nothing was found."""
        result = SectionRetriever(_built(_pieces(GUIDE)), max_chars=3).retrieve("pip")
        assert result.hits == ()
        assert result.outcome.status is LegStatus.DEGRADED
        assert result.outcome.error.details == {"budget": "max_chars", "limit": 3}

    def test_the_least_points_of_the_configuration_hold(self) -> None:
        index = _built(_pieces(GUIDE))
        score = SectionRetriever(index).retrieve("launcher").hits[0].score
        for threshold, found in ((score, 1), (score * 1.01, 0)):
            config = RetrievalConfig(match_mode="keyword", keyword_threshold=threshold)
            assert len(SectionRetriever(index).retrieve("launcher", config)) == found

    def test_a_very_deep_document_ends(self) -> None:
        path = [f"h{i}" for i in range(5000)]
        doc = CorpusDocument.create("deep.md", 0, "tea", metadata={"heading_path": path})
        assert len(SectionRetriever(_built([doc])).retrieve("tea")) == 1

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"branches": 0}, ValueError),
            ({"max_sections": 0}, ValueError),
            ({"max_chars": 0}, ValueError),
            ({"title_weight": -1}, ValueError),
            ({"max_choose_calls": -1}, ValueError),
            ({"branches": True}, TypeError),
            ({"max_chars": 1.5}, TypeError),
            ({"title_weight": "1"}, TypeError),
            ({"choose": "best"}, TypeError),
        ],
        ids=str,
    )
    def test_a_wrong_option_is_refused(self, options, error) -> None:
        with pytest.raises(error, match=next(iter(options))):
            SectionRetriever(RetrievalIndex(WORDS), **options)


class TestDocumentsWithoutHeadings:
    TEXTS = ("tea and more tea", "coffee", "tea with milk", "water", "iced tea")

    def _plain(self):
        return [CorpusDocument.create(f"{i}.txt", 0, t) for i, t in enumerate(self.TEXTS)]

    def test_the_hits_are_those_of_the_search_by_words(self) -> None:
        index = _built(self._plain())
        for query in ("tea", "tea milk", "water coffee"):
            result = SectionRetriever(index, max_sections=1).retrieve(query)
            assert [(h.doc.doc_id, h.score) for h in result] == [
                (h.doc.doc_id, h.score) for h in index.search(query)
            ]
            assert {h.match_mode for h in result} == {"keyword"}
            assert set(_ways(result)) == {""}

    def test_the_outcome_says_so(self) -> None:
        outcome = SectionRetriever(_built(self._plain())).retrieve("tea").outcome
        assert (outcome.requested_backend, outcome.backend, outcome.fallback_reason) == (
            "sections",
            "keyword",
            "no_headings",
        )

    def test_both_kinds_together_say_it_at_each_hit(self) -> None:
        index = _built([*self._plain(), *_pieces("# Drinks\n\n## Tea\n\nGreen tea.\n")])
        result = SectionRetriever(index).retrieve("tea")
        assert {(h.match_mode, h.way) for h in result} == {
            ("sections", "Drinks > Tea"),
            ("keyword", ""),
        }
        assert [h.score for h in result] == sorted((h.score for h in result), reverse=True)
        assert result.outcome.backend == "sections"
        assert result.outcome.fallback_reason is None

    def test_a_better_piece_comes_before_a_section(self) -> None:
        plain = CorpusDocument.create("a.txt", 0, "tea tea tea")
        headed = _pieces("# Drinks\n\nwater, milk, juice and at last some tea\n")
        result = SectionRetriever(_built([*headed, plain])).retrieve("tea")
        assert _ways(result) == ["", "Drinks"]

    def test_text_before_the_first_heading_is_found(self) -> None:
        result = SectionRetriever(_built(_pieces("tea first\n\n# A\n\nx\n"))).retrieve("tea")
        assert [(h.way, h.match_mode) for h in result] == [("", "sections")]


class TestSectionsThatMayNotBeSeen:
    SECRET = "# Secret plan\n\npip pip pip\n\n## Codename\n\nlauncher words\n"

    def _index(self, documents):
        scope = SecurityFilter(Eq("input_path", "guide.md"))
        return _built(documents, security_filter=scope)

    def test_hidden_text_is_not_found(self) -> None:
        index = self._index([*_pieces(self.SECRET, "secret.md"), *_pieces(GUIDE)])
        for query in ("pip", "launcher words", "secret codename plan"):
            result = SectionRetriever(index).retrieve(query)
            assert {h.doc.input_path for h in result} <= {"guide.md"}

    def test_hidden_text_does_not_change_a_score(self) -> None:
        both = self._index([*_pieces(self.SECRET, "secret.md"), *_pieces(GUIDE)])
        alone = self._index(_pieces(GUIDE))
        for query in ("pip", "use the launcher", "words"):
            assert [
                (h.doc.doc_id, h.score) for h in SectionRetriever(both).retrieve(query)
            ] == [(h.doc.doc_id, h.score) for h in SectionRetriever(alone).retrieve(query)]

    def test_hidden_titles_are_not_shown_to_a_chooser(self) -> None:
        index = self._index([*_pieces(self.SECRET, "secret.md"), *_pieces(GUIDE)])
        seen = []

        def choose(query, sections):
            seen.extend(s.title for s in sections)
            return range(len(sections))

        SectionRetriever(index, choose=choose).retrieve("pip")
        assert seen == ["Guide", "Install", "Use", "Windows"]

    def test_a_filter_of_the_question_narrows(self) -> None:
        index = self._index([*_pieces(self.SECRET, "secret.md"), *_pieces(GUIDE)])
        narrow = SectionRetriever(index).retrieve("pip words", filter=Eq("chunk_index", 1))
        assert _ways(narrow) == ["Guide > Install"]
        assert narrow.outcome.filter_capability is not None
        wide = SectionRetriever(index).retrieve("pip", filter=Eq("input_path", "secret.md"))
        assert wide.hits == ()

    def test_a_filter_hides_the_other_titles_from_a_chooser(self) -> None:
        seen = []

        def choose(query, sections):
            seen.append([s.title for s in sections])
            return [0]

        index = _built(_pieces(GUIDE))
        SectionRetriever(index, choose=choose).retrieve("x", filter=Eq("chunk_index", 3))
        assert seen == [["Guide"], ["Use"]]


class TestChooser:
    """The place for a model that reads the titles."""

    @staticmethod
    def _by_title(*titles):
        def choose(query, sections):
            return [i for i, s in enumerate(sections) if s.title in titles]

        return choose

    def test_it_chooses_the_way_without_a_shared_word(self) -> None:
        choose = self._by_title("Guide", "Install", "Windows")
        result = SectionRetriever(_built(_pieces(GUIDE)), choose=choose).retrieve("zebra")
        assert _ways(result) == ["Guide > Install > Windows"]
        assert result.outcome.status is LegStatus.SUCCESS

    def test_it_can_end_in_a_chapter(self) -> None:
        choose = self._by_title("Guide", "Install")
        result = SectionRetriever(_built(_pieces(GUIDE)), choose=choose).retrieve("zebra")
        assert _ways(result) == ["Guide > Install"]

    def test_the_calls_are_limited_and_the_outcome_says_so(self) -> None:
        calls = []

        def choose(query, sections):
            calls.append(query)
            return [0]

        index = _built(_pieces(GUIDE))
        limited = SectionRetriever(index, choose=choose, max_choose_calls=1)
        result = limited.retrieve("launcher")
        assert calls == ["launcher"]
        assert _ways(result) == ["Guide > Install > Windows"]  # the rule went on
        assert result.outcome.status is LegStatus.DEGRADED
        assert result.outcome.error.details == {"budget": "max_choose_calls", "limit": 1}

    def test_the_last_call_is_not_a_limit(self) -> None:
        choose = self._by_title("Guide", "Install", "Windows")
        exact = SectionRetriever(_built(_pieces(GUIDE)), choose=choose, max_choose_calls=3)
        assert exact.retrieve("zebra").outcome.status is LegStatus.SUCCESS

    def test_several_documents_are_a_choice(self) -> None:
        index = _built([*_pieces(GUIDE, "a.md"), *_pieces(GUIDE, "b.md")])
        choose = self._by_title("b.md", "Guide", "Use")
        result = SectionRetriever(index, choose=choose).retrieve("zebra")
        assert [(h.doc.input_path, h.way) for h in result] == [("b.md", "Guide > Use")]

    def test_no_more_than_the_branches_are_followed(self) -> None:
        text = "".join(f"# T{i}\n\nwords\n\n" for i in range(6))
        index = _built(_pieces(text))
        choose = self._by_title(*(f"T{i}" for i in range(6)))
        result = SectionRetriever(index, choose=choose, branches=2).retrieve("zebra")
        assert _ways(result) == ["T0", "T1"]

    @pytest.mark.parametrize("answer", [[7], [-1], [0, 0], ["Guide"], [True], [0.0]], ids=repr)
    def test_a_wrong_answer_is_refused(self, answer) -> None:
        index = _built(_pieces(GUIDE))
        with pytest.raises(ValueError, match="choose must return"):
            SectionRetriever(index, choose=lambda q, s: answer).retrieve("pip")
