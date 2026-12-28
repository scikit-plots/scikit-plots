# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`scikitplot.corpus._sections`: the table of contents."""

from __future__ import annotations

import random

import pytest

from .._chunkers._structure import StructureChunker, StructureChunkerConfig
from .._graph import NodeKind, derive_graph
from .._hierarchy import DEFAULT_MAX_DEPTH, children, validate_hierarchy
from .._schema import CorpusDocument
from .._sections import Section, derive_sections

GUIDE = (
    "# Guide\n\nIntro words.\n\n## Install\n\nUse pip.\n\n### Windows\n\n"
    "Use the launcher.\n\n## Use\n\nCall it.\n"
)


def _docs(text: str, path: str = "guide.md", **config) -> list:
    chunker = StructureChunker(StructureChunkerConfig(**config))
    return [
        CorpusDocument.create(path, i, chunk.text, metadata=dict(chunk.metadata))
        for i, chunk in enumerate(chunker.chunk(text).chunks)
    ]


def _piece(index: int, path, source: str = "a.docx", **metadata):
    """A piece that says its path but not where the headings begin."""
    return CorpusDocument.create(
        source, index, f"text {index}", metadata={"heading_path": path, **metadata}
    )


def _shape(sections) -> list:
    """Depth, title and pieces of each section."""
    return [(len(s.path), s.title, s.positions) for s in sections]


class TestTree:
    def test_the_guide_is_a_tree(self) -> None:
        sections = derive_sections(_docs(GUIDE))
        assert _shape(sections) == [
            (0, "guide.md", ()),
            (1, "Guide", (0,)),
            (2, "Install", (1,)),
            (3, "Windows", (2,)),
            (2, "Use", (3,)),
        ]
        by_id = {s.doc_id: s for s in sections}
        above = [s.parent_doc_id and by_id[s.parent_doc_id].title for s in sections]
        assert above == [None, "guide.md", "Guide", "Install", "Guide"]
        assert [s.level for s in sections] == [None, 1, 2, 3, 2]

    def test_the_hierarchy_functions_take_sections(self) -> None:
        sections = derive_sections(_docs(GUIDE))
        assert validate_hierarchy(sections).ok
        assert [s.title for s in children(sections, sections[1].doc_id)] == [
            "Install",
            "Use",
        ]

    def test_two_sections_with_one_title_are_two(self) -> None:
        text = "# A\n\n## Notes\n\nfirst\n\n## Other\n\nx\n\n## Notes\n\nsecond\n"
        docs = _docs(text)
        notes = [s for s in derive_sections(docs) if s.title == "Notes"]
        assert [docs[p].text for s in notes for p in s.positions] == [
            "## Notes\n\nfirst",
            "## Notes\n\nsecond",
        ]
        assert len({s.doc_id for s in notes}) == len(notes) == 2

    def test_two_neighbours_with_one_title_are_two(self) -> None:
        docs = _docs("# A\n\n## Notes\n\nfirst\n\n## Notes\n\nsecond\n")
        assert [t for _, t, _ in _shape(derive_sections(docs))].count("Notes") == 2

    def test_a_long_section_stays_one(self) -> None:
        docs = _docs("# A\n\n" + "Some words here. " * 40, chunk_size=100)
        assert len(docs) > 3
        assert _shape(derive_sections(docs))[1:] == [(1, "A", tuple(range(len(docs))))]

    def test_levels_that_jump_and_text_before_the_first_heading(self) -> None:
        text = "before\n\n### Deep\n\nd\n\n# Top\n\nt\n\n### Jump\n\nj\n"
        sections = derive_sections(_docs(text))
        assert _shape(sections) == [
            (0, "guide.md", (0,)),
            (1, "Deep", (1,)),
            (1, "Top", (2,)),
            (2, "Jump", (3,)),
        ]
        assert [s.level for s in sections] == [None, 3, 1, 3]

    def test_a_document_without_headings_is_one_section(self) -> None:
        docs = [CorpusDocument.create("a.txt", i, "words") for i in range(3)]
        assert _shape(derive_sections(docs)) == [(0, "a.txt", (0, 1, 2))]

    def test_nothing_gives_nothing(self) -> None:
        assert derive_sections([]) == ()

    def test_sources_are_apart_and_the_order_of_the_pieces_does_not_matter(self) -> None:
        docs = _docs(GUIDE, "a.md") + _docs(GUIDE, "b.md")
        order = list(range(len(docs)))
        random.Random(3).shuffle(order)
        mixed = derive_sections([docs[i] for i in order])
        texts = {
            (s.doc_id, tuple(docs[order[p]].text for p in s.positions)) for s in mixed
        }
        assert texts == {
            (s.doc_id, tuple(docs[p].text for p in s.positions))
            for s in derive_sections(docs)
        }

    def test_a_very_deep_path_is_cut_and_stays_valid(self) -> None:
        deep = [f"h{i}" for i in range(DEFAULT_MAX_DEPTH * 20)]
        docs = [_piece(0, deep), _piece(1, [*deep[:-1], "other"]), _piece(2, ["h0"])]
        sections = derive_sections(docs)
        assert validate_hierarchy(sections).ok
        assert max(len(s.path) for s in sections) == DEFAULT_MAX_DEPTH
        assert sections[-1].positions == (0, 1)
        # The level belongs to a heading below the cut, so it is not this one's.
        assert derive_sections([_piece(0, deep, section_level=9)])[-1].level is None


class TestPiecesThatDoNotSayWhereTheyBegin:
    """``OfficeReader`` records the path alone."""

    def test_a_path_that_comes_back_is_a_new_section(self) -> None:
        docs = [_piece(0, ["N"]), _piece(1, ["O"]), _piece(2, ["N"]), _piece(3, ["N"])]
        assert _shape(derive_sections(docs))[1:] == [
            (1, "N", (0,)),
            (1, "O", (1,)),
            (1, "N", (2, 3)),
        ]

    def test_going_back_to_the_chapter_is_the_same_chapter(self) -> None:
        docs = [_piece(0, ["A"]), _piece(1, ["A", "B"]), _piece(2, ["A"])]
        assert _shape(derive_sections(docs))[1:] == [(1, "A", (0, 2)), (2, "B", (1,))]

    @pytest.mark.parametrize("starts", [[0], [0, 4, 9], [0, True], ["0", "4"], 7, None])
    def test_places_that_do_not_fit_the_path_say_nothing(self, starts) -> None:
        docs = [
            _piece(0, ["A", "B"], heading_starts=[0, 4]),
            _piece(1, ["A", "B"], heading_starts=starts),
            _piece(2, ["A", "B"], heading_starts=starts),
        ]
        # Nothing says that chapter A goes on, so both begin again.
        assert _shape(derive_sections(docs))[1:] == [
            (1, "A", ()),
            (2, "B", (0,)),
            (1, "A", ()),
            (2, "B", (1, 2)),
        ]

    def test_the_level_of_an_office_heading(self) -> None:
        assert derive_sections([_piece(0, ["A"], heading_level=2)])[1].level == 2
        assert derive_sections([_piece(0, ["A"], heading_level=True)])[1].level is None


@pytest.mark.parametrize("seed", range(40))
def test_random_headings_give_each_piece_one_section(seed) -> None:
    rng = random.Random(seed)
    lines, headings = [], 0
    if rng.random() < 0.5:
        lines.append("text before")
    for number in range(rng.randint(1, 40)):
        if rng.random() < 0.6:
            lines.append("#" * rng.randint(1, 6) + " " + rng.choice(["A", "B", "Notes"]))
            headings += 1
        else:
            lines.append(f"words {number}")
    docs = _docs("\n\n".join(lines) + "\n", chunk_size=rng.choice([20, 1000]))
    sections = derive_sections(docs)

    placed = [p for s in sections for p in s.positions]
    assert placed == list(range(len(docs)))  # each once, and in document order
    assert len(sections) == 1 + headings
    for section in sections:
        for position in section.positions:
            assert docs[position].metadata["heading_path"] == section.path
    assert validate_hierarchy(sections).ok
    assert len({s.doc_id for s in sections}) == len(sections)


def test_the_graph_has_the_same_outline() -> None:
    text = GUIDE + "\n## Use\n\nCall it again.\n"
    docs = _docs(text)
    graph = derive_graph(docs)
    sections = [s for s in derive_sections(docs) if s.path]
    nodes = [n for n in graph._nodes.values() if n.kind is NodeKind.HEADING]
    assert [(n.node_id, n.label) for n in nodes] == [(s.doc_id, s.title) for s in sections]
    for section in sections:
        below = {e.target for e in graph.neighbors(section.doc_id) if e.relation == "contains"}
        parts = {s.doc_id for s in sections if s.parent_doc_id == section.doc_id}
        assert below == parts | {docs[p].doc_id for p in section.positions}


def test_a_section_can_be_compared_and_kept_in_a_set() -> None:
    first, second = derive_sections(_docs(GUIDE)), derive_sections(_docs(GUIDE))
    assert first == second
    assert len({*first, *second}) == len(first)
    assert isinstance(first[0], Section)
