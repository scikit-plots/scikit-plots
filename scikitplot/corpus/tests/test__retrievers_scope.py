# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The retriever legs honour the index's security filter."""

from __future__ import annotations

import pytest

from .._filters import Eq, SecurityFilter
from .._retrievers import DenseRetriever, LexicalRetriever
from .._similarity._similarity import RetrievalConfig, RetrievalIndex


class _Doc:
    def __init__(self, doc_id, collection_id, text, embedding):
        self.doc_id = doc_id
        self.collection_id = collection_id
        self.text = text
        self.normalized_text = None
        self.embedding = embedding


DOCS = [
    _Doc("public", "public", "quantum field notes", [1.0, 0.0]),
    _Doc("secret", "private", "quantum quantum secret", [1.0, 0.1]),
]
KEYWORD = RetrievalConfig(top_k=5, match_mode="keyword")


def _index(allow=None, docs=DOCS):
    scope = None if allow is None else SecurityFilter(Eq("collection_id", allow))
    index = RetrievalIndex(security_filter=scope)
    index.build(docs)
    return index


def _legs(index):
    lexical = LexicalRetriever(index).retrieve("quantum", KEYWORD)
    dense = DenseRetriever(index).retrieve(
        "quantum", KEYWORD, query_embedding=[1.0, 0.0]
    )
    return lexical, dense


@pytest.mark.parametrize(
    ("allow", "expected"),
    [
        ("public", {"public"}),
        ("nothing", set()),
        (None, {"public", "secret"}),
    ],
)
def test_legs_return_only_the_scope(allow, expected):
    for leg in _legs(_index(allow)):
        assert {hit.doc.doc_id for hit in leg} == expected


@pytest.mark.parametrize("allow", ["public", "nothing", None])
def test_legs_return_what_search_returns(allow):
    index = _index(allow)
    semantic = RetrievalConfig(top_k=5, match_mode="semantic")
    searched = (
        index.search("quantum", config=KEYWORD),
        index.search("quantum", config=semantic, query_embedding=[1.0, 0.0]),
    )
    for leg, found in zip(_legs(index), searched):
        assert [(h.doc.doc_id, h.score) for h in leg] == [
            (h.doc.doc_id, h.score) for h in found
        ]


def test_hidden_documents_do_not_change_bm25_scores():
    scoped = LexicalRetriever(_index("public")).retrieve("quantum", KEYWORD)
    alone = LexicalRetriever(_index(docs=DOCS[:1])).retrieve("quantum", KEYWORD)
    assert [h.score for h in scoped] == pytest.approx([h.score for h in alone])


def test_strict_primitive_is_scoped():
    hits = _index("public")._search_strict("quantum", KEYWORD)
    assert [h.doc.doc_id for h in hits] == ["public"]
