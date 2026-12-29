# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The MCP server gives a document only in the scope of its index."""

from __future__ import annotations

import pytest

from .._adapters import MCPCorpusServer, to_mcp_resources
from .._custom_hooks import CustomRetrievalIndex
from .._filters import Eq, Not, SecurityFilter
from .._similarity._similarity import RetrievalConfig, RetrievalIndex


class _Doc:
    def __init__(self, doc_id, collection_id, text):
        self.doc_id = doc_id
        self.collection_id = collection_id
        self.text = text
        self.normalized_text = None
        self.embedding = None


DOCS = [
    _Doc("a", "public", "quantum field notes"),
    _Doc("b", "private", "quantum plans"),
    _Doc("both", "private", "quantum draft"),
    _Doc("both", "public", "quantum paper"),
    _Doc("both", "public", "quantum paper, second part"),
]
PUBLIC = Eq("collection_id", "public")


def _server(expression=None, make=RetrievalIndex):
    scope = None if expression is None else SecurityFilter(expression)
    index = make(security_filter=scope)
    index.build(DOCS)
    return MCPCorpusServer(index)


def _texts(server, doc_id):
    found = server.handle_resource(doc_id)
    return None if found is None else found["text"]


@pytest.mark.parametrize("make", [RetrievalIndex, CustomRetrievalIndex])
@pytest.mark.parametrize(
    ("expression", "doc_id", "expected"),
    [
        (None, "a", "quantum field notes"),
        (None, "b", "quantum plans"),
        (None, "both", "quantum draft"),
        (None, "missing", None),
        (PUBLIC, "a", "quantum field notes"),
        (PUBLIC, "b", None),
        (PUBLIC, "both", "quantum paper"),
        (PUBLIC, "missing", None),
        (Not(PUBLIC), "a", None),
        (Not(PUBLIC), "both", "quantum draft"),
        (Eq("collection_id", "nobody"), "a", None),
    ],
)
def test_resource_is_read_in_the_scope(make, expression, doc_id, expected):
    assert _texts(_server(expression, make), doc_id) == expected


def test_resource_is_that_of_the_document():
    assert _server(PUBLIC).handle_resource("a") == to_mcp_resources(DOCS[:1])[0]


@pytest.mark.parametrize("expression", [None, PUBLIC, Not(PUBLIC)])
def test_search_and_resource_admit_the_same_documents(expression):
    server = _server(expression)
    config = RetrievalConfig(top_k=len(DOCS), match_mode="keyword")
    found = server.index.search("quantum", config=config)
    searched = {hit.doc.doc_id for hit in found}
    read = {d.doc_id for d in DOCS if server.handle_resource(d.doc_id) is not None}
    assert read == searched


def test_scope_holds_after_the_index_is_built_again():
    server = _server(PUBLIC)
    server.index.build([_Doc("a", "private", "quantum, now hidden")])
    assert server.handle_resource("a") is None


@pytest.mark.parametrize("make", [RetrievalIndex, CustomRetrievalIndex])
def test_an_index_names_its_scope(make):
    # scikitplot.mcp asks the index for it before it gives a document by its ID.
    scope = SecurityFilter(PUBLIC)
    assert make(security_filter=scope).security_filter is scope
    assert make().security_filter is None
