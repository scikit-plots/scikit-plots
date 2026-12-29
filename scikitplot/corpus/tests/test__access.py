# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""What a client of a served corpus may see, and how much of it."""

from __future__ import annotations

import dataclasses
import itertools
import json

import pytest

from .._access import AccessPolicy, AccessPolicyTemplate, access_policy
from .._adapters import MCPCorpusServer, to_mcp_resources, to_mcp_tool_result
from .._custom_hooks import CustomRetrievalIndex
from .._filters import (
    And,
    Eq,
    In,
    Not,
    NotIn,
    Or,
    SecurityFilter,
    filter_to_dict,
)
from .._schema import CorpusDocument
from .._similarity._similarity import RetrievalIndex

PRESETS = ("open", "relaxed", "standard", "strict", "locked")
RED = Eq("collection_id", "red")
MODES = ("strict", "keyword", "semantic", "hybrid")


def _doc(number, team, text=None, **fields):
    return CorpusDocument.create(
        input_path=f"{team}-{number}.txt",
        chunk_index=number,
        text=text or f"quantum note {number} of {team}",
        collection_id=team,
        source_title=f"Title {number}",
        page_number=number,
        source_author="Ada",
        **fields,
    )


DOCS = [
    _doc(1, "red", metadata={"room": "R1", "input_path": "never shown"}),
    _doc(2, "red"),
    _doc(3, "blue"),
]


def _index(security=None, docs=DOCS, make=RetrievalIndex):
    scope = None if security is None else SecurityFilter(security)
    index = make(security_filter=scope)
    index.build(docs)
    return index


def _server(policy=None, **options):
    return MCPCorpusServer(_index(**options), policy=policy)


def _search(server, query="quantum", **options):
    return server.handle_search(query, match_mode="keyword", **options)


def _ids(result):
    return [item["annotations"]["doc_id"] for item in result["content"]]


# --------------------------------------------------------------- the settings


@pytest.mark.parametrize("name", PRESETS)
def test_a_preset_has_its_name_and_survives_json(name):
    policy = access_policy(name)
    assert policy.name == name
    assert policy == getattr(AccessPolicy, name)()
    assert AccessPolicy.from_config(json.loads(json.dumps(policy.to_dict()))) == policy
    assert hash(policy) == hash(access_policy(f" {name.upper()} "))


def _is_as_strict(policy, other):
    """Whether ``policy`` allows nothing that ``other`` does not allow."""
    fields = {*DOC_FIELDS, "metadata.room"}
    return (
        all(other.allows_field(f) for f in fields if policy.allows_field(f))
        and policy.require_scope >= other.require_scope
        and policy.allow_text <= other.allow_text
        and policy.allow_read_by_id <= other.allow_read_by_id
        and all(
            other.allows_match_mode(m) for m in MODES if policy.allows_match_mode(m)
        )
        and all(
            getattr(other, key) is None
            or (getattr(policy, key) or 10**9) <= getattr(other, key)
            for key in ("max_results", "max_query_chars", "max_text_chars")
        )
    )


DOC_FIELDS = {
    f.name for f in dataclasses.fields(CorpusDocument) if f.name != "metadata"
}


@pytest.mark.parametrize(("light", "strict"), list(itertools.combinations(PRESETS, 2)))
def test_each_preset_is_stricter_than_the_one_before(light, strict):
    light, strict = access_policy(light), access_policy(strict)
    assert _is_as_strict(strict, light)
    assert not _is_as_strict(light, strict)


def test_none_of_the_fields_to_cite_is_unknown():
    assert AccessPolicy.standard().allow_fields <= DOC_FIELDS


@pytest.mark.parametrize(
    ("changes", "error", "words"),
    [
        ({"max_result": 5}, ValueError, "max_result"),
        ({"max_results": 0}, ValueError, ">= 1"),
        ({"max_results": True}, TypeError, "int or None"),
        ({"max_text_chars": 1.5}, TypeError, "int or None"),
        ({"max_query_chars": "9"}, TypeError, "int or None"),
        ({"allow_text": "false"}, TypeError, "bool"),
        ({"require_scope": 1}, TypeError, "bool"),
        ({"allow_read_by_id": None}, TypeError, "bool"),
        ({"deny_fields": ["input_pth"]}, ValueError, "input_pth"),
        ({"deny_fields": "input_path"}, TypeError, "list of field names"),
        ({"deny_fields": None}, TypeError, "list of field names"),
        ({"deny_fields": ["text"]}, ValueError, "allow_text"),
        ({"deny_fields": ["doc_id"]}, ValueError, "doc_id"),
        ({"allow_fields": ["metadata."]}, ValueError, "key"),
        ({"allow_fields": ["normalized_text"]}, ValueError, "allow_text"),
        ({"allow_fields": {"url": True}}, TypeError, "list of field names"),
        ({"allow_match_modes": ["exact"]}, ValueError, "exact"),
        ({"allow_match_modes": []}, ValueError, "no match mode"),
        ({"allow_match_modes": "keyword"}, TypeError, "list of match modes"),
        ({"scope": {"op": "eq"}}, ValueError, "keys"),
        ({"scope": {"op": "and", "args": []}}, ValueError, "empty 'and'"),
        ({"scope": {"op": "or", "args": []}}, ValueError, "empty 'or'"),
        (
            {"scope": {"op": "and", "args": [filter_to_dict(RED), filter_to_dict(Or())]}},
            ValueError,
            "empty 'or'",
        ),
        (
            {"scope": {"op": "not", "arg": {"op": "or", "args": []}}},
            ValueError,
            "empty 'or'",
        ),
        ({"scope": "red"}, TypeError, "filter"),
        ({"name": " "}, ValueError, "name"),
        ({"preset": "light"}, ValueError, "expected one of"),
        ({"preset": None}, ValueError, "expected one of"),
    ],
)
def test_a_mistake_is_an_error(changes, error, words):
    with pytest.raises(error, match=words):
        AccessPolicy.from_config(changes)


@pytest.mark.parametrize("value", [5, ["strict"], b"strict", True])
def test_what_stands_for_no_policy_is_refused(value):
    with pytest.raises(TypeError, match="access policy"):
        access_policy(value)
    with pytest.raises(TypeError, match="mapping"):
        AccessPolicy.from_config(value)


def test_a_changed_preset_does_not_keep_its_name():
    strict = AccessPolicy.strict()
    changed = strict.with_overrides(max_results=99)
    assert changed.name == "strict+custom"
    assert changed.with_overrides(max_results=98).name == "strict+custom"
    assert strict.with_overrides(max_results=10) == strict
    assert strict.with_overrides(name="team", max_results=9).name == "team"
    assert AccessPolicy(max_results=9).name == "custom"


def test_none_takes_a_limit_away():
    config = {"preset": "strict", "max_results": None, "allow_fields": None}
    policy = AccessPolicy.from_config(config)
    assert policy.max_results is None
    assert policy.allows_field("url")
    assert not policy.allows_field("input_path")  # still denied


def test_a_policy_cannot_be_changed_from_outside():
    fields, scope = ["url"], filter_to_dict(RED)
    policy = AccessPolicy(allow_fields=fields, scope=scope)
    fields.append("input_path")
    scope["value"] = "blue"
    assert policy.allow_fields == {"url"}
    assert policy.scope == RED
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.max_results = 5


# --------------------------------------------------------------- two policies


@pytest.mark.parametrize(("one", "two"), list(itertools.product(PRESETS, repeat=2)))
def test_two_policies_allow_only_what_both_allow(one, two):
    one, two = access_policy(one), access_policy(two)
    both = one.combine(two)
    assert _is_as_strict(both, one)
    assert _is_as_strict(both, two)
    assert both.to_dict() == {**two.combine(one).to_dict(), "name": both.name}
    assert one.combine(one) == one


def test_two_scopes_hold_together():
    policy = AccessPolicy(scope=RED).combine(AccessPolicy(scope=Eq("page_number", 2)))
    assert _ids(_search(_server(policy))) == [DOCS[1].doc_id]
    assert AccessPolicy(scope=RED).combine(AccessPolicy()).scope == RED
    assert AccessPolicy().combine(AccessPolicy(scope=RED)).scope == RED


def test_fields_of_two_policies():
    one = AccessPolicy(allow_fields=["url", "doi"], deny_fields=["isbn"])
    two = AccessPolicy(allow_fields=["doi", "isbn"], deny_fields=["url"])
    both = one.combine(two)
    assert both.allow_fields == {"doi"}
    assert both.deny_fields == {"isbn", "url"}


def test_combine_needs_a_policy():
    with pytest.raises(TypeError, match="str"):
        AccessPolicy().combine("strict")


# --------------------------------------------------------------- the server


def test_open_gives_what_the_functions_give():
    server = _server()
    assert server.policy == AccessPolicy.open()
    expected = to_mcp_tool_result([DOCS[0], DOCS[1], DOCS[2]])
    found = _search(server)
    assert sorted(found["content"], key=str) == sorted(expected["content"], key=str)
    assert found["isError"] is False
    assert server.handle_resource(DOCS[0].doc_id) == to_mcp_resources(DOCS[:1])[0]
    properties = server.list_tools()[0]["inputSchema"]["properties"]
    assert set(properties["query"]) == {"type", "description"}
    assert set(properties["top_k"]) == {"type", "description", "default"}


@pytest.mark.parametrize("make", [RetrievalIndex, CustomRetrievalIndex])
def test_the_scope_of_a_policy(make):
    server = _server(AccessPolicy(scope=RED), make=make)
    assert set(_ids(_search(server))) == {DOCS[0].doc_id, DOCS[1].doc_id}
    assert server.handle_resource(DOCS[0].doc_id) is not None
    assert server.handle_resource(DOCS[2].doc_id) is None


def test_a_policy_never_opens_what_the_index_hides():
    everything = In("collection_id", ["red", "blue"])
    server = _server(AccessPolicy(scope=everything), security=RED)
    assert DOCS[2].doc_id not in _ids(_search(server))
    assert server.handle_resource(DOCS[2].doc_id) is None


@pytest.mark.parametrize("make", [RetrievalIndex, CustomRetrievalIndex])
@pytest.mark.parametrize("name", ["strict", "locked"])
def test_a_strict_policy_needs_a_scope(name, make):
    with pytest.raises(ValueError, match="needs a scope"):
        _server(name, make=make)
    assert _search(_server(name, security=RED, make=make))["content"]
    scoped = access_policy(name).with_overrides(scope=RED)
    assert _search(_server(scoped, make=make))["content"]


@pytest.mark.parametrize("name", ["strict", "locked"])
def test_no_text_can_be_guessed_letter_by_letter(name):
    server = _server(name, security=RED)
    for part in ("quantum", "quan", "note 1 of r"):
        refused = server.handle_search(part, match_mode="strict")
        assert refused["isError"] is True
        assert "match mode" in refused["content"][0]["text"]
    assert _search(server, "quan")["content"] == []  # no part of a word
    assert len(_search(server, "quantum")["content"]) == 2  # a whole word, as documented
    schema = server.list_tools()[0]["inputSchema"]["properties"]["match_mode"]
    assert schema["enum"] == ["keyword", "semantic", "hybrid"]
    assert schema["default"] == "hybrid"


def test_the_match_modes_of_a_policy():
    server = _server(AccessPolicy(allow_match_modes=["strict", "keyword"]))
    schema = server.list_tools()[0]["inputSchema"]["properties"]["match_mode"]
    assert (schema["enum"], schema["default"]) == (["strict", "keyword"], "strict")
    # Without a wish the client gets the mode that the tool names as default.
    assert len(server.handle_search("uantu")["content"]) == 3
    assert server.handle_search("quantum", match_mode="hybrid")["isError"] is True
    for wrong in ("other", "STRICT", ["strict"], {"mode": "strict"}, 5):
        refused = server.handle_search("quantum", match_mode=wrong)
        assert refused["isError"] is True
        assert "Use one of: strict, keyword." in refused["content"][0]["text"]


@pytest.mark.parametrize(
    ("modes", "words"),
    [
        (None, "Supports strict, keyword, semantic, and hybrid match modes."),
        (["hybrid", "keyword"], "Supports keyword and hybrid match modes."),
        (["keyword"], "Supports the keyword match mode."),
    ],
)
def test_the_tool_describes_only_what_is_allowed(modes, words):
    server = _server(AccessPolicy(allow_match_modes=modes))
    assert server.list_tools()[0]["description"].endswith(f" {words}")


def test_without_a_policy_every_match_mode_is_offered():
    server = _server()
    schema = server.list_tools()[0]["inputSchema"]["properties"]["match_mode"]
    assert schema == {"type": "string", "enum": list(MODES), "default": "hybrid"}
    assert server.handle_search("quantum") == server.handle_search(
        "quantum", match_mode="hybrid"
    )
    with pytest.raises(ValueError, match="match_mode"):
        server.handle_search("quantum", match_mode="other")


def test_match_modes_of_two_policies():
    one = AccessPolicy(allow_match_modes=["strict", "keyword"])
    both = one.combine(AccessPolicy.strict())
    assert both.allow_match_modes == {"keyword"}
    assert one.combine(AccessPolicy()).allow_match_modes == one.allow_match_modes
    with pytest.raises(ValueError, match="no match mode"):
        AccessPolicy(allow_match_modes=["strict"]).combine(AccessPolicy.strict())


EVERYTHING = [
    And(),
    Not(Or()),
    And(And(), And()),
    Or(RED, And()),
    NotIn("collection_id", []),
    Not(In("collection_id", [])),
]


@pytest.mark.parametrize("make", [RetrievalIndex, CustomRetrievalIndex])
@pytest.mark.parametrize("everything", EVERYTHING, ids=repr)
@pytest.mark.parametrize("name", ["strict", "locked"])
def test_a_scope_that_admits_everything_is_no_scope(name, everything, make):
    with pytest.raises(ValueError, match="needs a scope"):
        _server(name, security=everything, make=make)
    scoped = access_policy(name).with_overrides(scope=RED)
    assert _search(_server(scoped, security=everything, make=make))["content"]


def test_an_empty_list_of_the_denied_is_no_scope():
    denied = {"op": "not_in", "field": "collection_id", "values": "$denied"}
    template = AccessPolicyTemplate({"preset": "strict", "scope": denied})
    with pytest.raises(ValueError, match="needs a scope"):
        _server(template.bind(denied=[]))
    # The index has a real scope: that is enough.
    assert _search(_server(template.bind(denied=[]), security=RED))["content"]
    assert _search(_server(template.bind(denied=["blue"])))["content"]


@pytest.mark.parametrize(
    "scope", [In("collection_id", []), Not(And(RED)), Or(RED), And(RED, Not(In("doi", [])))]
)
def test_a_scope_that_admits_less_is_a_scope(scope):
    assert _server(AccessPolicy.strict().with_overrides(scope=scope))


def test_fields_that_are_hidden_are_nowhere_in_the_answer():
    server = _server("relaxed")
    answers = [_search(server), server.handle_resource(DOCS[0].doc_id)]
    assert "red-1.txt" not in str(answers)
    assert "never shown" not in str(answers)  # a key of the metadata, same name
    assert "R1" in str(answers)
    assert "input_path" not in answers[0]["content"][0]["annotations"]


def test_a_title_is_missing_and_the_file_name_is_hidden():
    doc = CorpusDocument.create(input_path="secret.txt", chunk_index=0, text="quantum")
    found = _server("relaxed", docs=[doc]).handle_resource(doc.doc_id)
    assert found["name"] == doc.doc_id
    assert _server(docs=[doc]).handle_resource(doc.doc_id)["name"] == "secret.txt"


def test_metadata_is_named_key_by_key():
    allowed = AccessPolicy(allow_fields=["metadata.room"])
    found = _server(allowed).handle_resource(DOCS[0].doc_id)
    assert found["metadata"] == {"doc_id": DOCS[0].doc_id, "room": "R1"}
    denied = AccessPolicy(deny_fields=["metadata.room"])
    assert "R1" not in str(_server(denied).handle_resource(DOCS[0].doc_id))


def test_a_key_of_the_metadata_does_not_pass_as_a_field():
    # The document has no DOI. Its own metadata has a key of that name.
    doc = _doc(1, "red", metadata={"doi": "internal"})
    policy = AccessPolicy(allow_fields=["doi"])
    assert "internal" not in str(_server(policy, docs=[doc]).handle_resource(doc.doc_id))


def test_denied_is_stronger_than_allowed():
    fields = ["url", "doi", "metadata.room", "metadata.floor"]
    policy = AccessPolicy(allow_fields=fields, deny_fields=["doi", "metadata.room"])
    assert [f for f in fields if policy.allows_field(f)] == ["url", "metadata.floor"]


def test_a_denied_name_holds_for_the_metadata_too():
    doc = _doc(1, "red", metadata={"doi": "internal", "room": "R1"})
    policy = AccessPolicy(deny_fields=["doi"])
    found = _server(policy, docs=[doc]).handle_resource(doc.doc_id)["metadata"]
    assert "doi" not in found
    assert found["room"] == "R1"


def test_standard_shows_no_metadata():
    found = _server("standard").handle_resource(DOCS[0].doc_id)
    assert found["metadata"]["source_title"] == "Title 1"
    assert "R1" not in str(found)
    assert "collection_id" not in found["metadata"]


def test_a_long_text_is_cut_and_the_answer_says_so():
    docs = [_doc(1, "red", "quantum 12345"), _doc(2, "red", "quantum 1234")]
    server = _server(AccessPolicy(max_text_chars=12), docs=docs)
    found = {i["annotations"]["doc_id"]: i for i in _search(server)["content"]}
    long, short = (found[d.doc_id] for d in docs)
    assert long["text"] == "quantum 1234"
    assert long["annotations"]["truncated"] is True
    assert short["text"] == "quantum 1234"
    assert "truncated" not in short["annotations"]
    read = server.handle_resource(docs[0].doc_id)
    assert read["text"] == "quantum 1234"
    assert read["metadata"]["truncated"] is True


def test_no_text_is_no_text():
    policy = AccessPolicy(allow_text=False, max_text_chars=3)
    server = _server(policy)
    assert "quantum" not in str(_search(server))
    assert "quantum" not in str(server.handle_resource(DOCS[0].doc_id))
    assert server.handle_resource(DOCS[0].doc_id)["text"] == "Title 1"
    untitled = policy.with_overrides(allow_fields=[])
    found = _server(untitled).handle_resource(DOCS[0].doc_id)
    assert found["text"] == found["name"] == DOCS[0].doc_id


def test_no_reading_by_id():
    for policy in (AccessPolicy(allow_read_by_id=False), "strict", "locked"):
        server = _server(policy, security=RED)
        assert server.handle_resource(DOCS[0].doc_id) is None
        assert _search(server)["content"]


@pytest.mark.parametrize(("wish", "given"), [(1, 1), (2, 2), (3, 2), (10**9, 2)])
def test_the_number_of_results(wish, given):
    server = _server(AccessPolicy(max_results=2))
    assert len(_search(server, top_k=wish)["content"]) == given


def test_a_scorer_of_the_user_cannot_pass_the_number_of_results():
    index = CustomRetrievalIndex(custom_scorer_fn=_every_document)
    index.build(DOCS)
    server = MCPCorpusServer(index, policy=AccessPolicy(max_results=2))
    assert len(_search(server)["content"]) == 2


def _every_document(query, documents, config):
    from types import SimpleNamespace

    return [SimpleNamespace(doc=doc) for doc in documents]


def test_a_long_question_is_refused_before_any_work():
    asked = []
    policy = AccessPolicy(max_query_chars=7)
    server = MCPCorpusServer(_index(), asked.append, policy=policy)
    refused = server.handle_search("quantum?", match_mode="keyword")
    assert refused["isError"] is True
    assert "7 characters" in refused["content"][0]["text"]
    assert asked == []
    assert _search(server)["isError"] is False
    assert asked == ["quantum"]


def test_the_tool_names_the_limits():
    server = _server(AccessPolicy(max_results=5, max_query_chars=9))
    properties = server.list_tools()[0]["inputSchema"]["properties"]
    assert properties["top_k"]["maximum"] == properties["top_k"]["default"] == 5
    assert properties["query"]["maxLength"] == 9
    wide = _server(AccessPolicy(max_results=50)).list_tools()[0]["inputSchema"]
    assert wide["properties"]["top_k"]["default"] == 10


def test_a_restricted_server_only_loses_rights():
    server = _server("standard")
    user = server.restricted(AccessPolicy(scope=RED, max_results=1))
    assert user.index is server.index
    assert (user.policy.max_results, user.policy.max_query_chars) == (1, 2000)
    assert user.handle_resource(DOCS[2].doc_id) is None
    assert server.handle_resource(DOCS[2].doc_id) is not None  # not changed
    assert user.restricted("open").policy.max_results == 1
    with pytest.raises(AttributeError):
        user.policy = AccessPolicy.open()


def test_a_restricted_server_keeps_its_name_and_embedder():
    server = MCPCorpusServer(_index(), len, "library")
    user = server.restricted("relaxed")
    assert (user.server_name, user.embedding_fn) == ("library", len)


def test_the_builder_passes_the_policy(tmp_path):
    from .._corpus_builder import BuilderConfig, CorpusBuilder

    (tmp_path / "a.txt").write_text("Quantum field notes.", encoding="utf-8")
    builder = CorpusBuilder(BuilderConfig(build_index=True))
    builder.build(tmp_path / "a.txt")
    assert builder.to_mcp_server().policy == AccessPolicy.open()
    server = builder.to_mcp_server(policy="relaxed")
    assert server.policy == AccessPolicy.relaxed()
    assert "a.txt" not in str(_search(server))


# --------------------------------------------------------------- the template

TEAMS = {
    "preset": "standard",
    "scope": {"op": "in", "field": "collection_id", "values": "$teams"},
    "max_results": "$most",
}


def test_a_template_makes_one_policy_per_user():
    template = AccessPolicyTemplate(TEAMS)
    assert template.parameters == ("most", "teams")
    red = template.bind(teams=["red"], most=5)
    blue = template.bind(teams=("blue",), most=1)
    assert red.scope == In("collection_id", ["red"])
    assert (red.max_results, blue.max_results) == (5, 1)
    assert _ids(_search(_server(blue))) == [DOCS[2].doc_id]
    assert template.bind(teams=["red"], most=5) == red  # the same again


@pytest.mark.parametrize(
    ("values", "words"),
    [
        ({"teams": ["red"]}, "most"),
        ({"teams": ["red"], "most": 1, "team": "x"}, "team"),
        ({"teams": None, "most": 1}, "None"),
        ({"teams": ["red", None], "most": 1}, "None"),
        ({"teams": [["red"]], "most": 1}, "scalar"),
        ({"teams": {"op": "exists"}, "most": 1}, "scalar"),
        ({"teams": "red", "most": 1}, "list"),
    ],
)
def test_a_wrong_value_never_opens_a_policy(values, words):
    with pytest.raises(ValueError, match=words):
        AccessPolicyTemplate(TEAMS).bind(**values)


def test_a_limit_from_outside_is_checked_too():
    with pytest.raises(TypeError, match="max_results"):
        AccessPolicyTemplate(TEAMS).bind(teams=["red"], most="5")


def test_no_team_is_no_document():
    policy = AccessPolicyTemplate(TEAMS).bind(teams=[], most=5)
    assert _search(_server(policy))["content"] == []
    assert _server(policy).handle_resource(DOCS[0].doc_id) is None


def test_a_value_stays_a_value():
    scope = {"op": "eq", "field": "collection_id", "value": "$team"}
    template = AccessPolicyTemplate({"scope": scope})
    text = '$other", "op": "exists'
    assert template.bind(team=text).scope == Eq("collection_id", text)


@pytest.mark.parametrize(
    ("config", "words"),
    [
        ({"scope": "$scope"}, "scope"),
        ({"preset": "$preset"}, "preset"),
        ({"scope": {"op": "$op", "field": "url", "value": "x"}}, "op"),
        ({"scope": {"op": "eq", "field": "$field", "value": "x"}}, "field"),
        ({"scope": {"op": "and", "args": ["$clause"]}}, "args"),
        ({"scope": {"op": "eq", "field": "url", "value": "$5"}}, "dollar|'\\$'"),
        ({"max_result": "$most"}, "max_result"),
        ({"scope": {"op": "in", "field": "team", "values": "$t"}}, "team"),
    ],
)
def test_a_wrong_template_is_refused_before_any_user(config, words):
    with pytest.raises(ValueError, match=words):
        AccessPolicyTemplate(config)


def test_a_template_needs_a_mapping():
    with pytest.raises(TypeError, match="mapping"):
        AccessPolicyTemplate("strict")


def test_parameters_can_stand_for_every_kind_of_value():
    template = AccessPolicyTemplate(
        {
            "allow_text": "$paid",
            "allow_fields": "$fields",
            "deny_fields": ["input_path", "$hidden"],
            "allow_match_modes": "$modes",
            "scope": {
                "op": "and",
                "args": [
                    {"op": "in", "field": "language", "values": ["en", "$language"]},
                    {"op": "range", "field": "page_number", "lo": 1, "hi": "$pages"},
                    {"op": "eq", "field": "metadata.price", "value": "$$5"},
                ],
            },
        }
    )
    assert template.parameters == ("fields", "hidden", "language", "modes", "pages", "paid")
    policy = template.bind(
        fields={"url"},
        hidden="doi",
        language="de",
        modes=["keyword"],
        pages=9,
        paid=False,
    )
    assert policy.allow_match_modes == {"keyword"}
    assert policy.allow_text is False
    assert policy.allow_fields == {"url"}
    assert policy.deny_fields == {"input_path", "doi"}
    clauses = policy.scope.clauses
    assert clauses[0].values == ("en", "de")
    assert clauses[1].hi == 9
    assert clauses[2].value == "$5"


def test_a_template_does_not_follow_its_configuration():
    config = json.loads(json.dumps(TEAMS))
    template = AccessPolicyTemplate(config)
    config["scope"]["values"] = ["red", "blue"]
    config["preset"] = "open"
    policy = template.bind(teams=["red"], most=1)
    assert policy.scope == In("collection_id", ["red"])
    assert policy.max_query_chars == 2000
    assert repr(template) == "AccessPolicyTemplate(parameters=('most', 'teams'))"
