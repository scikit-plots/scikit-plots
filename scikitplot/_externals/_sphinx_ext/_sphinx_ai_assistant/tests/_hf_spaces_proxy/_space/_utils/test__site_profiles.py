# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Site profiles: the registry contract, feature combinations and checks."""

from __future__ import annotations

import dataclasses
import json

import pytest

from ....._hf_spaces_proxy._space._page_feedback._routes import load_routes
from ....._hf_spaces_proxy._space._providers.policy import provider_names
from ....._hf_spaces_proxy._space._utils import _site_profiles as sp
from ....._hf_spaces_proxy._space._utils._shared_logic import (
    DEFAULT_AI_LEARN_PUBLICATION_TARGETS,
)
from ...._paths import RUNTIME_ROOT

SPACE = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space"
SHIPPED = SPACE / "site_profiles.json"
SHIPPED_ROUTES = SPACE / "page_feedback_routes.json"
#: Profiles in the shipped registry.
SHIPPED_SITES = 3
#: Non-empty subsets of the three features: 3 singles, 3 pairs, 1 triple.
COMBINATIONS = 2 ** 3 - 1

#: Provider names an endpoint may carry.
PROVIDERS = provider_names()

PUBLICATION = {"target": "github-learn-ai"}
FEEDBACK = {"routes": ["docs"]}
#: References a profile must give for each feature, so a test can enable it.
REFERENCES = {
    "assistant": {},
    "learn": {"learn_publication": PUBLICATION},
    "feedback": {"feedback": FEEDBACK},
}


def registry(*profiles, defaults=None):
    doc = {"contract": sp.CONTRACT, "profiles": list(profiles)}
    if defaults is not None:
        doc["defaults"] = defaults
    return sp.parse_site_profiles(doc)


def profile(site_id="docs", origins=("https://docs.example.org",), **fields):
    # A bare string is passed through unchanged, to test its refusal.
    value = origins if isinstance(origins, str) else list(origins)
    return {"site_id": site_id, "origins": value, **fields}


def preset(features, site_id="docs", **fields):
    caps = {}
    for name in features:
        caps.update(REFERENCES[name])
    caps.update(fields.pop("capabilities", {}))
    return profile(site_id, features=list(features), capabilities=caps, **fields)


def refused(match, *profiles, **kwargs):
    with pytest.raises(sp.SiteProfileError, match=match):
        registry(*profiles, **kwargs)


# --- the feature table ------------------------------------------------------


def test_features_cover_every_capability_exactly_once():
    flat = [cap for caps in sp.FEATURES.values() for cap in caps]
    assert sorted(flat) == sorted(sp.CAPABILITIES)
    assert len(flat) == len(set(flat))


def test_route_classes_extend_capabilities_with_three_fixed_classes():
    assert (*sp.CAPABILITIES, "public", "owner", "discovery") == sp.ROUTE_CLASSES


def test_seven_feature_combinations_in_fixed_order():
    assert sp.feature_combinations() == (
        ("assistant",),
        ("feedback",),
        ("learn",),
        ("assistant", "feedback"),
        ("assistant", "learn"),
        ("feedback", "learn"),
        ("assistant", "feedback", "learn"),
    )


def test_preset_table_lists_each_combinations_capabilities():
    table = sp.preset_table()
    assert len(table) == COMBINATIONS == 2 ** len(sp.FEATURES) - 1
    for row in table:
        expected = {c for f in row["features"] for c in sp.FEATURES[f]}
        assert set(row["capabilities"]) == expected
        # Canonical capability order, never insertion order.
        assert row["capabilities"] == [c for c in sp.CAPABILITIES if c in expected]


@pytest.mark.parametrize("combo", sp.feature_combinations(), ids="+".join)
def test_every_combination_resolves_to_exactly_its_capabilities(combo):
    (site,) = registry(preset(combo)).profiles
    expected = {c for f in combo for c in sp.FEATURES[f]}
    assert set(site.capabilities) == expected
    assert site.features == tuple(sorted(combo))
    for cap in sp.CAPABILITIES:
        assert site.allows(cap) is (cap in expected)


def test_feature_order_does_not_change_the_profile():
    a = registry(preset(["learn", "assistant"])).profiles[0]
    b = registry(preset(["assistant", "learn"])).profiles[0]
    assert a == b


# --- presets with overrides, and custom profiles ----------------------------


def test_preset_override_can_turn_off_a_capability_of_its_features():
    site = registry(
        profile(features=["learn"], capabilities={"learn_publication": False})
    ).profiles[0]
    assert tuple(site.capabilities) == ("learn_generation",)


def test_preset_override_cannot_add_a_capability_outside_its_features():
    refused(
        "chat is outside features",
        profile(features=["learn"], capabilities={"learn_publication": False, "chat": True}),
    )


def test_feature_enabling_a_reference_capability_without_it_names_the_feature():
    refused(
        "enabled by feature 'learn'; set it to an object with 'target', or false",
        profile(features=["learn"]),
    )


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([], "non-empty list"),
        ("learn", "non-empty list"),
        (["learn", "learn"], "duplicate feature 'learn'"),
        (["ai"], "unknown feature 'ai'"),
        ([1], "unknown feature 1"),
    ],
)
def test_bad_features_are_refused(features, message):
    refused(message, profile(features=features))


def test_custom_profile_enables_exactly_what_it_lists():
    site = registry(
        profile(capabilities={"chat": True, "feedback": FEEDBACK, "share": False})
    ).profiles[0]
    assert site.features is None
    assert tuple(site.capabilities) == ("chat", "feedback")
    assert site.capabilities["feedback"].routes == ("docs",)


def test_profile_needs_features_or_capabilities():
    refused("set features or capabilities", profile())


@pytest.mark.parametrize(
    "fields",
    [
        {"capabilities": {"chat": False}},
        {"features": ["learn"], "capabilities": {
            "learn_generation": False, "learn_publication": False}},
    ],
)
def test_profile_with_nothing_enabled_is_refused(fields):
    refused("no capability is enabled", profile(**fields))


@pytest.mark.parametrize(
    ("capability", "value", "message"),
    [
        ("feedback", True, "true is not enough"),
        ("learn_publication", True, "true is not enough"),
        ("feedback", {}, "missing field\\(s\\): routes"),
        ("learn_publication", {}, "missing field\\(s\\): target"),
        ("feedback", {"routes": []}, "non-empty list"),
        ("feedback", {"routes": ["a", "a"]}, "duplicate route id"),
        ("feedback", {"routes": ["Bad_ID"]}, "lower-case"),
        ("learn_publication", {"target": ""}, "lower-case"),
        ("chat", {"target": "x"}, "unsupported field\\(s\\): target"),
        ("chat", {"requests_per_hour": 0}, "between 1 and"),
        ("chat", {"requests_per_hour": True}, "must be an integer"),
        ("chat", {"requests_per_hour": 1.5}, "must be an integer"),
        ("chat", {"requests_per_hour": 10, "requests_per_day": 5}, "cannot exceed"),
        ("chat", "yes", "must be an object"),
        ("speech", True, "unknown capability speech"),
    ],
)
def test_bad_capability_values_are_refused(capability, value, message):
    refused(message, profile(capabilities={capability: value}))


def test_defaults_fill_unset_limits_and_profile_values_win():
    site = registry(
        profile(capabilities={"chat": {"requests_per_day": 500}, "share": True}),
        defaults={"chat": {"requests_per_hour": 20, "requests_per_day": 100}},
    ).profiles[0]
    assert site.capabilities["chat"] == sp.CapabilityPolicy(20, 500)
    assert site.capabilities["share"] == sp.CapabilityPolicy()


def test_limits_are_checked_after_defaults_are_merged():
    refused(
        "chat: requests_per_hour cannot exceed requests_per_day",
        profile(capabilities={"chat": {"requests_per_day": 20}}),
        defaults={"chat": {"requests_per_hour": 50}},
    )
    refused(
        "defaults.chat: requests_per_hour cannot exceed",
        profile(capabilities={"chat": True}),
        defaults={"chat": {"requests_per_hour": 50, "requests_per_day": 20}},
    )


def test_defaults_cannot_hold_site_references():
    refused(
        "defaults.feedback: unsupported field\\(s\\): routes",
        profile(capabilities={"chat": True}),
        defaults={"feedback": {"routes": ["docs"]}},
    )


def test_defaults_reject_unknown_capabilities():
    refused("defaults: unsupported", profile(capabilities={"chat": True}),
            defaults={"speech": {}})


# --- origins ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("https://docs.example.org", "https://docs.example.org"),
        (" HTTPS://Docs.Example.ORG/ ", "https://docs.example.org"),
        ("https://docs.example.org:443", "https://docs.example.org"),
        ("https://docs.example.org:8443", "https://docs.example.org:8443"),
        ("http://localhost:80", "http://localhost"),
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("http://[::1]:8000", "http://[::1]:8000"),
        ("https://xn--bcher-kva.example", "https://xn--bcher-kva.example"),
    ],
)
def test_canonical_origin(raw, canonical):
    assert sp.canonical_origin(raw) == canonical


@pytest.mark.parametrize(
    "raw",
    [
        "", "*", "null", None, 7, "docs.example.org", "ftp://docs.example.org",
        "https://user@docs.example.org", "https://docs.example.org/path",
        "https://docs.example.org//", "https://docs.example.org?x=1",
        "https://docs.example.org?", "https://docs.example.org#top",
        "https://b\u00fccher.example", "https://docs.example.org.",
        "https://-docs.example.org", "https://docs..example.org",
        "https://docs.example.org:99999", "https://docs.example.org:0",
        "https://docs.example.org:x", "http://[fe80::1%25eth0]", "https://",
    ],
)
def test_malformed_origins_are_refused(raw):
    with pytest.raises(sp.SiteProfileError):
        sp.canonical_origin(raw)


@pytest.mark.parametrize(
    ("origins", "fields", "message"),
    [
        (["*"], {}, "not an exact origin"),
        ([], {}, "non-empty list"),
        ("https://docs.example.org", {}, "non-empty list"),
        (["http://docs.example.org"], {}, "must use https"),
        (["http://127.0.0.1:8000"], {}, "needs \"local_dev\": true"),
        (["https://docs.example.org"], {"local_dev": True}, "loopback origins only"),
        (["http://localhost"], {"local_dev": "yes"}, "true or false"),
        (["https://a.example", "https://A.example:443/"], {}, "duplicate origin"),
    ],
)
def test_bad_profile_origins_are_refused(origins, fields, message):
    refused(message, profile(origins=origins, capabilities={"chat": True}, **fields))


def test_local_dev_profile_accepts_loopback_origins():
    site = registry(
        profile(
            "dev",
            origins=["http://localhost:8000", "http://127.0.0.1:8000"],
            local_dev=True,
            capabilities={"chat": True},
        )
    ).profiles[0]
    assert site.origins == ("http://127.0.0.1:8000", "http://localhost:8000")


def test_too_many_origins_are_refused():
    many = [f"https://s{i}.example.org" for i in range(sp.MAX_ORIGINS_PER_PROFILE + 1)]
    refused("more than", profile(origins=many, capabilities={"chat": True}))


def test_one_origin_cannot_belong_to_two_sites():
    refused(
        "already claimed by 'a'",
        profile("a", capabilities={"chat": True}),
        profile("b", origins=["HTTPS://docs.example.org:443"], capabilities={"chat": True}),
    )


# --- site ids and document shape --------------------------------------------


@pytest.mark.parametrize(
    ("site_id", "message"),
    [
        ("self", "reserved"),
        ("anonymous", "reserved"),
        ("opaque", "reserved"),
        ("", "stable ASCII"),
        ("-docs", "stable ASCII"),
        ("d" * 97, "stable ASCII"),
        (7, "stable ASCII"),
    ],
)
def test_bad_site_ids_are_refused(site_id, message):
    refused(message, profile(site_id, capabilities={"chat": True}))


def test_duplicate_site_ids_are_refused():
    refused(
        "duplicate site id 'docs'",
        profile(capabilities={"chat": True}),
        profile(origins=["https://other.example.org"], capabilities={"chat": True}),
    )


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        ([], "registry: must be an object"),
        ({"profiles": []}, "missing field\\(s\\): contract"),
        ({"contract": sp.CONTRACT}, "missing field\\(s\\): profiles"),
        ({"contract": "proxy.site-profiles.v0", "profiles": []}, "must be"),
        ({"contract": sp.CONTRACT, "profiles": {}}, "must be a list"),
        ({"contract": sp.CONTRACT, "profiles": [], "extra": 1}, "unsupported"),
        ({"contract": sp.CONTRACT, "profiles": ["docs"]}, "must be an object"),
        (
            {"contract": sp.CONTRACT, "profiles": [
                {"site_id": "docs", "origins": ["https://d.example"], "label": "x",
                 "capabilities": {"chat": True}}]},
            "unsupported field\\(s\\): label",
        ),
    ],
)
def test_bad_documents_are_refused(doc, message):
    with pytest.raises(sp.SiteProfileError, match=message):
        sp.parse_site_profiles(doc)


def test_empty_registry_is_valid_and_serves_no_origin():
    reg = registry()
    assert reg.profiles == ()
    assert reg.origins() == ()
    assert reg.profile_for_origin("https://docs.example.org") is None


def test_too_many_profiles_are_refused():
    doc = {"contract": sp.CONTRACT, "profiles": [{}] * (sp.MAX_PROFILES + 1)}
    with pytest.raises(sp.SiteProfileError, match="more than"):
        sp.parse_site_profiles(doc)


def test_many_profiles_resolve_by_origin():
    n = 300
    reg = registry(*(
        profile(f"s{i}", origins=[f"https://s{i}.example.org"], capabilities={"chat": True})
        for i in range(n)
    ))
    assert len(reg.origins()) == n
    assert reg.profile_for_origin("https://s299.example.org").site_id == "s299"


# --- decoding and loading ---------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ('{"contract": "a", "contract": "b"}', "duplicate JSON field"),
        ('{"contract": NaN}', "non-finite"),
        ("{", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (" " * (sp.MAX_SITE_PROFILES_BYTES + 1), "exceed"),
        (None, "JSON text"),
    ],
)
def test_bad_text_is_refused(raw, message):
    with pytest.raises(sp.SiteProfileError, match=message):
        sp.decode_site_profiles(raw)


def test_missing_file_error_names_the_file_only(tmp_path):
    with pytest.raises(sp.SiteProfileError) as info:
        sp.load_site_profiles(tmp_path / "secret-dir" / "profiles.json")
    assert "profiles.json" in str(info.value)
    assert "secret-dir" not in str(info.value)


# --- the registry -----------------------------------------------------------


def test_registry_lookup_canonicalises_and_ignores_malformed_origins():
    reg = registry(profile(capabilities={"chat": True}))
    assert reg.profile_for_origin("HTTPS://DOCS.example.org:443").site_id == "docs"
    assert reg.profile_for_origin("https://docs.example.org/x") is None
    assert reg.profile_for_origin("null") is None
    assert reg.profile_for_origin("") is None


def test_registry_is_immutable():
    reg = registry(profile(capabilities={"chat": True}))
    site = reg.profiles[0]
    with pytest.raises(TypeError):
        reg.by_origin["https://x.example"] = site  # type: ignore[index]
    with pytest.raises(TypeError):
        site.capabilities["share"] = sp.CapabilityPolicy()  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        site.site_id = "other"  # type: ignore[misc]


def test_allows_refuses_unknown_capability_names():
    site = registry(profile(capabilities={"chat": True})).profiles[0]
    with pytest.raises(KeyError):
        site.allows("chats")


def test_summary_counts_without_names_or_origins():
    reg = registry(
        preset(["assistant", "feedback"], "alpha-site", origins=["https://alpha.example.org"]),
        preset(["learn"], "beta-site", origins=["https://beta.example.org"]),
    )
    summary = reg.summary()
    assert summary["profiles"] == len(reg.profiles)
    assert summary["sites_per_capability"]["chat"] == 1
    assert summary["sites_per_capability"]["learn_generation"] == 1
    text = json.dumps(summary)
    for secret in ("alpha", "beta", "example.org", "github-learn-ai", "docs"):
        assert secret not in text


def test_as_dict_marks_every_capability():
    site = registry(
        profile(capabilities={"chat": {"requests_per_hour": 5}, "share": True})
    ).profiles[0]
    caps = site.as_dict()["capabilities"]
    assert list(caps) == list(sp.CAPABILITIES)
    assert caps["chat"] == {"requests_per_hour": 5}
    assert caps["share"] is True
    assert caps["feedback"] is False


# --- cross-registry and route checks ----------------------------------------


def test_references_must_resolve_to_this_site():
    reg = registry(preset(["feedback", "learn"]))
    sp.check_references(
        reg, feedback_routes={"docs": "docs"}, publication_targets=["github-learn-ai"], model_providers=PROVIDERS
    )
    with pytest.raises(sp.SiteProfileError, match="route 'docs' does not exist"):
        sp.check_references(reg, feedback_routes={}, publication_targets=["github-learn-ai"], model_providers=PROVIDERS)
    with pytest.raises(sp.SiteProfileError, match="serves site 'other'"):
        sp.check_references(
            reg, feedback_routes={"docs": "other"}, publication_targets=["github-learn-ai"], model_providers=PROVIDERS
        )
    with pytest.raises(sp.SiteProfileError, match="not a learn-ai-publication target"):
        sp.check_references(reg, feedback_routes={"docs": "docs"}, publication_targets=[], model_providers=PROVIDERS)


def test_route_classes_must_match_the_served_routes_exactly():
    served = {("GET", "/health"), ("POST", "/v1/chat/completions")}
    table = {("GET", "/health"): "public", ("POST", "/v1/chat/completions"): "chat"}
    sp.check_route_classes(served, table)
    with pytest.raises(sp.SiteProfileError, match="without a capability class: POST /v1/x"):
        sp.check_route_classes(served | {("POST", "/v1/x")}, table)
    with pytest.raises(sp.SiteProfileError, match="not served: GET /old"):
        sp.check_route_classes(served, {**table, ("GET", "/old"): "public"})
    with pytest.raises(sp.SiteProfileError, match="unknown route class"):
        sp.check_route_classes(served, {**table, ("GET", "/health"): "everyone"})


# --- the shipped registry ---------------------------------------------------


def test_shipped_registry_profiles():
    reg = sp.load_site_profiles(SHIPPED)
    sites = {p.site_id: p for p in reg.profiles}
    assert set(sites) == {"scikit-plots", "scikit-plots-learn", "sphinx-ai-learn-template"}
    learn = sites["scikit-plots-learn"]
    assert set(learn.capabilities) == set(sp.CAPABILITIES)
    assert learn.capabilities["learn_publication"].target == "github-learn-ai"
    # The API documentation has the AI Assistant and feedback, no AI Learn.
    docs = sites["scikit-plots"]
    assert docs.features == ("assistant", "feedback")
    assert not docs.allows("learn_generation")
    assert not docs.allows("learn_publication")
    template = sites["sphinx-ai-learn-template"]
    assert template.features == ("learn",)
    assert tuple(template.capabilities) == ("learn_generation", "learn_publication")
    # The template publishes draft pull requests to its own repository.
    assert template.capabilities["learn_publication"].target == "github-template-ai"
    assert reg.origins() == (
        "https://scikit-plots-learn.readthedocs.io",
        "https://scikit-plots.github.io",
        "https://sphinx-ai-learn-template.readthedocs.io",
    )


def test_shipped_registry_references_resolve():
    routes = load_routes(SHIPPED_ROUTES)
    sp.check_references(
        sp.load_site_profiles(SHIPPED),
        feedback_routes={r.id: r.site_id for r in routes.routes},
        publication_targets=tuple(DEFAULT_AI_LEARN_PUBLICATION_TARGETS), model_providers=PROVIDERS,
    )


# --- command line -----------------------------------------------------------


def test_cli_validate_explain_and_presets(capsys, tmp_path):
    assert sp.main(["validate", str(SHIPPED)]) == 0
    assert json.loads(capsys.readouterr().out)["profiles"] == SHIPPED_SITES

    assert sp.main(["explain", str(SHIPPED), "https://scikit-plots.github.io/"]) == 0
    assert json.loads(capsys.readouterr().out)["site_id"] == "scikit-plots"

    assert sp.main(["explain", str(SHIPPED), "https://evil.example"]) == 1
    assert capsys.readouterr().err == "not registered\n"

    assert sp.main(["explain", str(SHIPPED)]) == 0
    assert len(json.loads(capsys.readouterr().out)) == SHIPPED_SITES

    assert sp.main(["presets"]) == 0
    assert json.loads(capsys.readouterr().out) == sp.preset_table()

    bad = tmp_path / "bad.json"
    bad.write_text('{"contract": "x", "profiles": []}', encoding="utf-8")
    assert sp.main(["validate", str(bad)]) == 1
    assert capsys.readouterr().err.startswith("invalid: registry.contract")


def test_cli_output_is_stable(capsys):
    sp.main(["explain", str(SHIPPED)])
    first = capsys.readouterr().out
    sp.main(["explain", str(SHIPPED)])
    assert capsys.readouterr().out == first


def test_readme_example_is_a_valid_registry():
    readme = (RUNTIME_ROOT / "_hf_spaces_proxy" / "README.md").read_text(encoding="utf-8")
    section = readme.split("#### Site profiles", 1)[1].split("\n#### ", 1)[0]
    block = section.split("```json\n", 1)[1].split("```", 1)[0]
    reg = sp.decode_site_profiles(block)
    kinds = {p.site_id: (p.features, p.local_dev) for p in reg.profiles}
    assert kinds == {
        "docs-feedback-only": (("feedback",), False),
        "learn-demo": (("learn",), False),
        "learn-own-repo": (("learn",), False),
        "chat-only": (None, False),
        "local-docs": (("assistant",), True),
    }
    assert reg.profile_for_origin("https://chat.example.org").capabilities["chat"] == (
        sp.CapabilityPolicy(30, 200)
    )
    own = reg.profile_for_origin("https://my-learn.example.org")
    assert own.capabilities["learn_publication"].repository == "my-org/my-learn"


# --- second review: contract freeze, shared rules, identity -----------------


def test_v1_feature_table_is_frozen():
    # Changing a feature's capabilities changes what every deployed profile
    # that lists the feature is granted. That needs a new contract version.
    assert sp.CONTRACT == "proxy.site-profiles.v1"
    assert dict(sp.FEATURES) == {
        "assistant": ("chat", "share", "contribute"),
        "learn": ("learn_generation", "learn_publication"),
        "feedback": ("feedback",),
    }


@pytest.mark.parametrize("value", ["docs", "Docs.v2", "a", "x_y-z.1"])
def test_site_id_rule_is_the_page_feedback_rule(value):
    from ....._hf_spaces_proxy._space._page_feedback._contracts import (
        normalize_site_id,
    )

    assert normalize_site_id(value) == value
    assert registry(profile(value, capabilities={"chat": True})).profiles[0].site_id == value


def test_site_id_must_be_written_in_canonical_form():
    refused("write it as 'docs'", profile(" docs ", capabilities={"chat": True}))


def test_profiles_and_registry_are_hashable():
    reg = registry(
        profile("a", origins=["https://a.example.org"], capabilities={"chat": True}),
        profile("b", origins=["https://b.example.org"], capabilities={"share": True}),
    )
    assert len(set(reg.profiles)) == len(reg.profiles)
    assert {reg.profiles[0]: 1}[reg.profiles[0]] == 1
    assert hash(reg) == hash(registry(*(
        profile("a", origins=["https://a.example.org"], capabilities={"chat": True}),
        profile("b", origins=["https://b.example.org"], capabilities={"share": True}),
    )))


def test_fingerprint_follows_resolved_policy_not_spelling():
    a = registry(preset(["learn", "feedback"], origins=["https://Docs.example.org:443/"]))
    b = registry(preset(["feedback", "learn"], origins=["https://docs.example.org"]))
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint().startswith("sha256:")
    assert len(a.fingerprint()) == len("sha256:") + 64
    chat_true = registry(profile(capabilities={"chat": True}))
    chat_empty = registry(profile(capabilities={"chat": {}}))
    assert chat_true.fingerprint() == chat_empty.fingerprint()
    limited = registry(profile(capabilities={"chat": {"requests_per_hour": 5}}))
    assert limited.fingerprint() != chat_true.fingerprint()
    assert registry().fingerprint() == registry().fingerprint()


def test_fingerprint_ignores_profile_order():
    a = profile("a", origins=["https://a.example.org"], capabilities={"chat": True})
    b = profile("b", origins=["https://b.example.org"], capabilities={"share": True})
    assert registry(a, b).fingerprint() == registry(b, a).fingerprint()


def test_summary_carries_the_fingerprint():
    reg = sp.load_site_profiles(SHIPPED)
    assert reg.summary()["fingerprint"] == reg.fingerprint()


@pytest.mark.parametrize(
    ("note", "ok"),
    [
        ("Docs for the 1.x line; owner: docs team", True),
        ("x" * sp.MAX_NOTE_CHARS, True),
        ("x" * (sp.MAX_NOTE_CHARS + 1), False),
        ("", False),
        ("caf\u00e9", False),
        ("line\nbreak", False),
        (7, False),
    ],
)
def test_note(note, ok):
    doc = profile(capabilities={"chat": True}, note=note)
    if ok:
        site = registry(doc).profiles[0]
        assert site.note == note
        assert site.as_dict()["note"] == note
    else:
        refused("note", doc)


def test_note_never_reaches_the_summary():
    reg = registry(profile(capabilities={"chat": True}, note="internal owner alpha"))
    assert "alpha" not in json.dumps(reg.summary())


def test_publication_may_override_repository_and_branch():
    site = registry(profile(capabilities={"learn_publication": {
        "target": "github-learn-ai",
        "repository": "my-org/my-learn",
        "branch": "release/2026.12",
    }})).profiles[0]
    policy = site.capabilities["learn_publication"]
    assert (policy.target, policy.repository, policy.branch) == (
        "github-learn-ai", "my-org/my-learn", "release/2026.12",
    )
    assert site.as_dict()["capabilities"]["learn_publication"] == {
        "target": "github-learn-ai",
        "repository": "my-org/my-learn",
        "branch": "release/2026.12",
    }


def test_repository_and_branch_default_to_the_target():
    policy = registry(profile(capabilities={"learn_publication": PUBLICATION})).profiles[0]
    assert policy.capabilities["learn_publication"].repository is None
    assert policy.capabilities["learn_publication"].branch is None


@pytest.mark.parametrize(
    "repository",
    ["learn", "/learn", "org/", "org/learn/x", "-org/learn", "org-/learn",
     "o--rg/learn", "o" * 40 + "/learn", "org/" + "l" * 101, "org/.", "org/..",
     "org/le arn", "org/l\u00e9arn", 7],
)
def test_bad_repositories_are_refused(repository):
    refused("use owner/name", profile(capabilities={"learn_publication": {
        "target": "github-learn-ai", "repository": repository}}))


@pytest.mark.parametrize(
    "branch",
    ["", "a..b", "a//b", "/main", "main/", ".hidden", "a/.b", "main.lock",
     "x/y.lock/z", "main.", "-main", "ma in", "ma~in", "ma^in", "ma:in",
     "ma?in", "ma*in", "ma[in", "ma\\in", "ma@{in", "m\u00e4in", 7],
)
def test_bad_branches_are_refused(branch):
    refused("invalid branch name", profile(capabilities={"learn_publication": {
        "target": "github-learn-ai", "branch": branch}}))


@pytest.mark.parametrize("capability", ["chat", "feedback", "learn_generation"])
def test_repository_and_branch_are_publication_only(capability):
    value = {"repository": "org/learn"}
    if capability == "feedback":
        value["routes"] = ["docs"]
    refused("unsupported field\\(s\\): repository",
            profile(capabilities={capability: value}))


def test_defaults_cannot_set_a_repository():
    refused("defaults.learn_publication: unsupported", profile(capabilities={"chat": True}),
            defaults={"learn_publication": {"repository": "org/learn"}})


@pytest.mark.parametrize(
    "raw", ["https://docs.example.org:", "http://127.1", "https://1.2.3", "https://example.123"]
)
def test_origins_a_browser_never_sends_are_refused(raw):
    with pytest.raises(sp.SiteProfileError):
        sp.canonical_origin(raw)


def test_hosts_with_numeric_inner_labels_are_names():
    assert sp.canonical_origin("https://123.example.org") == "https://123.example.org"


def test_feedback_can_live_in_a_dedicated_repository_per_site():
    # Storage is the route's business: pointing a site's route at its own
    # feedback repository leaves the profile and its reference unchanged.
    from ....._hf_spaces_proxy._space._page_feedback._routes import parse_routes

    doc = json.loads(SHIPPED_ROUTES.read_text(encoding="utf-8"))
    dedicated = {
        "scikit-plots": "scikit-plots/scikit-plots-feedback",
        "scikit-plots-learn": "scikit-plots/learn-feedback",
    }
    for route in doc["routes"]:
        for storage in route["storage"]:
            storage["repo"] = dedicated[route["site_id"]]
    routes = parse_routes(doc)
    sp.check_references(
        sp.load_site_profiles(SHIPPED),
        feedback_routes={r.id: r.site_id for r in routes.routes},
        publication_targets=tuple(DEFAULT_AI_LEARN_PUBLICATION_TARGETS), model_providers=PROVIDERS,
    )
    resolved = {r.site_id: r.render("dev")[0]["repo"] for r in routes.routes}
    assert resolved == dedicated
