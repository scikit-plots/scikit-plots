"""Tests for the ``page.feedback-routes.v1`` route table."""

from __future__ import annotations

import copy
import json
import logging

import pytest

from .. import _routes
from .._contracts import FeedbackValidationError
from .._routes import (
    MAX_ROUTES,
    MAX_ROUTES_BYTES,
    ROUTES_CONTRACT,
    RouteConfigError,
    decode_routes,
    load_routes,
    parse_routes,
    parse_template,
    render_template,
)


def target(**overrides):
    value = {
        "id": "review",
        "provider": "github",
        "role": "primary",
        "repo": "org/feedback",
        "paths": {"feedback": "sites/{site_id}/{channel}"},
    }
    value.update(overrides)
    return value


def route(route_id="docs", site_id="docs-site", channels=("*",), storage=None):
    return {
        "id": route_id,
        "site_id": site_id,
        "channels": list(channels),
        "storage": storage if storage is not None else [target()],
    }


def table(*routes):
    return {"contract": ROUTES_CONTRACT, "routes": list(routes) or [route()]}


# -- resolution ---------------------------------------------------------------


def test_folder_per_channel_renders_site_and_channel():
    resolved = parse_routes(table()).resolve("docs-site", "0.5")
    assert resolved.route_id == "docs"
    assert (resolved.site_id, resolved.channel) == ("docs-site", "0.5")
    assert resolved.targets[0]["paths"] == {"feedback": "sites/docs-site/0.5"}


def test_branch_per_channel_and_repository_per_site():
    storage = [
        target(
            repo="org/{site_id}-feedback",
            branch="maintenance/{channel}.x",
            paths={"feedback": "feedback"},
        )
    ]
    resolved = parse_routes(table(route(storage=storage))).resolve("docs-site", "0.5")
    assert resolved.targets[0]["repo"] == "org/docs-site-feedback"
    assert resolved.targets[0]["branch"] == "maintenance/0.5.x"
    assert resolved.targets[0]["paths"] == {"feedback": "feedback"}


def test_first_matching_route_wins_in_file_order():
    dev = route("dev", channels=["dev"], storage=[target(branch="main")])
    releases = route("releases", channels=["*"], storage=[target(branch="release")])
    routes = parse_routes(table(dev, releases))
    assert routes.resolve("docs-site", "dev").route_id == "dev"
    assert routes.resolve("docs-site", "0.5").route_id == "releases"
    assert routes.resolve("docs-site", "0.5").targets[0]["branch"] == "release"


def test_wildcard_matches_one_or_more_channel_characters():
    routes = parse_routes(table(route(channels=["0.*"])))
    assert routes.resolve("docs-site", "0.5").route_id == "docs"
    assert routes.resolve("docs-site", "0.10").route_id == "docs"
    for channel in ("0.", "1.5", "dev"):
        with pytest.raises(FeedbackValidationError) as info:
            routes.resolve("docs-site", channel)
        assert info.value.code in {"route_not_found", "invalid_channel"}


def test_unknown_site_or_channel_is_refused_never_defaulted():
    routes = parse_routes(table(route(channels=["dev"])))
    for site, channel in (("other-site", "dev"), ("docs-site", "0.5")):
        with pytest.raises(FeedbackValidationError) as info:
            routes.resolve(site, channel)
        assert info.value.code == "route_not_found"


@pytest.mark.parametrize("channel", ["Dev", "", "-dev", "dev/../x", "a" * 65, None, 5])
def test_resolve_validates_channel_before_matching(channel):
    with pytest.raises(FeedbackValidationError) as info:
        parse_routes(table()).resolve("docs-site", channel)
    assert info.value.code == "invalid_channel"


def test_resolved_targets_are_fresh_copies():
    routes = parse_routes(table())
    first = routes.resolve("docs-site", "dev")
    first.targets[0]["paths"]["feedback"] = "changed"
    first.targets[0]["repo"] = "changed/repo"
    second = routes.resolve("docs-site", "dev")
    assert second.targets[0]["paths"]["feedback"] == "sites/docs-site/dev"
    assert second.targets[0]["repo"] == "org/feedback"


def test_table_is_independent_of_the_input_document():
    payload = table()
    routes = parse_routes(payload)
    payload["routes"][0]["storage"][0]["repo"] = "mutated/after-parse"
    assert routes.resolve("docs-site", "dev").targets[0]["repo"] == "org/feedback"


def test_site_ids_lists_each_served_site_once_in_order():
    routes = parse_routes(
        table(
            route("a", site_id="site-b", channels=["dev"]),
            route("b", site_id="site-a", channels=["*"]),
            route("c", site_id="site-b", channels=["*"]),
        )
    )
    assert routes.site_ids == ("site-b", "site-a")


def test_mirrors_are_rendered_with_the_primary():
    storage = [
        target(),
        target(id="archive", role="mirror", provider="webhook",
               url="https://ingest.example/{site_id}/{channel}", repo=None),
    ]
    storage[1].pop("repo")
    storage[1].pop("paths")
    resolved = parse_routes(table(route(storage=storage))).resolve("docs-site", "dev")
    assert [t["role"] for t in resolved.targets] == ["primary", "mirror"]
    assert resolved.targets[1]["url"] == "https://ingest.example/docs-site/dev"


# -- templates ----------------------------------------------------------------


def test_template_escapes_literal_braces():
    parts = parse_template("a{{b}}/{channel}", where="t")
    assert render_template(parts, site_id="s", channel="dev") == "a{b}/dev"


@pytest.mark.parametrize(
    "template",
    ["{page_id}", "{channel!r}", "{channel:>3}", "{channel.__class__}", "{", "x}y",
     "{ channel}", "{}"],
)
def test_template_refuses_anything_but_named_placeholders(template):
    with pytest.raises(RouteConfigError):
        parse_template(template, where="t")


def test_placeholder_outside_template_fields_is_refused():
    storage = [target(options={"table": "{channel}"}, provider="custom")]
    with pytest.raises(RouteConfigError, match="placeholders are allowed only"):
        parse_routes(table(route(storage=storage)))


def test_bad_template_in_a_target_names_its_location():
    storage = [target(branch="{version}")]
    with pytest.raises(RouteConfigError, match=r"routes\[0\]\.storage\[0\]\.branch"):
        parse_routes(table(route(storage=storage)))


# -- structural refusals ------------------------------------------------------


@pytest.mark.parametrize("key", ["token", "github_token", "api_secret", "password",
                                 "Authorization"])
def test_secret_shaped_fields_are_refused_in_a_public_file(key):
    storage = [target(**{key: "value"})]
    with pytest.raises(RouteConfigError, match="would hold a secret"):
        parse_routes(table(route(storage=storage)))


def test_token_env_names_a_variable_and_is_allowed():
    variable = "FEEDBACK_GITHUB_TOKEN"  # ruff: ignore[hardcoded-password-string]
    storage = [target(token_env=variable)]
    resolved = parse_routes(table(route(storage=storage))).resolve("docs-site", "dev")
    assert resolved.targets[0]["token_env"] == variable


@pytest.mark.parametrize(
    "storage",
    [
        [],
        [target(role="mirror")],
        [target(), target(id="second")],
        [target(role="backup")],
        [target(), target(role="mirror")],
        [target(id=f"t{i}", role="primary" if i == 0 else "mirror") for i in range(6)],
    ],
)
def test_storage_needs_one_primary_unique_ids_and_a_bound(storage):
    with pytest.raises(RouteConfigError):
        parse_routes(table(route(storage=storage)))


@pytest.mark.parametrize(
    "channels",
    [[], ["dev", "dev"], ["**"], ["0.**"], ["Dev"], ["dev/x"], ["-dev"], [5],
     ["a" * 65], ["*"] * (65)],
)
def test_channel_patterns_are_validated(channels):
    with pytest.raises(RouteConfigError):
        parse_routes(table(route(channels=channels)))


@pytest.mark.parametrize(
    ("earlier", "later"),
    [(["*"], ["dev"]), (["*"], ["0.*"]), (["dev"], ["dev"]), (["0.*"], ["0.5"]),
     (["0.*"], ["0.*"])],
)
def test_unreachable_patterns_are_refused(earlier, later):
    with pytest.raises(RouteConfigError, match="can never match"):
        parse_routes(table(route("a", channels=earlier), route("b", channels=later)))


def test_same_pattern_on_different_sites_is_fine():
    parse_routes(
        table(route("a", site_id="one", channels=["*"]),
              route("b", site_id="two", channels=["*"]))
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t.update(contract="page.feedback-routes.v0"),
        lambda t: t.update(extra=1),
        lambda t: t.pop("routes"),
        lambda t: t.update(routes=[]),
        lambda t: t.update(routes=[route()] * (MAX_ROUTES + 1)),
        lambda t: t["routes"][0].update(id="Bad_Id"),
        lambda t: t["routes"][0].update(site_id="bad site"),
        lambda t: t["routes"][0].update(note="x"),
        lambda t: t["routes"][0].pop("storage"),
        lambda t: t["routes"].append(route()),
    ],
)
def test_structural_errors_are_refused(mutate):
    payload = table()
    mutate(payload)
    with pytest.raises(RouteConfigError):
        parse_routes(payload)


def test_non_object_inputs_are_refused():
    for payload in (None, [], "x"):
        with pytest.raises(RouteConfigError):
            parse_routes(payload)
    with pytest.raises(RouteConfigError):
        parse_routes(table(route(storage=["not-an-object"])))


# -- decoding and files -------------------------------------------------------


def test_decode_round_trips_and_refuses_ambiguous_json():
    text = json.dumps(table())
    assert decode_routes(text).resolve("docs-site", "dev").route_id == "docs"
    assert decode_routes(text.encode()).site_ids == ("docs-site",)
    with pytest.raises(RouteConfigError, match="duplicate"):
        decode_routes('{"contract": "a", "contract": "b"}')
    with pytest.raises(RouteConfigError, match="non-finite"):
        decode_routes('{"contract": NaN}')
    with pytest.raises(RouteConfigError, match="not valid JSON"):
        decode_routes("{")
    with pytest.raises(RouteConfigError):
        decode_routes(1)


def test_decode_refuses_oversized_documents():
    with pytest.raises(RouteConfigError, match="exceeds"):
        decode_routes(" " * (MAX_ROUTES_BYTES + 1))


def test_load_routes_reads_a_file_and_names_a_missing_one(tmp_path):
    file = tmp_path / "routes.json"
    file.write_text(json.dumps(table()), encoding="utf-8")
    assert load_routes(file).resolve("docs-site", "dev").route_id == "docs"
    with pytest.raises(RouteConfigError, match=r"cannot read route table 'absent\.json'"):
        load_routes(tmp_path / "absent.json")
    file.write_bytes(b" " * (MAX_ROUTES_BYTES + 1))
    with pytest.raises(RouteConfigError, match="exceeds"):
        load_routes(file)


def test_parsing_does_not_mutate_its_input():
    payload = table(route(storage=[target(), target(id="m", role="mirror")]))
    before = copy.deepcopy(payload)
    parse_routes(payload).resolve("docs-site", "dev")
    assert payload == before


def test_wildcard_never_matches_the_empty_string():
    routes = parse_routes(table(route(channels=["dev*"])))
    assert routes.resolve("docs-site", "dev2").route_id == "docs"
    with pytest.raises(FeedbackValidationError) as info:
        routes.resolve("docs-site", "dev")
    assert info.value.code == "route_not_found"


def test_untemplated_nested_fields_are_copied_on_every_resolve():
    storage = [target(provider="custom", factory="pkg.mod:make",
                      options={"table": "page_feedback"})]
    routes = parse_routes(table(route(storage=storage)))
    routes.resolve("docs-site", "dev").targets[0]["options"]["table"] = "changed"
    assert routes.resolve("docs-site", "dev").targets[0]["options"] == {
        "table": "page_feedback"
    }


def test_untemplated_fields_do_not_follow_later_input_changes():
    storage = [target(options={"table": "page_feedback"})]
    payload = table(route(storage=storage))
    routes = parse_routes(payload)
    payload["routes"][0]["storage"][0]["provider"] = "gitlab"
    payload["routes"][0]["storage"][0]["options"]["table"] = "changed"
    resolved = routes.resolve("docs-site", "dev").targets[0]
    assert resolved["provider"] == "github"
    assert resolved["options"] == {"table": "page_feedback"}


@pytest.mark.parametrize("template", ["{", "x}y", "a{b"])
def test_lone_brace_is_reported_as_unbalanced(template):
    with pytest.raises(RouteConfigError, match="unbalanced brace"):
        parse_template(template, where="t")


@pytest.mark.parametrize(
    "overrides",
    [{"repo": 5}, {"branch": None}, {"paths": {"feedback": ["x"]}}, {"url": True}],
)
def test_template_fields_must_be_strings(overrides):
    with pytest.raises(RouteConfigError, match="must be a string"):
        parse_routes(table(route(storage=[target(**overrides)])))


def test_logger_is_named_after_the_module():
    assert _routes.logger.name == _routes.__name__


def test_loading_logs_counts_never_table_contents(tmp_path, caplog):
    sentinel = "SENTINEL-REPO-7f3a"
    file = tmp_path / "routes.json"
    file.write_text(
        json.dumps(table(route(storage=[target(repo=f"org/{sentinel}")]))),
        encoding="utf-8",
    )
    with caplog.at_level(logging.DEBUG, logger=_routes.__name__):
        load_routes(file)
    messages = [r.getMessage() for r in caplog.records if r.name == _routes.__name__]
    assert messages == ["loaded route table routes.json: 1 route(s), 1 site(s)"]
    assert all(sentinel not in message for message in caplog.messages)
