"""
The feedback service stores each event where its site and channel route says.

Notes
-----
These tests use SQLite and GitHub targets whose fields come from route
templates. No test reaches the network: a GitHub target is only parsed, or
refused before any call (the HTTP client given raises if it is used).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from .._contracts import FeedbackValidationError
from .._service._config import (
    STATIC_TOPOLOGY_ENVS,
    FeedbackServiceConfigError,
    load_service_config,
)
from .._service._core import FeedbackServiceUnavailable, PageFeedbackService
from .._service._sqlite import SQLiteFeedbackStore


def request(*, site_id="docs", channel="dev", feedback_id="feedback-" + "1" * 48):
    return {
        "contract": "page.feedback-request.v2",
        "channel": channel,
        "action": "submit",
        "site_id": site_id,
        "page_id": "guide/install",
        "feedback_id": feedback_id,
        "rating": 1,
        "mode": "quick",
        "contributor": {"display_name": ""},
    }


def sqlite_target(database, **overrides):
    data = {
        "id": "local",
        "label": "Local feedback",
        "authority": "feedback",
        "provider": "sqlite",
        "role": "primary",
        "database": database,
    }
    data.update(overrides)
    return data


def github_target(**overrides):
    data = {
        "id": "review",
        "label": "Feedback review",
        "authority": "feedback",
        "provider": "github",
        "role": "primary",
        "repo": "org/docs",
        "branch": "main",
        "paths": {"feedback": "feedback/{channel}"},
    }
    data.update(overrides)
    return data


def write_routes(tmp_path, routes):
    path = tmp_path / "routes.json"
    path.write_text(
        json.dumps({"contract": "page.feedback-routes.v1", "routes": routes}),
        encoding="utf-8",
    )
    return str(path)


def sqlite_routes(tmp_path):
    """Two sites; ``docs`` keeps ``dev`` apart from its release channels."""
    database = str(tmp_path / "{site_id}-{channel}.sqlite3")
    return write_routes(
        tmp_path,
        [
            {
                "id": "docs-dev",
                "site_id": "docs",
                "channels": ["dev"],
                "storage": [sqlite_target(database)],
            },
            {
                "id": "docs-releases",
                "site_id": "docs",
                "channels": ["0.*"],
                "storage": [sqlite_target(str(tmp_path / "docs-releases.sqlite3"))],
            },
            {
                "id": "learn",
                "site_id": "learn",
                "channels": ["*"],
                "storage": [sqlite_target(database)],
            },
        ],
    )


def sqlite_env(tmp_path, **extra):
    return {
        "FEEDBACK_REVIEW_MODE": "sqlite",
        "FEEDBACK_ROUTES_FILE": sqlite_routes(tmp_path),
        **extra,
    }


class _NoNetwork:
    """An HTTP client that fails the test if any request is made."""

    def __getattr__(self, name):
        raise AssertionError(f"a refused submission made a network call ({name})")


# -- configuration ------------------------------------------------------------


def test_routes_decide_the_allowed_sites_and_are_checked_at_start(tmp_path):
    config = load_service_config(sqlite_env(tmp_path))
    assert config.routes is not None
    assert config.targets == ()
    assert config.allowed_site_ids == ("docs", "learn")
    # One sample rendering per route, in file order.
    probes = {route_id: targets for route_id, targets in config.route_probes}
    assert list(probes) == ["docs-dev", "docs-releases", "learn"]
    assert probes["docs-dev"][0].database.endswith("docs-dev.sqlite3")
    assert probes["docs-releases"][0].database.endswith("docs-releases.sqlite3")
    assert probes["learn"][0].database.endswith("learn-0.sqlite3")
    assert [t.id for t in config.all_targets] == ["local", "local", "local"]


def test_targets_for_renders_the_matching_route(tmp_path):
    config = load_service_config(sqlite_env(tmp_path))
    route_id, targets = config.targets_for("learn", "0.5")
    assert route_id == "learn"
    assert targets[0].database.endswith("learn-0.5.sqlite3")
    route_id, targets = config.targets_for("docs", "0.5")
    assert route_id == "docs-releases"


@pytest.mark.parametrize("name", STATIC_TOPOLOGY_ENVS)
def test_a_static_topology_setting_beside_routes_stops_start(tmp_path, name):
    with pytest.raises(FeedbackServiceConfigError, match=name):
        load_service_config(sqlite_env(tmp_path, **{name: "x"}))


def test_routes_with_feedback_disabled_stop_start(tmp_path):
    env = sqlite_env(tmp_path, FEEDBACK_REVIEW_MODE="disabled")
    with pytest.raises(FeedbackServiceConfigError, match="disabled"):
        load_service_config(env)


def test_an_allowlisted_site_without_a_route_stops_start(tmp_path):
    env = sqlite_env(tmp_path, FEEDBACK_ALLOWED_SITE_IDS="docs,other")
    with pytest.raises(FeedbackServiceConfigError, match="no route: other"):
        load_service_config(env)


def test_an_allowlist_may_narrow_the_routed_sites(tmp_path):
    config = load_service_config(sqlite_env(tmp_path, FEEDBACK_ALLOWED_SITE_IDS="learn"))
    assert config.allowed_site_ids == ("learn",)


def test_an_invalid_route_table_stops_start(tmp_path):
    path = tmp_path / "routes.json"
    path.write_text('{"contract": "page.feedback-routes.v1", "routes": []}', encoding="utf-8")
    env = {"FEEDBACK_REVIEW_MODE": "sqlite", "FEEDBACK_ROUTES_FILE": str(path)}
    with pytest.raises(FeedbackServiceConfigError, match="FEEDBACK_ROUTES_FILE"):
        load_service_config(env)


def test_a_missing_route_table_stops_start(tmp_path):
    env = {
        "FEEDBACK_REVIEW_MODE": "sqlite",
        "FEEDBACK_ROUTES_FILE": str(tmp_path / "absent.json"),
    }
    with pytest.raises(FeedbackServiceConfigError, match="cannot read"):
        load_service_config(env)


def test_a_route_target_the_mode_forbids_stops_start(tmp_path):
    routes = write_routes(
        tmp_path,
        [{"id": "a", "site_id": "docs", "channels": ["*"], "storage": [github_target()]}],
    )
    env = {"FEEDBACK_REVIEW_MODE": "sqlite", "FEEDBACK_ROUTES_FILE": routes}
    with pytest.raises(FeedbackServiceConfigError, match="route 'a'.*sqlite"):
        load_service_config(env)


def test_a_custom_target_cannot_be_routed(tmp_path):
    custom = {
        "id": "own",
        "label": "Own",
        "provider": "custom",
        "role": "primary",
        "factory": "mypkg.feedback:make",
    }
    routes = write_routes(
        tmp_path, [{"id": "a", "site_id": "docs", "channels": ["*"], "storage": [custom]}]
    )
    env = {"FEEDBACK_REVIEW_MODE": "custom", "FEEDBACK_ROUTES_FILE": routes}
    with pytest.raises(FeedbackServiceConfigError, match="custom provider cannot be routed"):
        load_service_config(env)


def test_a_route_that_serves_no_valid_channel_stops_start(tmp_path):
    database = str(tmp_path / "f.sqlite3")
    routes = write_routes(
        tmp_path,
        [{"id": "a", "site_id": "docs", "channels": ["*."], "storage": [sqlite_target(database)]}],
    )
    env = {"FEEDBACK_REVIEW_MODE": "sqlite", "FEEDBACK_ROUTES_FILE": routes}
    with pytest.raises(FeedbackServiceConfigError, match="no channel pattern"):
        load_service_config(env)


@pytest.mark.parametrize("folder", ["/abs/{channel}", "C:{channel}", "a/../{channel}"])
def test_a_rendered_feedback_folder_outside_the_repository_stops_start(tmp_path, folder):
    routes = write_routes(
        tmp_path,
        [
            {
                "id": "a",
                "site_id": "docs",
                "channels": ["*"],
                "storage": [github_target(paths={"feedback": folder})],
            }
        ],
    )
    env = {"FEEDBACK_REVIEW_MODE": "provider-pr", "FEEDBACK_ROUTES_FILE": routes}
    with pytest.raises(FeedbackServiceConfigError, match="route 'a'.*feedback path"):
        load_service_config(env)


def test_the_static_topology_is_unchanged_without_routes(tmp_path):
    config = load_service_config(
        {"FEEDBACK_REVIEW_MODE": "sqlite", "FEEDBACK_SQLITE_PATH": str(tmp_path / "f.db")}
    )
    assert config.routes is None
    assert config.targets_for("any-site", "dev") == ("", config.targets)


# -- submissions --------------------------------------------------------------


def test_each_event_is_stored_in_its_own_routes_target(tmp_path):
    service = PageFeedbackService(load_service_config(sqlite_env(tmp_path)))
    sent = [
        ("docs", "dev", "1"),
        ("docs", "0.5", "2"),
        ("docs", "0.6", "3"),
        ("learn", "latest", "4"),
    ]
    for site_id, channel, digit in sent:
        receipt = asyncio.run(
            service.submit(
                request(site_id=site_id, channel=channel, feedback_id="feedback-" + digit * 48)
            )
        )
        assert receipt["status"] == "accepted"

    def stored(name):
        events = SQLiteFeedbackStore(tmp_path / name).events()
        return sorted((e["site_id"], e["channel"]) for e in events)

    assert stored("docs-dev.sqlite3") == [("docs", "dev")]
    assert stored("docs-releases.sqlite3") == [("docs", "0.5"), ("docs", "0.6")]
    assert stored("learn-latest.sqlite3") == [("learn", "latest")]


def test_an_unrouted_channel_is_refused_before_anything_is_stored(tmp_path):
    service = PageFeedbackService(load_service_config(sqlite_env(tmp_path)))
    with pytest.raises(FeedbackValidationError) as caught:
        service.validate_request(request(site_id="docs", channel="1.0"))
    assert caught.value.code == "route_not_found"
    with pytest.raises(FeedbackValidationError, match="no feedback route"):
        asyncio.run(service.submit(request(site_id="docs", channel="1.0")))
    assert not list(tmp_path.glob("*.sqlite3"))


def test_an_unrouted_site_is_refused_as_not_allowed(tmp_path):
    service = PageFeedbackService(load_service_config(sqlite_env(tmp_path)))
    with pytest.raises(FeedbackValidationError) as caught:
        service.validate_request(request(site_id="other"))
    assert caught.value.code == "site_not_allowed"


def test_a_target_that_breaks_a_rule_for_one_channel_stores_nothing(tmp_path):
    # The sample channel renders a valid repository name; a 64-character
    # channel makes it longer than GitHub allows.
    routes = write_routes(
        tmp_path,
        [
            {
                "id": "a",
                "site_id": "docs",
                "channels": ["*"],
                "storage": [github_target(repo="org/" + "r" * 40 + "{channel}")],
            }
        ],
    )
    config = load_service_config({"FEEDBACK_REVIEW_MODE": "provider-pr", "FEEDBACK_ROUTES_FILE": routes})
    service = PageFeedbackService(config, credential_env={"FEEDBACK_GITHUB_TOKEN": "t"})
    with pytest.raises(FeedbackServiceUnavailable) as caught:
        asyncio.run(service.submit(request(channel="c" * 64), http_client=_NoNetwork()))
    assert caught.value.code == "route_target_invalid"


def test_a_routes_mirror_receives_the_event_and_is_reported(tmp_path):
    routes = write_routes(
        tmp_path,
        [
            {
                "id": "a",
                "site_id": "docs",
                "channels": ["*"],
                "storage": [
                    sqlite_target(str(tmp_path / "primary-{channel}.sqlite3")),
                    sqlite_target(
                        str(tmp_path / "copy-{channel}.sqlite3"), id="copy", role="mirror"
                    ),
                ],
            }
        ],
    )
    service = PageFeedbackService(
        load_service_config({"FEEDBACK_REVIEW_MODE": "sqlite", "FEEDBACK_ROUTES_FILE": routes})
    )
    receipt = asyncio.run(service.submit(request(channel="0.5")))
    assert receipt["mirrors"] == {"copy": "ok"}
    copied = SQLiteFeedbackStore(tmp_path / "copy-0.5.sqlite3").events()
    assert [event["channel"] for event in copied] == ["0.5"]
