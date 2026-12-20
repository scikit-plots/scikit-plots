from __future__ import annotations

from types import SimpleNamespace

import pytest

from .._config import (
    FeedbackConfigError,
    channel_for_release,
    resolve_events_dir,
    page_enabled,
    resolve_endpoint,
    validate_buttons_ratings,
    validate_config,
    validate_endpoint,
)
from .._service._config import (
    FeedbackServiceConfigError,
    parse_storage_targets,
)


def config(**overrides):
    values = dict(
        feedback_page_enabled=True,
        feedback_position="sidebar",
        feedback_page_main=True,
        feedback_position_fallback="main-bottom",
        feedback_quick_enabled=True,
        feedback_buttons_ratings={
            "left_button_rating": "left",
            "right_button_rating": "right",
        },
        feedback_detailed_enabled=True,
        feedback_comment_enabled=True,
        feedback_contributor_enabled=True,
        feedback_counter_enabled=True,
        feedback_counter_source="embedded",
        feedback_endpoint="https://feedback.example.org/v1/feedback",
        feedback_site_id="docs",
        feedback_channel="",
        release="0.5.dev0",
        feedback_page_revision="rev-1",
        feedback_include=["**"],
        feedback_exclude=["search", "learn-ai/**"],
        feedback_sidebar_selectors=None,
        feedback_main_selectors=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_button_rating_positions_default_to_balanced_outer_counts():
    assert validate_buttons_ratings(None) == {
        "left_button_rating": "left",
        "right_button_rating": "right",
    }
    assert validate_config(config())["buttons_ratings"] == {
        "left_button_rating": "left",
        "right_button_rating": "right",
    }


def test_button_rating_positions_are_independently_configurable_and_partial():
    assert validate_buttons_ratings({
        "left_button_rating": "right",
        "right_button_rating": "right",
    }) == {
        "left_button_rating": "right",
        "right_button_rating": "right",
    }
    assert validate_buttons_ratings({"right_button_rating": "left"}) == {
        "left_button_rating": "left",
        "right_button_rating": "left",
    }


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"left_button_rating": "center"},
        {"left_button_rating": 1},
        {"unknown": "left"},
    ],
)
def test_button_rating_positions_reject_invalid_shapes_values_and_keys(value):
    with pytest.raises(FeedbackConfigError, match="feedback_buttons_ratings"):
        validate_buttons_ratings(value)


def test_https_and_localhost_http_endpoints_allowed():
    assert validate_endpoint("https://example.org/v1/feedback") == "https://example.org/v1/feedback"
    assert validate_endpoint("http://127.0.0.1:8000/v1/feedback") == "http://127.0.0.1:8000/v1/feedback"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/v1/feedback",
        "https://user:pass@example.org/v1/feedback",
        "https://example.org:8443/v1/feedback",
        "https://example.org/v1/feedback#frag",
        "ftp://example.org/x",
        "https://",
    ],
)
def test_unsafe_endpoints_rejected(url):
    with pytest.raises(FeedbackConfigError):
        validate_endpoint(url)


def test_feedback_endpoint_is_independent_from_assistant_profiles():
    cfg = config(feedback_endpoint="")
    cfg.ai_assistant_endpoint_default_profile = "default"
    cfg.ai_assistant_endpoint_profiles = {
        "default": {
            "base": "https://proxy.example.org",
            "feedback": "https://other.invalid/v1/feedback",
        }
    }
    assert resolve_endpoint(cfg) == ""
    with pytest.raises(FeedbackConfigError, match="explicit feedback_endpoint"):
        validate_config(cfg)


@pytest.mark.parametrize("name", [
    "feedback_page_enabled", "feedback_page_main", "feedback_quick_enabled",
    "feedback_detailed_enabled", "feedback_comment_enabled",
    "feedback_contributor_enabled", "feedback_counter_enabled",
])
def test_boolean_config_is_not_truthy_coerced(name):
    with pytest.raises(FeedbackConfigError, match="boolean"):
        validate_config(config(**{name: "false"}))


def test_enabled_interactive_feedback_requires_endpoint():
    with pytest.raises(FeedbackConfigError, match="explicit feedback_endpoint"):
        validate_config(config(feedback_endpoint=""))


def test_enabled_feedback_requires_an_interaction_mode():
    with pytest.raises(FeedbackConfigError, match="quick and/or detailed"):
        validate_config(config(feedback_quick_enabled=False, feedback_detailed_enabled=False))


def test_disabled_feedback_may_have_no_endpoint():
    got = validate_config(config(feedback_page_enabled=False, feedback_endpoint=""))
    assert got["endpoint"] == ""


def test_page_revision_control_character_rejected():
    with pytest.raises(FeedbackConfigError):
        validate_config(config(feedback_page_revision="bad\nrev"))


def test_include_exclude_patterns_are_deterministic():
    cfg = validate_config(config())
    assert page_enabled("guide/install", include=cfg["include"], exclude=cfg["exclude"])
    assert not page_enabled("learn-ai/topic", include=cfg["include"], exclude=cfg["exclude"])


def test_invalid_selector_payload_rejected():
    with pytest.raises(FeedbackConfigError):
        validate_config(config(feedback_sidebar_selectors=["</script>"]))


@pytest.mark.parametrize("path", ["/feedback", "feedback/", "../feedback", "feedback/../x", "feedback//x", "feedback/./x"])
def test_feedback_storage_path_rejects_absolute_trailing_and_traversal_forms(path):
    raw = [{
        "id": "primary", "label": "Primary", "authority": "feedback",
        "provider": "github", "role": "primary", "repo": "org/repo",
        "branch": "main", "paths": {"feedback": path},
        "token_env": ["FEEDBACK_GITHUB_TOKEN"],
    }]
    with pytest.raises(FeedbackServiceConfigError, match="feedback path"):
        parse_storage_targets(raw)


def test_provider_repo_rejects_dot_path_segments():
    for repo in ["../repo", "org/..", "./repo", "org/."]:
        raw = [{
            "id": "primary", "label": "Primary", "authority": "feedback",
            "provider": "github", "role": "primary", "repo": repo,
            "branch": "main", "paths": {"feedback": "feedback"},
            "token_env": ["FEEDBACK_GITHUB_TOKEN"],
        }]
        with pytest.raises(FeedbackServiceConfigError, match="owner/repo"):
            parse_storage_targets(raw)


def test_sqlite_memory_database_is_rejected_because_connections_are_per_operation():
    with pytest.raises(FeedbackServiceConfigError, match=":memory:"):
        parse_storage_targets([{
            "id": "primary", "label": "SQLite", "authority": "feedback",
            "provider": "sqlite", "role": "primary", "database": ":memory:",
        }])


def test_public_config_rejects_invalid_unicode_early():
    cfg = config(feedback_page_revision="\ud800")
    with pytest.raises(FeedbackConfigError, match="invalid Unicode"):
        validate_config(cfg)


@pytest.mark.parametrize(
    ("release", "channel"),
    [
        ("0.5.dev0", "dev"),
        ("0.5.dev0+git.20261212.a49dcf8", "dev"),
        ("0.5.0rc1.dev3", "dev"),
        ("0.5.1", "0.5"),
        ("0.5.0rc1", "0.5"),
        ("0.4.0.post11", "0.4"),
        ("0.4.0.post11+git.20260412.64b40d9", "0.4"),
        ("1.0", "1.0"),
        ("10.12.3", "10.12"),
    ],
)
def test_channel_for_release_maps_dev_and_series(release, channel):
    assert channel_for_release(release) == channel


@pytest.mark.parametrize(
    "release", ["", "v0.5", "0.5.0RC1", "0.05", "0.5-1", "0", "latest", None, 5]
)
def test_channel_for_release_refuses_non_canonical_versions(release):
    with pytest.raises(FeedbackConfigError, match="set feedback_channel"):
        channel_for_release(release)


def test_channel_is_derived_from_release_when_blank():
    assert validate_config(config())["channel"] == "dev"
    assert validate_config(config(release="0.5.2"))["channel"] == "0.5"


def test_explicit_channel_wins_and_is_validated():
    assert validate_config(config(feedback_channel="latest", release=""))["channel"] == (
        "latest"
    )
    with pytest.raises(FeedbackConfigError, match="feedback_channel"):
        validate_config(config(feedback_channel="Latest"))


def test_enabled_site_without_a_derivable_channel_stops_the_build():
    with pytest.raises(FeedbackConfigError, match="set feedback_channel"):
        validate_config(config(release="v0.5"))


def test_disabled_site_needs_no_channel():
    assert validate_config(config(feedback_page_enabled=False, release=""))["channel"] == ""


# -- feedback_events_dir -------------------------------------------------------


def test_a_blank_events_dir_means_no_counters(tmp_path):
    assert resolve_events_dir("", site_id="docs", channel="dev", source_root=tmp_path) is None


def test_the_events_dir_renders_site_and_channel_inside_the_source(tmp_path):
    folder = resolve_events_dir(
        "_feedback/{site_id}/{channel}", site_id="docs", channel="0.5", source_root=tmp_path
    )
    assert folder == tmp_path / "_feedback" / "docs" / "0.5"


@pytest.mark.parametrize("value", ["_feedback/{branch}", "_feedback/{channel", "a/}b", "{0}"])
def test_the_events_dir_may_use_only_site_and_channel(tmp_path, value):
    with pytest.raises(FeedbackConfigError, match="only {site_id} and {channel}"):
        resolve_events_dir(value, site_id="docs", channel="dev", source_root=tmp_path)


@pytest.mark.parametrize(
    "value",
    ["/abs", "C:feedback", "\\feedback", "../outside", "a/../../x", "a\\b", "a//b", "a/./b", "a/"],
)
def test_the_events_dir_must_stay_inside_the_source(tmp_path, value):
    with pytest.raises(FeedbackConfigError, match="relative folder inside"):
        resolve_events_dir(value, site_id="docs", channel="dev", source_root=tmp_path)


def test_the_events_dir_needs_a_source_directory():
    with pytest.raises(FeedbackConfigError, match="needs the documentation source"):
        resolve_events_dir("_feedback", site_id="docs", channel="dev", source_root=None)


def test_the_events_dir_may_not_leave_the_source_through_a_link(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    try:
        (source / "_feedback").symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not permitted here")
    with pytest.raises(FeedbackConfigError, match="through a symbolic link"):
        resolve_events_dir("_feedback/dev", site_id="docs", channel="dev", source_root=source)


def test_the_events_dir_must_be_a_string(tmp_path):
    with pytest.raises(FeedbackConfigError):
        resolve_events_dir(["_feedback"], site_id="docs", channel="dev", source_root=tmp_path)
