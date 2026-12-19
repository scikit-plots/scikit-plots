from __future__ import annotations

from types import SimpleNamespace

import pytest

from .._config import (
    FeedbackConfigError,
    channel_for_release,
    load_aggregate,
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




def write_aggregate(path, *, site_id="docs", channel="dev", pages=None, **extra):
    import json
    payload = {
        "contract": "page.feedback-aggregate.v4",
        "site_id": site_id,
        "channel": channel,
        "pages": pages if pages is not None else {"guide/install": {
            "count": 2, "score": 1,
            "positive_count": 1, "negative_count": 0, "neutral_count": 1,
        }},
    }
    payload.update(extra)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_missing_aggregate_means_unknown_not_zero(tmp_path):
    assert load_aggregate(tmp_path, "", expected_site_id="docs", expected_channel="dev") == {}


def test_site_scoped_aggregate_loads(tmp_path):
    path = tmp_path / "feedback.json"
    write_aggregate(path)
    assert load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev") == {
        "guide/install": {
            "count": 2, "score": 1,
            "positive_count": 1, "negative_count": 0, "neutral_count": 1,
        }
    }


def test_aggregate_site_mismatch_fails_closed(tmp_path):
    path = tmp_path / "feedback.json"
    write_aggregate(path, site_id="other")
    with pytest.raises(FeedbackConfigError, match="site_id"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


def test_aggregate_path_must_be_root_relative_and_cannot_escape_asset_root(tmp_path):
    for configured in (
        "feedback.json",
        "../outside.json",
        "/../outside.json",
        "//outside.json",
        "/x/../outside.json",
        "/feedback.json?x=1",
        "/feedback.json#x",
        "/x\\feedback.json",
    ):
        with pytest.raises(FeedbackConfigError):
            load_aggregate(tmp_path, configured, expected_site_id="docs", expected_channel="dev")


def test_source_relative_aggregate_loads_only_inside_source_root(tmp_path):
    packaged = tmp_path / "packaged"
    source = tmp_path / "source"
    (source / "_feedback").mkdir(parents=True)
    packaged.mkdir()
    write_aggregate(source / "_feedback" / "agg.json", site_id="site-b")
    write_aggregate(tmp_path / "outside.json", site_id="site-b")
    rows = load_aggregate(
        packaged, "_feedback/agg.json", expected_site_id="site-b", expected_channel="dev", source_root=source
    )
    assert rows["guide/install"]["count"] == 2
    # The packaged form still resolves under the packaged root only.
    with pytest.raises(FeedbackConfigError, match="Unable to read"):
        load_aggregate(
            packaged, "/_feedback/agg.json", expected_site_id="site-b", expected_channel="dev", source_root=source
        )
    for configured in ("../outside.json", "_feedback/../../outside.json", "C:x.json"):
        with pytest.raises(FeedbackConfigError, match="feedback_aggregate_file"):
            load_aggregate(
                packaged, configured, expected_site_id="site-b", expected_channel="dev", source_root=source
            )


def test_aggregate_rejects_impossible_score(tmp_path):
    path = tmp_path / "feedback.json"
    write_aggregate(path, pages={"x": {"count": 1, "score": 6, "positive_count": 1, "negative_count": 0, "neutral_count": 0}})
    with pytest.raises(FeedbackConfigError, match="impossible"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


def test_aggregate_rejects_unknown_top_level_field(tmp_path):
    path = tmp_path / "feedback.json"
    write_aggregate(path, telemetry=True)
    with pytest.raises(FeedbackConfigError, match="unsupported field"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")




def test_aggregate_rejects_duplicate_json_fields(tmp_path):
    path = tmp_path / "feedback.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"pages":{"guide/install":{"count":1,"count":2,"score":1,'
        '"positive_count":1,"negative_count":0,"neutral_count":0}}}',
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="duplicate field"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


def test_aggregate_rejects_nonfinite_json_numbers(tmp_path):
    path = tmp_path / "feedback.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"pages":{"guide/install":{"count":1,"score":NaN,'
        '"positive_count":1,"negative_count":0,"neutral_count":0}}}',
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="non-finite"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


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


def test_aggregate_pathological_integer_is_wrapped_as_config_error(tmp_path):
    path = tmp_path / "feedback.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"pages":{"guide/install":{"count":1,"score":' + "9" * 5000 + ','
        '"positive_count":1,"negative_count":0,"neutral_count":0}}}',
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="not valid UTF-8 JSON"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


def test_public_config_rejects_invalid_unicode_early():
    cfg = config(feedback_page_revision="\ud800")
    with pytest.raises(FeedbackConfigError, match="invalid Unicode"):
        validate_config(cfg)


def test_aggregate_loader_validates_expected_site_id_even_when_file_is_disabled(tmp_path):
    with pytest.raises(FeedbackConfigError, match="site_id"):
        load_aggregate(tmp_path, "", expected_site_id="../bad", expected_channel="dev")


def test_revisioned_aggregate_requires_exact_current_revision(tmp_path):
    path = tmp_path / "feedback.json"
    write_aggregate(
        path,
        pages={"guide/install": {
            "count": 2, "score": 1,
            "positive_count": 1, "negative_count": 0, "neutral_count": 1,
        }},
        page_revision="rev-2",
    )
    assert load_aggregate(
        tmp_path,
        "/feedback.json",
        expected_site_id="docs", expected_channel="dev",
        expected_page_revision="rev-2",
    )["guide/install"]["positive_count"] == 1

    with pytest.raises(FeedbackConfigError, match="does not match"):
        load_aggregate(
            tmp_path,
            "/feedback.json",
            expected_site_id="docs", expected_channel="dev",
            expected_page_revision="rev-3",
        )
    with pytest.raises(FeedbackConfigError, match="requires feedback_page_revision"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


@pytest.mark.parametrize("contract", ["page.feedback-aggregate.v1", "page.feedback-aggregate.v2"])
def test_retired_aggregate_contracts_are_rejected(tmp_path, contract):
    path = tmp_path / "feedback.json"
    path.write_text(
        '{"contract":"' + contract + '","site_id":"docs","pages":{}}\n',
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="contract must be page.feedback-aggregate.v4"):
        load_aggregate(tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev")


def test_distribution_v3_complete_snapshot_metadata_is_explicit(tmp_path):
    path = tmp_path / "feedback-v3-complete.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"complete":true,"pages":{}}\n',
        encoding="utf-8",
    )
    pages, metadata = load_aggregate(
        tmp_path,
        "/feedback-v3-complete.json",
        expected_site_id="docs", expected_channel="dev",
        return_metadata=True,
    )
    assert pages == {}
    assert metadata == {"contract": "page.feedback-aggregate.v4", "complete": True}


def test_distribution_v3_sparse_snapshot_defaults_to_unknown_coverage(tmp_path):
    path = tmp_path / "feedback-v3-sparse.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev","pages":{}}\n',
        encoding="utf-8",
    )
    pages, metadata = load_aggregate(
        tmp_path,
        "/feedback-v3-sparse.json",
        expected_site_id="docs", expected_channel="dev",
        return_metadata=True,
    )
    assert pages == {}
    assert metadata == {"contract": "page.feedback-aggregate.v4", "complete": False}


def test_distribution_v3_rejects_non_boolean_complete_marker(tmp_path):
    path = tmp_path / "feedback-v3-bad-complete.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"complete":"yes","pages":{}}\n',
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="complete must be a boolean"):
        load_aggregate(tmp_path, "/feedback-v3-bad-complete.json", expected_site_id="docs", expected_channel="dev")


def test_distribution_v3_loads_exact_sign_counts(tmp_path):
    path = tmp_path / "feedback-v3.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"pages":{"guide/install":{"count":6,"score":2,'
        '"positive_count":3,"negative_count":2,"neutral_count":1}}}\n',
        encoding="utf-8",
    )
    assert load_aggregate(tmp_path, "/feedback-v3.json", expected_site_id="docs", expected_channel="dev") == {
        "guide/install": {
            "count": 6,
            "score": 2,
            "positive_count": 3,
            "negative_count": 2,
            "neutral_count": 1,
        }
    }


@pytest.mark.parametrize(
    "entry,match",
    [
        ({"count": 3, "score": 0, "positive_count": 1, "negative_count": 1, "neutral_count": 0}, "sum exactly"),
        ({"count": 2, "score": 10, "positive_count": 1, "negative_count": 1, "neutral_count": 0}, "impossible"),
        ({"count": 1, "score": 1, "positive_count": -1, "negative_count": 1, "neutral_count": 1}, "non-negative"),
    ],
)
def test_distribution_v3_rejects_inconsistent_counts(tmp_path, entry, match):
    import json
    path = tmp_path / "bad-v3.json"
    path.write_text(
        json.dumps({
            "contract": "page.feedback-aggregate.v4",
            "site_id": "docs",
            "channel": "dev",
            "pages": {"guide/install": entry},
        }),
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match=match):
        load_aggregate(tmp_path, "/bad-v3.json", expected_site_id="docs", expected_channel="dev")


def test_distribution_v3_can_be_revision_pinned(tmp_path):
    path = tmp_path / "feedback-v3.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"page_revision":"rev-2","pages":{"guide/install":{"count":2,"score":0,'
        '"positive_count":1,"negative_count":1,"neutral_count":0}}}\n',
        encoding="utf-8",
    )
    assert load_aggregate(
        tmp_path, "/feedback-v3.json", expected_site_id="docs", expected_channel="dev", expected_page_revision="rev-2"
    )["guide/install"]["positive_count"] == 1


def test_distribution_v3_rejects_javascript_unsafe_numbers(tmp_path):
    import json
    path = tmp_path / "unsafe-v3.json"
    path.write_text(
        json.dumps({
            "contract": "page.feedback-aggregate.v4",
            "site_id": "docs",
            "channel": "dev",
            "pages": {
                "guide/install": {
                    "count": 9007199254740992,
                    "score": 0,
                    "positive_count": 0,
                    "negative_count": 0,
                    "neutral_count": 9007199254740992,
                }
            },
        }),
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="JavaScript-safe"):
        load_aggregate(tmp_path, "/unsafe-v3.json", expected_site_id="docs", expected_channel="dev")


def test_distribution_v3_rejects_present_but_empty_page_revision(tmp_path):
    path = tmp_path / "empty-revision-v3.json"
    path.write_text(
        '{"contract":"page.feedback-aggregate.v4","site_id":"docs","channel":"dev",'
        '"page_revision":"","pages":{"guide/install":{"count":1,"score":1,'
        '"positive_count":1,"negative_count":0,"neutral_count":0}}}\n',
        encoding="utf-8",
    )
    with pytest.raises(FeedbackConfigError, match="non-empty and canonical"):
        load_aggregate(tmp_path, "/empty-revision-v3.json", expected_site_id="docs", expected_channel="dev")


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


def test_aggregate_of_another_channel_is_refused(tmp_path):
    write_aggregate(tmp_path / "feedback.json", channel="0.5")
    with pytest.raises(FeedbackConfigError, match="channel does not match"):
        load_aggregate(
            tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev"
        )


def test_aggregate_without_channel_is_refused(tmp_path):
    import json

    path = tmp_path / "feedback.json"
    write_aggregate(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["channel"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(FeedbackConfigError, match="channel does not match"):
        load_aggregate(
            tmp_path, "/feedback.json", expected_site_id="docs", expected_channel="dev"
        )


def test_loader_refuses_an_invalid_expected_channel(tmp_path):
    with pytest.raises(FeedbackConfigError, match="expected feedback aggregate channel"):
        load_aggregate(tmp_path, "", expected_site_id="docs", expected_channel="Dev")
