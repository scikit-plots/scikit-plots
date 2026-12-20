"""
Page feedback: the proxy's routes and each site's counted folder agree.

Notes
-----
The proxy and its routes travel with the extension stack, so the tests of
those run in every checkout. The site's ``conf.py`` exists only
in a documentation checkout; the tests that read it skip elsewhere and say
why. Paths come from :mod:`tests._paths`, which finds the documentation source
by what is on disk. An earlier version counted parent directories, pointed at
a ``conf.py`` that exists in neither checkout, and failed at collection.
"""
from __future__ import annotations

import json
import re

import pytest

from .. import _paths
from .._paths import DOCS_SOURCE_ROOT, RUNTIME_ROOT, STACK_ROOT

PROXY_APP = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "_server.py"
#: Where the counter snapshot was packaged before builds counted events.
RETIRED_PACKAGED_SNAPSHOT = (
    STACK_ROOT / "_sphinx_feedback" / "_static" / "page-feedback-aggregate.json"
)

PROXY_TEXT = PROXY_APP.read_text(encoding="utf-8")
#: Where the proxy stores each site's and channel's feedback by default.
PROXY_ROUTES = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "page_feedback_routes.json"
#: The repository that owns each public site, and so reviews its feedback.
SITE_REPOSITORIES = {
    "scikit-plots": "scikit-plots/scikit-plots",
    "scikit-plots-learn": "scikit-plots/learn",
}


def _site_conf_text() -> str:
    """Return the site's ``conf.py``, or skip where there is no site."""
    if DOCS_SOURCE_ROOT is None:
        pytest.skip(
            "no documentation source owns this stack in this checkout; the "
            "site configuration is tested in the documentation checkout"
        )
    return (DOCS_SOURCE_ROOT / "conf.py").read_text(encoding="utf-8")


def _proxy_default_site_ids() -> set[str]:
    """Return the proxy's default ``FEEDBACK_ALLOWED_SITE_IDS`` entries."""
    match = re.search(
        r"^_PAGE_FEEDBACK_DEFAULT_SITE_IDS: tuple\[str, \.\.\.\] = \(([^)]*)\)$",
        PROXY_TEXT,
        re.MULTILINE,
    )
    assert match, "the proxy no longer declares its default feedback site allowlist"
    assert '",".join(_PAGE_FEEDBACK_DEFAULT_SITE_IDS)' in PROXY_TEXT
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def _conf_site_id(conf_text: str) -> str:
    """Return the literal ``feedback_site_id`` a ``conf.py`` assigns."""
    match = re.search(r'^feedback_site_id = "([^"]+)"$', conf_text, re.MULTILINE)
    assert match, "conf.py does not assign a literal feedback_site_id"
    return match.group(1)


def _library_docs_conf():
    """Return the library checkout's ``docs/source/conf.py``, or skip."""
    try:
        root = _paths.REPOSITORY_ROOT
    except RuntimeError:
        pytest.skip("no repository plane in this checkout; the library site is not here")
    conf = root / "docs" / "source" / "conf.py"
    if not conf.is_file():
        pytest.skip("this checkout has no docs/source/conf.py")
    return conf


def test_proxy_generic_feedback_site_authority_lists_both_public_sites():
    # learn: https://scikit-plots-learn.readthedocs.io; library:
    # https://scikit-plots.github.io. One allowlisted site and the other
    # rejected with 422 site_not_allowed is the failure this guards.
    assert {"scikit-plots-learn", "scikit-plots"} <= _proxy_default_site_ids()


def test_site_feedback_site_id_matches_the_proxy_authority():
    assert _conf_site_id(_site_conf_text()) in _proxy_default_site_ids()


def _assert_counts_the_routes_folder(conf_path, text: str) -> None:
    """The folder ``conf.py`` counts is the folder its site's route stores into."""
    site_id = _conf_site_id(text)
    routes = json.loads(PROXY_ROUTES.read_text(encoding="utf-8"))["routes"]
    (route,) = [route for route in routes if route["site_id"] == site_id]
    (primary,) = [t for t in route["storage"] if t["role"] == "primary"]
    match = re.search(r'^feedback_events_dir = "([^"]*)"$', text, re.MULTILINE)
    assert match, "conf.py does not assign a literal feedback_events_dir"
    # conf.py sits in docs/source of the repository the route writes to.
    assert conf_path.parent.as_posix().endswith("docs/source")
    assert primary["paths"]["feedback"] == "docs/source/" + match.group(1)
    assert 'feedback_counter_enabled = True' in text
    assert 'feedback_counter_source = "embedded"' in text
    assert "feedback_aggregate_file" not in text


def test_library_site_feedback_is_served_by_the_proxy():
    conf = _library_docs_conf()
    text = conf.read_text(encoding="utf-8")
    assert _conf_site_id(text) in _proxy_default_site_ids()
    _assert_counts_the_routes_folder(conf, text)


def test_site_feedback_counters_read_the_folder_its_route_stores_into():
    text = _site_conf_text()
    _assert_counts_the_routes_folder(DOCS_SOURCE_ROOT / "conf.py", text)


def test_no_counter_snapshot_is_packaged():
    # Builds count stored events; a packaged snapshot would be one site's
    # stale counts shipped to every site.
    assert not RETIRED_PACKAGED_SNAPSHOT.exists()


def test_proxy_validates_generic_feedback_authority_before_rate_limit_admission():
    start = PROXY_TEXT.index("async def _page_feedback_dispatch")
    end = PROXY_TEXT.index('@app.post("/v1/feedback")', start)
    body = PROXY_TEXT[start:end]
    assert body.index("PAGE_FEEDBACK_SERVICE.validate_request") < body.index(
        "_consume_page_feedback_rate"
    )


def test_proxy_feedback_route_accepts_only_current_generic_contract():
    start = PROXY_TEXT.index('@app.post("/v1/feedback")')
    body = PROXY_TEXT[start:]
    assert 'return await _page_feedback_dispatch(request, raw)' in body
    assert 'telemetryConsent' not in body
    assert 'FEEDBACK_PERSIST_ENABLED' not in body
    assert 'normalize_feedback_record' not in body

    dispatch_start = PROXY_TEXT.index("async def _page_feedback_dispatch")
    dispatch_end = PROXY_TEXT.index('@app.post("/v1/feedback")', dispatch_start)
    dispatch = PROXY_TEXT[dispatch_start:dispatch_end]
    assert 'decode_page_feedback_request(raw)' in dispatch
    assert 'PAGE_FEEDBACK_SERVICE.validate_request' in dispatch
    assert 'page_feedback_request_hash(validated_payload)' in dispatch


def test_proxy_has_no_legacy_assistant_feedback_telemetry_fallback():
    assert 'Explicit feedback telemetry permission is required.' not in PROXY_TEXT
    assert 'FEEDBACK_TELEMETRY_CONSENT_VERSION' not in PROXY_TEXT
    assert 'FEEDBACK_TELEMETRY_SCHEMA_VERSION' not in PROXY_TEXT
    assert 'FEEDBACK_PERSIST_ENABLED' not in PROXY_TEXT
    assert 'normalize_feedback_record' not in PROXY_TEXT


def test_shipped_routes_send_each_sites_feedback_to_its_own_repository():
    payload = json.loads(PROXY_ROUTES.read_text(encoding="utf-8"))
    assert payload["contract"] == "page.feedback-routes.v1"
    routes = {route["site_id"]: route for route in payload["routes"]}
    assert set(routes) == set(SITE_REPOSITORIES) == _proxy_default_site_ids()
    for site_id, route in routes.items():
        assert route["channels"] == ["*"]
        (primary,) = route["storage"]
        assert primary["provider"] == "github"
        assert primary["role"] == "primary"
        assert primary["repo"] == SITE_REPOSITORIES[site_id]
        # One folder per channel, beside the docs source and outside _static,
        # so dev and release feedback never mix and never ship as an asset.
        assert primary["paths"]["feedback"] == "docs/source/_feedback/{channel}"
        assert "token" not in json.dumps(primary).lower()


def test_proxy_defaults_to_the_shipped_routes_only_without_an_operator_topology():
    assert 'with_name("page_feedback_routes.json")' in PROXY_TEXT
    assert '("FEEDBACK_ROUTES_FILE", *PAGE_FEEDBACK_STATIC_TOPOLOGY_ENVS)' in PROXY_TEXT
    # The old single-target defaults would conflict with the routes file.
    assert "FEEDBACK_GITHUB_REPOSITORY" not in PROXY_TEXT
    assert "FEEDBACK_GITHUB_PATH" not in PROXY_TEXT
