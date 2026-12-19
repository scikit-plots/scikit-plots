"""
Real Sphinx builds: any site, with or without the AI assistant.

Notes
-----
The other tests check the adapter's pieces; these run ``sphinx.application``
end to end, because the failure they guard only appears in a build: a site
whose ``feedback_site_id`` differs from the packaged snapshot stopped at
``config-inited`` ("feedback aggregate site_id does not match
feedback_site_id"), so one Scikit-Plots site built and the other did not.
"""

from __future__ import annotations

import io
import json
import re
import runpy
from pathlib import Path

import pytest

sphinx_application = pytest.importorskip("sphinx.application")
from sphinx.errors import ConfigError  # noqa: E402
from sphinx.util.docutils import docutils_namespace  # noqa: E402

from ... import _sphinx_feedback as _package  # noqa: E402

PACKAGE = Path(_package.__file__).resolve().parent
EXAMPLE = PACKAGE / "_example_conf.py"
#: Extension names are built from the imported package (Rule 142): the same
#: test runs whether the stack is ``scikitplot._externals._sphinx_ext`` or a
#: stand-in parent, and a mismatch with the assistant's root cannot happen.
EXTENSION = _package.__name__
ASSISTANT = _package.__name__.rpartition(".")[0] + "._sphinx_ai_assistant"
CONFIG_SCRIPT = re.compile(
    r'<script type="application/json" id="sphinx-feedback-config">(.*?)</script>',
    re.DOTALL,
)


def _example_values() -> dict:
    """Return the ``feedback_*`` values ``_example_conf.py`` assigns."""
    namespace = runpy.run_path(str(EXAMPLE))
    return {k: v for k, v in namespace.items() if k.startswith("feedback_")}


ENDPOINT = "https://feedback.example.org/v1/feedback"


def _build(tmp_path: Path, conf: dict, *, extensions=(EXTENSION,), files=None):
    """Build a one-page HTML site and return ``(page_config, html)``."""
    # Every real conf.py has a ``release`` (Sphinx defaults it to ""); this
    # one matches the library's development docs, whose channel is ``dev``.
    conf = {"release": "0.5.dev0", "feedback_endpoint": ENDPOINT, **conf}
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    lines = [
        f"extensions = {list(extensions)!r}",
        'html_theme = "basic"',
        *(f"{key} = {value!r}" for key, value in conf.items()),
    ]
    (src / "conf.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (src / "index.rst").write_text("Title\n=====\n\nBody.\n", encoding="utf-8")
    for relative, payload in (files or {}).items():
        target = src / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload), encoding="utf-8")
    # ``sphinx-build`` runs every application inside ``docutils_namespace``:
    # the nodes, directives and roles an application registers live in
    # docutils' process-wide tables. Without it they outlive this test, and the
    # next real build in the process warns "already registered" (round 32).
    with docutils_namespace():
        app = sphinx_application.Sphinx(
            str(src),
            str(src),
            str(out),
            str(tmp_path / "doctrees"),
            "html",
            status=None,
            warning=io.StringIO(),
            freshenv=True,
        )
        app.build()
    html = (out / "index.html").read_text(encoding="utf-8")
    match = CONFIG_SCRIPT.search(html)
    return (json.loads(match.group(1)) if match else None), html


def _snapshot(site_id: str, *, channel: str = "dev", complete: bool = True) -> dict:
    return {
        "contract": "page.feedback-aggregate.v4",
        "site_id": site_id,
        "channel": channel,
        "complete": complete,
        "pages": {},
    }


def test_example_conf_builds_a_standalone_site(tmp_path):
    values = _example_values()
    config, html = _build(tmp_path, values)
    assert config["site_id"] == values["feedback_site_id"]
    assert config["endpoint"] == values["feedback_endpoint"]
    assert config["page_id"] == "index"
    assert config["counter"] is None  # no snapshot: unknown, not zero
    assert "sphinx-feedback.js" in html
    assert "ai-assistant" not in html


@pytest.mark.parametrize("site_id", ["scikit-plots", "my-docs"])
def test_any_site_id_builds_without_a_snapshot(tmp_path, site_id):
    config, _ = _build(
        tmp_path,
        {"feedback_page_enabled": True, "feedback_site_id": site_id},
    )
    assert config["site_id"] == site_id
    assert config["counter"] is None


def test_site_snapshot_beside_conf_py_gives_known_zero(tmp_path):
    config, _ = _build(
        tmp_path,
        {
            "feedback_page_enabled": True,
            "feedback_site_id": "scikit-plots",
            "feedback_aggregate_file": "_page_feedback/aggregate.json",
        },
        files={"_page_feedback/aggregate.json": _snapshot("scikit-plots")},
    )
    assert config["counter"] == {
        "count": 0,
        "score": 0,
        "positive_count": 0,
        "negative_count": 0,
        "neutral_count": 0,
    }


def test_packaged_snapshot_still_serves_its_own_site(tmp_path):
    packaged = json.loads(
        (PACKAGE / "_static" / "page-feedback-aggregate.json").read_text("utf-8")
    )
    config, _ = _build(
        tmp_path,
        {
            "feedback_page_enabled": True,
            "feedback_site_id": packaged["site_id"],
            "feedback_channel": packaged["channel"],
            "feedback_aggregate_file": "/page-feedback-aggregate.json",
        },
    )
    assert config["site_id"] == packaged["site_id"]
    assert config["channel"] == packaged["channel"]
    assert config["counter"]["count"] == 0


def test_packaged_snapshot_of_another_site_fails_closed(tmp_path):
    with pytest.raises(ConfigError, match="site_id does not match"):
        _build(
            tmp_path,
            {
                "feedback_page_enabled": True,
                "feedback_site_id": "scikit-plots",
                "feedback_aggregate_file": "/page-feedback-aggregate.json",
            },
        )


@pytest.mark.parametrize(
    "selector",
    ["../outside.json", "a/../../outside.json", "a\\b.json", "C:/x.json", "a//b.json"],
)
def test_site_snapshot_cannot_leave_the_source_directory(tmp_path, selector):
    (tmp_path / "outside.json").write_text(
        json.dumps(_snapshot("my-docs")), encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="feedback_aggregate_file"):
        _build(
            tmp_path,
            {
                "feedback_page_enabled": True,
                "feedback_site_id": "my-docs",
                "feedback_aggregate_file": selector,
            },
        )


def test_site_snapshot_symlink_out_of_the_source_directory_is_refused(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_snapshot("my-docs")), encoding="utf-8")
    src = tmp_path / "src"
    src.mkdir()
    try:
        (src / "link.json").symlink_to(outside)
    except OSError:
        pytest.skip("this platform cannot create symlinks")
    # No conf.py: Sphinx then uses the source directory as confdir (-C).
    with docutils_namespace(), pytest.raises(
        ConfigError, match="stay inside the documentation source"
    ):
        sphinx_application.Sphinx(
            str(src),
            None,
            str(tmp_path / "out"),
            str(tmp_path / "doctrees"),
            "html",
            confoverrides={
                "extensions": EXTENSION,
                "feedback_page_enabled": True,
                "feedback_site_id": "my-docs",
                "release": "0.5.dev0",
                "feedback_aggregate_file": "link.json",
                "feedback_endpoint": ENDPOINT,
            },
            status=None,
            warning=io.StringIO(),
            freshenv=True,
        )


def test_builds_alongside_the_ai_assistant(tmp_path):
    pytest.importorskip(ASSISTANT)
    config, html = _build(
        tmp_path,
        {
            "feedback_page_enabled": True,
            "feedback_site_id": "scikit-plots",
            "feedback_endpoint": "https://feedback.example.org/v1/feedback",
            "ai_assistant_enabled": True,
            "html_baseurl": "https://docs.example.org/",
        },
        extensions=(EXTENSION, ASSISTANT),
    )
    assert config["site_id"] == "scikit-plots"
    assert config["endpoint"] == "https://feedback.example.org/v1/feedback"
    assert html.count('id="sphinx-feedback-config"') == 1


def test_page_config_carries_the_channel_derived_from_release(tmp_path):
    config, _ = _build(
        tmp_path, {"feedback_page_enabled": True, "feedback_site_id": "my-docs"}
    )
    assert config["contract"] == "page.feedback-config.v2"
    assert config["channel"] == "dev"


def test_release_series_and_explicit_channel_reach_the_page(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    config, _ = _build(
        tmp_path / "a",
        {"feedback_page_enabled": True, "feedback_site_id": "my-docs", "release": "0.5.1"},
    )
    assert config["channel"] == "0.5"
    config, _ = _build(
        tmp_path / "b",
        {
            "feedback_page_enabled": True,
            "feedback_site_id": "my-docs",
            "release": "",
            "feedback_channel": "latest",
        },
    )
    assert config["channel"] == "latest"


def test_unversioned_site_without_a_channel_stops_the_build(tmp_path):
    with pytest.raises(ConfigError, match="set feedback_channel"):
        _build(
            tmp_path,
            {"feedback_page_enabled": True, "feedback_site_id": "my-docs", "release": ""},
        )


def test_snapshot_of_another_channel_stops_the_build(tmp_path):
    with pytest.raises(ConfigError, match="channel does not match"):
        _build(
            tmp_path,
            {
                "feedback_page_enabled": True,
                "feedback_site_id": "scikit-plots",
                "feedback_aggregate_file": "_page_feedback/aggregate.json",
            },
            files={"_page_feedback/aggregate.json": _snapshot("scikit-plots", channel="0.5")},
        )
