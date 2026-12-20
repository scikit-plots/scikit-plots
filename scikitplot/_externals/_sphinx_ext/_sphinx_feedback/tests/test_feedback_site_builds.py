"""
Real Sphinx builds: any site, with or without the AI assistant.

Notes
-----
The other tests check the adapter's pieces; these run ``sphinx.application``
end to end, because what they guard only appears in a build: counters come
from the event files a storage route writes into the docs source, counted at
``config-inited``, and a later build must rewrite a page whose count changed
even when its source did not.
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
from .._contracts import (  # noqa: E402
    build_feedback_event,
    page_digest,
    parse_feedback_request,
    repository_event_bytes,
)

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


def _event(digit: str, *, rating: int = 1, channel: str = "dev", site_id: str = "scikit-plots"):
    return build_feedback_event(
        parse_feedback_request(
            {
                "contract": "page.feedback-request.v2",
                "channel": channel,
                "action": "submit",
                "site_id": site_id,
                "page_id": "index",
                "feedback_id": "feedback-" + digit * 48,
                "rating": rating,
                "mode": "quick",
                "contributor": {"display_name": ""},
            }
        )
    )


def _store(folder: Path, *events) -> None:
    """Write *events* where the git and GitHub providers write them."""
    for item in events:
        target = folder / "pages" / page_digest(item["site_id"], "index")
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{item['feedback']['id']}.json").write_bytes(repository_event_bytes(item))


def _build(
    tmp_path: Path,
    conf: dict,
    *,
    extensions=(EXTENSION,),
    files=None,
    freshenv=True,
    pages=("index.rst",),
):
    """Build a one-page HTML site and return ``(page_config, html)``."""
    # Every real conf.py has a ``release`` (Sphinx defaults it to ""); this
    # one matches the library's development docs, whose channel is ``dev``.
    conf = {"release": "0.5.dev0", "feedback_endpoint": ENDPOINT, **conf}
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir(exist_ok=True)
    lines = [
        f"extensions = {list(extensions)!r}",
        'html_theme = "basic"',
        *(f"{key} = {value!r}" for key, value in conf.items()),
    ]
    sources = {"conf.py": "\n".join(lines) + "\n", **dict.fromkeys(pages, "Title\n=====\n\nBody.\n")}
    for name, text in sources.items():
        path = src / name
        # An unchanged file keeps its time, so a rebuild sees no source change.
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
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
            freshenv=freshenv,
        )
        app.build()
    html = (out / "index.html").read_text(encoding="utf-8")
    match = CONFIG_SCRIPT.search(html)
    return (json.loads(match.group(1)) if match else None), html


def test_example_conf_builds_a_standalone_site(tmp_path):
    values = _example_values()
    config, html = _build(tmp_path, values)
    assert config["site_id"] == values["feedback_site_id"]
    assert config["endpoint"] == values["feedback_endpoint"]
    assert config["page_id"] == "index"
    assert config["counter"] is None  # no events folder: unknown, not zero
    assert "sphinx-feedback.js" in html
    assert "ai-assistant" not in html


@pytest.mark.parametrize("site_id", ["scikit-plots", "my-docs"])
def test_any_site_id_builds_without_counters(tmp_path, site_id):
    config, _ = _build(
        tmp_path,
        {"feedback_page_enabled": True, "feedback_site_id": site_id},
    )
    assert config["site_id"] == site_id
    assert config["counter"] is None


#: A site that counts the events its route stores beside ``conf.py``.
COUNTING = {
    "feedback_page_enabled": True,
    "feedback_site_id": "scikit-plots",
    "feedback_events_dir": "_feedback/{channel}",
}


def test_the_build_counts_the_events_its_route_stored(tmp_path):
    _store(
        tmp_path / "src" / "_feedback" / "dev",
        _event("1", rating=1),
        _event("2", rating=-1),
        _event("3", rating=1),
        _event("4", channel="0.5"),  # another channel's folder in practice
        _event("5", site_id="other"),
    )
    config, _ = _build(tmp_path, COUNTING)
    assert config["counter"] == {
        "count": 3,
        "score": 1,
        "positive_count": 2,
        "negative_count": 1,
        "neutral_count": 0,
    }


def test_a_channel_with_no_events_yet_shows_known_zero(tmp_path):
    config, _ = _build(tmp_path, {**COUNTING, "release": "0.6.0"})
    assert config["channel"] == "0.6"
    assert config["counter"] == {
        "count": 0,
        "score": 0,
        "positive_count": 0,
        "negative_count": 0,
        "neutral_count": 0,
    }


def test_an_incremental_build_rewrites_only_the_pages_whose_count_changed(tmp_path):
    folder = tmp_path / "src" / "_feedback" / "dev"
    pages = ("index.rst", "other.rst")
    _store(folder, _event("1"))
    config, _ = _build(tmp_path, COUNTING, pages=pages)
    assert config["counter"]["count"] == 1
    other = tmp_path / "out" / "other.html"
    other_written = other.stat().st_mtime_ns
    # Same sources, one more merged review of "index": only its events changed.
    _store(folder, _event("2", rating=-1))
    config, _ = _build(tmp_path, COUNTING, freshenv=False, pages=pages)
    assert config["counter"]["count"] == 2
    assert config["counter"]["negative_count"] == 1
    assert other.stat().st_mtime_ns == other_written


def test_an_invalid_event_file_stops_the_build(tmp_path):
    bucket = tmp_path / "src" / "_feedback" / "dev" / "pages" / ("a" * 24)
    bucket.mkdir(parents=True)
    (bucket / ("feedback-" + "6" * 48 + ".json")).write_text('{"not": "an event"}', "utf-8")
    with pytest.raises(ConfigError, match="invalid feedback event file"):
        _build(tmp_path, COUNTING)


@pytest.mark.parametrize("folder", ["../outside", "a/../../outside", "C:/x", "a//b"])
def test_the_events_folder_cannot_leave_the_source_directory(tmp_path, folder):
    with pytest.raises(ConfigError, match="feedback_events_dir"):
        _build(tmp_path, {**COUNTING, "feedback_events_dir": folder})


def test_an_events_folder_linked_out_of_the_source_directory_is_refused(tmp_path):
    outside = tmp_path / "outside"
    _store(outside, _event("1"))
    src = tmp_path / "src"
    src.mkdir()
    try:
        (src / "_feedback").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this platform cannot create symlinks")
    with pytest.raises(ConfigError, match="symbolic link"):
        _build(tmp_path, {**COUNTING, "feedback_events_dir": "_feedback"})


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
