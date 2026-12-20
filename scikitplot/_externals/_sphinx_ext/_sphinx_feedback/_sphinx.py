"""Sphinx adapter for generic page feedback."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import ClassVar

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.errors import ConfigError
from sphinx.util import logging as sphinx_logging
from sphinx.util.docutils import SphinxDirective

from . import __version__
from ._aggregate import count_event_files
from ._config import (
    FeedbackConfigError,
    page_enabled,
    resolve_events_dir,
    validate_config,
)

_ASSETS = Path(__file__).parent / "_static"
logger = sphinx_logging.getLogger(__name__)
_ENV_VERSION = 4
#: Counted pages kept in the environment, to rewrite pages whose count changed.
_ENV_COUNTS = "sphinx_feedback_counts"


class FeedbackMount(nodes.General, nodes.Element):
    """Explicit theme-independent feedback mount point."""


class FeedbackDirective(SphinxDirective):
    """Insert an explicit mount that shares the page's single controller."""

    has_content = False
    optional_arguments = 0
    option_spec: ClassVar = {"layout": directives.unchanged}

    def run(self):
        layout = str(self.options.get("layout", "compact") or "compact").strip().lower()
        if layout not in {"compact", "full"}:
            raise self.error("feedback: layout must be 'compact' or 'full'")
        node = FeedbackMount()
        node["layout"] = layout
        return [node]


def _visit_html(translator, node):
    layout = str(node.get("layout", "compact"))
    translator.body.append(
        '<div class="sphinx-feedback-mount" data-sphinx-feedback-mount '
        f'data-sphinx-feedback-layout="{layout}"></div>'
    )
    raise nodes.SkipNode


def _visit_other(translator, node):
    raise nodes.SkipNode


def _depart_noop(translator, node):
    return None


def _append_unique_config_path(config, name: str, path: Path) -> None:
    values = list(getattr(config, name, ()) or ())
    text = str(path)
    if text not in values:
        values.append(text)
    setattr(config, name, values)


def _configure(app, config) -> None:
    folder = None
    counts = None
    try:
        normalized = validate_config(config)
        if (
            normalized["page_enabled"]
            and normalized["counter_enabled"]
            and normalized["counter_source"] == "embedded"
        ):
            folder = resolve_events_dir(
                config.feedback_events_dir,
                site_id=normalized["site_id"],
                channel=normalized["channel"],
                source_root=getattr(app, "confdir", None),
            )
            if folder is not None:
                try:
                    counts = count_event_files(
                        folder,
                        site_id=normalized["site_id"],
                        channel=normalized["channel"],
                        page_revision=normalized["page_revision"],
                    )
                except ValueError as exc:
                    raise FeedbackConfigError(str(exc)) from exc
    except FeedbackConfigError as exc:
        raise ConfigError(str(exc)) from exc
    if normalized["page_enabled"]:
        # Visible with ``sphinx-build -v``; one line answers "what did this
        # build publish?" without opening the HTML.
        logger.verbose(
            "[feedback] site_id=%s channel=%s endpoint=%s counters=%s events=%s "
            "files=%s counted=%s skipped=%s",
            normalized["site_id"],
            normalized["channel"],
            normalized["endpoint"] or "-",
            normalized["counter_source"] if normalized["counter_enabled"] else "off",
            folder if folder is not None else "-",
            counts.files if counts else 0,
            counts.counted if counts else 0,
            counts.skipped if counts else 0,
        )
    app._sphinx_feedback_config = normalized
    # ``None``: counters unknown (hidden). A dict: every reviewed event of
    # this site and channel, so a page absent from it has zero.
    app._sphinx_feedback_counts = counts.pages if counts is not None else None
    if normalized["page_enabled"]:
        _append_unique_config_path(config, "html_static_path", _ASSETS)


def _builder_inited(app) -> None:
    if getattr(app.builder, "format", "") != "html":
        return
    normalized = getattr(app, "_sphinx_feedback_config", None)
    if not normalized or not normalized["page_enabled"]:
        return
    app.add_css_file("sphinx-feedback.css", priority=690)
    app.add_js_file("sphinx-feedback.js", defer="defer", priority=691)


def _safe_script_json(payload: dict) -> str:
    return (
        json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
        .replace(">", "\\u003e")
    )


def _page_context(app, pagename, templatename, context, doctree) -> None:
    if doctree is None or getattr(app.builder, "format", "") != "html":
        return
    normalized = getattr(app, "_sphinx_feedback_config", None) or validate_config(
        app.config,
    )
    if not normalized["page_enabled"]:
        return
    explicit_mount = any(doctree.findall(FeedbackMount))
    if (
        normalized["position"] == "none"
        and not normalized["page_main"]
        and not explicit_mount
    ):
        return
    if not page_enabled(
        pagename,
        include=normalized["include"],
        exclude=normalized["exclude"],
    ):
        return
    counts = getattr(app, "_sphinx_feedback_counts", None)
    counter = None
    if (
        counts is not None
        and normalized["counter_enabled"]
        and normalized["counter_source"] == "embedded"
    ):
        # Exact sign counts: positive/negative are never inferred from
        # score and count, which -5..+5 ratings and neutral 0 make ambiguous.
        counter = dict(counts.get(pagename) or _ZERO_COUNTER)
    page_revision = normalized["page_revision"]
    payload = {
        "contract": "page.feedback-config.v2",
        "enabled": True,
        "site_id": normalized["site_id"],
        "channel": normalized["channel"],
        "page_id": pagename,
        "page_revision": page_revision,
        "endpoint": normalized["endpoint"],
        "position": normalized["position"],
        "fallback": normalized["fallback"],
        "page_main": normalized["page_main"],
        "quick_enabled": normalized["quick_enabled"],
        "buttons_ratings": dict(normalized["buttons_ratings"]),
        "detailed_enabled": normalized["detailed_enabled"],
        "comment_enabled": normalized["comment_enabled"],
        "contributor_enabled": normalized["contributor_enabled"],
        "sidebar_selectors": list(normalized["sidebar_selectors"]),
        "main_selectors": list(normalized["main_selectors"]),
        "counter": counter,
    }
    script = (
        '<script type="application/json" id="sphinx-feedback-config">'
        + _safe_script_json(payload)
        + "</script>"
    )
    context["metatags"] = str(context.get("metatags", "")) + script
    return


_ZERO_COUNTER = {
    "count": 0,
    "score": 0,
    "positive_count": 0,
    "negative_count": 0,
    "neutral_count": 0,
}


def _outdated_counts(app, env, added, changed, removed):
    """
    Return the pages whose counter changed since the last build.

    Notes
    -----
    **Developer notes.** Counters come from event files, not from page
    sources, so Sphinx would not rewrite a page whose count changed. The
    counted pages are kept in the environment; every page whose tally (or
    whose counter being shown at all) differs is returned as outdated.
    """
    current = getattr(app, "_sphinx_feedback_counts", None)
    previous = getattr(env, _ENV_COUNTS, None)
    setattr(env, _ENV_COUNTS, current)
    if previous == current:
        return []
    if previous is None or current is None:
        return sorted(env.found_docs)
    keys = set(previous) | set(current)
    return sorted(
        docname
        for docname in keys
        if previous.get(docname) != current.get(docname) and docname in env.found_docs
    )


def setup_extension(app):
    """Register the independent page-feedback extension."""
    if getattr(app, "_sphinx_feedback_registered", False):
        return {
            "version": __version__,
            "env_version": _ENV_VERSION,
            "parallel_read_safe": True,
            "parallel_write_safe": True,
        }
    root = __package__.rsplit(".", 1)[0]
    import_module(root + "._extension_setup").check_namespace(app, root)

    app.add_config_value("feedback_page_enabled", False, "html")
    app.add_config_value("feedback_position", "sidebar", "html")
    app.add_config_value("feedback_page_main", True, "html")
    app.add_config_value("feedback_position_fallback", "main-bottom", "html")
    app.add_config_value("feedback_quick_enabled", True, "html")
    app.add_config_value(
        "feedback_buttons_ratings",
        {"left_button_rating": "left", "right_button_rating": "right"},
        "html",
    )
    app.add_config_value("feedback_detailed_enabled", True, "html")
    app.add_config_value("feedback_comment_enabled", True, "html")
    app.add_config_value("feedback_contributor_enabled", True, "html")
    app.add_config_value("feedback_counter_enabled", True, "html")
    app.add_config_value("feedback_counter_source", "embedded", "html")
    app.add_config_value("feedback_endpoint", "", "html")
    # "strict" | "private-network" | "any"; see _network.py.
    app.add_config_value("feedback_endpoint_policy", "strict", "html")
    app.add_config_value("feedback_private_host_suffixes", [], "html")
    app.add_config_value("feedback_site_id", "docs", "html")
    # Blank: derived from ``release`` (``0.5.dev0`` -> ``dev``, ``0.5.1`` -> ``0.5``).
    app.add_config_value("feedback_channel", "", "html")
    app.add_config_value("feedback_page_revision", "", "html")
    # Folder of stored event files, relative to conf.py; may use {site_id}
    # and {channel} (for example "_feedback/{channel}"). Blank: no counters.
    app.add_config_value("feedback_events_dir", "", "html")
    app.add_config_value("feedback_include", ["**"], "html")
    app.add_config_value(
        "feedback_exclude", ["search", "genindex", "py-modindex", "404"], "html"
    )
    app.add_config_value("feedback_sidebar_selectors", None, "html")
    app.add_config_value("feedback_main_selectors", None, "html")
    app.add_node(
        FeedbackMount,
        html=(_visit_html, _depart_noop),
        latex=(_visit_other, _depart_noop),
        text=(_visit_other, _depart_noop),
        man=(_visit_other, _depart_noop),
        texinfo=(_visit_other, _depart_noop),
    )
    app.add_directive("feedback", FeedbackDirective)
    app.connect("config-inited", _configure)
    app.connect("builder-inited", _builder_inited)
    app.connect("html-page-context", _page_context, priority=880)
    app.connect("env-get-outdated", _outdated_counts)
    app._sphinx_feedback_registered = True
    return {
        "version": __version__,
        "env_version": _ENV_VERSION,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
