# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_sphinx.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Sphinx-only nodes, configuration, and application-local lifecycle hooks."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import ClassVar

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx import addnodes
from sphinx.errors import ConfigError
from sphinx.util import logging as logging_sphinx
from sphinx.util.docutils import SphinxDirective
from sphinx.util.osutil import relative_uri

from .._sphinx_collection.show_more import USUAL, check_show_more
from . import __version__
from ._endpoint import RUNTIMES, EndpointError, normalize_endpoint, page_script
from ._explorer import LISTS, setup_explorer
from ._generation import feedback_outdated_documents
from ._materialize import materialize
from ._media import addresses, files, not_in_the_site, without_a_store
from ._models_page import LIVE_MARKER, ModelsDirective
from ._pages import TEMPLATES, Component, PageMarker, paragraphs, setup_pages
from ._schema import (
    DOMAINS,
    ID_PATTERN,
    KINDS,
    SECTION_PRESETS,
    LearnValidationError,
)
from ._scripts import (
    CONFIGURED,
    LEARN,
    MODELS,
    RECORD,
    RUNTIME,
    SCRIPTS,
    scripts_of,
)
from ._searches import check_searches
from ._stores import StoreError, media_stores
from ._versions import setup_versions

logger_sphinx = logging_sphinx.getLogger(__name__)

_MAX_DOMAINS = 100
_MAX_SECTIONS = 32
_PRESET_FIELDS = 2
_MAX_TITLE = 200
_AI_LEARN_BUTTON_RATING_POSITIONS = frozenset({"left", "right"})
_AI_LEARN_BUTTONS_RATINGS_DEFAULT = {
    "left_button_rating": "left",
    "right_button_rating": "right",
}
_ASSETS = Path(__file__).parent / "_static"
_ENV_SCHEMA_REVISION = "learn-json-materializer-v4"
# Raise it when a template needs something new from `_pages.py`: a cached page holds what the older code gave it.
_ENV_VERSION = 8


class LearnRoot(nodes.General, nodes.Element):
    """Owned mount with a complete static fallback as normal document nodes."""


def _visit_html(translator, node):
    payload = (
        json.dumps(node["payload"], ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    translator.body.append('<div class="skplt-learn-ai" data-skplt-learn-ai-mount>')
    translator.body.append(
        '<script type="application/json" class="la-data">' + payload + "</script>"
    )


def _depart_html(translator, node):
    translator.body.append("</div>")


def _visit_other(translator, node):
    """Other builders visit the ordinary, static child nodes."""


class LearnDirective(SphinxDirective):
    """Render the independent catalog, optionally focused on one subject."""

    has_content = False
    option_spec: ClassVar = {
        "subject": directives.unchanged_required,
        "kind": lambda v: directives.choice(v, KINDS),
    }

    def run(self):  # ruff: ignore[too-many-branches]
        digest = getattr(self.env.app, "_ai_learn_content_digest", "")
        if self.env.temp_data.get("_ai_learn_dependencies_noted") != digest:
            for dependency in getattr(self.env.app, "_ai_learn_dependencies", ()):
                self.env.note_dependency(dependency)
            self.env.temp_data["_ai_learn_dependencies_noted"] = digest
        catalog = self.env.app._ai_learn_catalog
        initial = self.options.get("subject", "")
        if initial and initial not in {s["id"] for s in catalog["subjects"]}:
            raise self.error("ai-learn: unknown subject identifier")
        # Names are unique even with two widgets in a single document.
        prefix = "la-" + str(self.env.new_serialno("ai-learn"))
        root = LearnRoot()
        root["payload"] = {
            "catalog": catalog,
            "initial_subject": initial,
            "initial_kind": self.options.get("kind", "topic"),
            "site_id": self.config.ai_learn_site_id,
            "runtime": self.config.ai_learn_runtime,
            "sections": self.config.ai_learn_sections,
            "domains": self.config.ai_learn_domains,
        }
        fallback = nodes.container(classes=["la-static"])
        subjects = [
            s
            for s in catalog["subjects"]
            if (
                s["id"] == initial
                if initial
                else not self.options.get("kind") or s["kind"] == self.options["kind"]
            )
        ]
        lookup = {s["id"]: s for s in catalog["subjects"]}
        fallback += nodes.paragraph(text="Published snapshot: " + catalog["revision"])
        if not subjects:
            fallback += nodes.paragraph(
                text="No published topics yet. Enable JavaScript to prepare a local contribution."
            )
        for subject in subjects:
            section = nodes.section(ids=[prefix + "-" + subject["id"]])
            section += nodes.title(text=subject["title"])
            section += nodes.paragraph(text=subject["summary"])
            if "url" in subject:
                paragraph = nodes.paragraph()
                paragraph += nodes.reference(
                    text=(
                        "Original source"
                        if subject["kind"] == "source"
                        else "Open resource"
                    ),
                    refuri=subject["url"],
                )
                section += paragraph
            for content in subject["sections"]:
                child = nodes.section(
                    ids=[prefix + "-" + subject["id"] + "-" + content["id"]]
                )
                child += nodes.title(text=content["title"])
                paragraphs(child, content["body"])
                for citation in content["citations"]:
                    source = lookup[citation["source_id"]]
                    para = nodes.paragraph(text=citation["locator"] + " — ")
                    para += nodes.reference(text=source["title"], refuri=source["url"])
                    child += para
                for link in content.get("links", []):
                    para = nodes.paragraph()
                    para += nodes.reference(text=link["title"], refuri=link["url"])
                    if link.get("meta"):
                        para += nodes.Text(" " + link["meta"])
                    child += para
                section += child
            if subject["related"]:
                section += nodes.paragraph(text="Related records")
                listing = nodes.bullet_list()
                for target in subject["related"]:
                    record = lookup[target]
                    paragraph = nodes.paragraph()
                    docname = _docname(self.env.app, record)
                    if docname and docname in self.env.found_docs:
                        ref = addnodes.pending_xref(
                            "",
                            refdomain="std",
                            reftype="doc",
                            reftarget="/" + docname,
                            refexplicit=True,
                            refdoc=self.env.docname,
                        )
                        ref += nodes.inline(text=record["title"])
                        paragraph += ref
                    else:
                        paragraph += nodes.Text(record["title"])
                    item = nodes.list_item()
                    item += paragraph
                    listing += item
                section += listing
            fallback += section
        root += fallback
        return [root]


def _docname(app, subject):
    root = app.config.ai_learn_content_root.strip("/")
    route = getattr(app, "_ai_learn_routes", {}).get(subject.get("id", ""), "")
    return root + "/" + route if root and route else ""


def _resolve_routes(app, doctree, docname):
    if app.builder.format != "html":
        return
    for root in doctree.findall(LearnRoot):
        root["payload"]["routes"] = {
            subject["id"]: app.builder.get_relative_uri(docname, target)
            for subject in root["payload"]["catalog"]["subjects"]
            if (target := _docname(app, subject)) and target in app.env.found_docs
        }
        here = app.builder.get_target_uri(docname)
        places = {
            subject["id"]: addresses(app._ai_learn_stores, subject, row)
            for subject in root["payload"]["catalog"]["subjects"]
            if subject["kind"] in {"audio", "document", "video"}
            for row in files(subject)
        }
        root["payload"]["files"] = {
            name: found[0] if "://" in found[0] else relative_uri(here, found[0])
            for name, found in places.items()
        }


def _append_unique_config_path(config, name, path):
    """Append one Sphinx path exactly once, preserving author order."""
    values = list(getattr(config, name, ()) or ())
    value = str(path)
    if value not in values:
        values.append(value)
    setattr(config, name, values)


def _normalize_ai_learn_buttons_ratings(value):
    """Validate and normalize per-button community-count placement.

    ``left_button_rating`` addresses the thumbs-down quick action and
    ``right_button_rating`` addresses thumbs-up. Partial mappings inherit the
    balanced defaults. The normalized mapping is presentation-only: it never
    changes feedback values, aggregate authority, persistence, or request data.
    """
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ConfigError("ai_learn_buttons_ratings must be a dictionary")
    unknown = set(value) - set(_AI_LEARN_BUTTONS_RATINGS_DEFAULT)
    if unknown:
        labels = ", ".join(repr(item) for item in sorted(unknown, key=repr))
        raise ConfigError(
            "ai_learn_buttons_ratings contains unsupported key(s): " + labels
        )
    normalized = dict(_AI_LEARN_BUTTONS_RATINGS_DEFAULT)
    for key in _AI_LEARN_BUTTONS_RATINGS_DEFAULT:
        if key not in value:
            continue
        raw = value[key]
        if not isinstance(raw, str):
            raise ConfigError(
                f"ai_learn_buttons_ratings[{key!r}] must be 'left' or 'right'"
            )
        position = raw.strip().lower()
        if position not in _AI_LEARN_BUTTON_RATING_POSITIONS:
            raise ConfigError(
                f"ai_learn_buttons_ratings[{key!r}] must be 'left' or 'right'"
            )
        normalized[key] = position
    return normalized


def _configure(  # ruff: ignore[too-many-branches]
    app,
    config,
):
    """Validate runtime config, then materialize canonical JSON before discovery."""
    if config.ai_learn_runtime not in RUNTIMES:
        raise ConfigError("ai_learn_runtime must be 'none', 'assistant' or 'endpoint'")
    try:
        endpoint = normalize_endpoint(
            getattr(config, "ai_learn_endpoint", None), runtime=config.ai_learn_runtime
        )
    except EndpointError as exc:
        raise ConfigError(str(exc)) from None
    # Public values only; the ai-learn-models directive lists them.
    app._ai_learn_endpoint = endpoint
    if config.ai_learn_runtime == "endpoint":
        # One model authority per page: the assistant defines the same
        # read-only bridges, and the second definition would fail silently.
        assistant = sorted(
            name
            for name in getattr(app, "extensions", {})
            if name == "_sphinx_ai_assistant" or name.endswith("._sphinx_ai_assistant")
        )
        if assistant:
            raise ConfigError(
                f"ai_learn_runtime = 'endpoint' cannot be combined with {assistant[0]}: "
                "use ai_learn_runtime = 'assistant' to keep the AI Assistant panel"
            )
    if not isinstance(config.ai_learn_media, bool):
        raise ConfigError("ai_learn_media must be true or false")
    try:
        app._ai_learn_stores = media_stores(config.ai_learn_media_store)
    except StoreError as exc:
        raise ConfigError(f"ai_learn_media_store: {exc}") from exc
    app._ai_learn_buttons_ratings = _normalize_ai_learn_buttons_ratings(
        getattr(config, "ai_learn_buttons_ratings", None)
    )
    check_show_more("ai_learn_show_more", config.ai_learn_show_more, LISTS)
    try:
        app._ai_learn_searches = check_searches(config.ai_learn_look_further)
    except ValueError as exc:
        raise ConfigError(f"ai_learn_look_further: {exc}") from exc

    if not isinstance(config.ai_learn_site_id, str) or not ID_PATTERN.fullmatch(
        config.ai_learn_site_id
    ):
        raise ConfigError("ai_learn_site_id must be a stable lowercase identifier")

    content_root = config.ai_learn_content_root
    if not isinstance(content_root, str) or not content_root.strip("/"):
        raise ConfigError(
            "ai_learn_content_root must be a relative document directory",
        )
    normalized_root = content_root.strip("/")
    if content_root != normalized_root or any(
        not ID_PATTERN.fullmatch(part) for part in normalized_root.split("/")
    ):
        raise ConfigError(
            "ai_learn_content_root must be a safe relative document directory",
        )

    if (
        not isinstance(config.ai_learn_domains, (list, tuple))
        or len(config.ai_learn_domains) > _MAX_DOMAINS
        or any(
            not isinstance(v, str) or not ID_PATTERN.fullmatch(v)
            for v in config.ai_learn_domains
        )
    ):
        raise ConfigError("ai_learn_domains must contain domain identifiers")
    if len(set(config.ai_learn_domains)) != len(config.ai_learn_domains):
        raise ConfigError("ai_learn_domains contains duplicate identifiers")
    presets = config.ai_learn_sections
    if not isinstance(presets, (list, tuple)) or not 1 <= len(presets) <= _MAX_SECTIONS:
        raise ConfigError("ai_learn_sections must contain 1 to 32 ID/title pairs")
    for row in presets:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != _PRESET_FIELDS
            or not isinstance(row[0], str)
            or not ID_PATTERN.fullmatch(row[0])
            or not isinstance(row[1], str)
            or not row[1].strip()
            or len(row[1]) > _MAX_TITLE
        ):
            raise ConfigError("ai_learn_sections contains an invalid ID/title pair")
    if len({row[0] for row in presets}) != len(presets):
        raise ConfigError("ai_learn_sections contains duplicate IDs")

    root = Path(app.srcdir) / normalized_root
    try:
        tree, changed = materialize(root)
    except (OSError, LearnValidationError) as exc:
        raise ConfigError(
            "Unable to materialize AI Learn canonical JSON: " + str(exc),
        ) from exc

    _check_files(app, tree.catalog["subjects"])
    app._ai_learn_catalog = tree.published
    app._ai_learn_versions = tree.versions
    app._ai_learn_routes = tree.routes
    app._ai_learn_prompts = tree.prompts
    app._ai_learn_skills = tree.skills
    app._ai_learn_generation_feedback = tree.generation_feedback
    app._ai_learn_dependencies = tree.dependencies
    app._ai_learn_feedback_dependencies = tree.feedback_dependencies
    app._ai_learn_feedback_digests = tree.feedback_digests
    app._ai_learn_content_digest = tree.content_digest
    app._ai_learn_tree_digest = tree.digest
    logger_sphinx.info(
        "AI Learn: materialized %d canonical JSON files into RST (%d changed); revision %s",
        len(tree.files),
        len(changed),
        tree.catalog["revision"],
    )
    for identity, left_out in tree.joined.items():
        logger_sphinx.info(
            "AI Learn: %s stands in several folders and is shown as one record. The next "
            "publication writes it into one folder. Left out: %s.",
            identity,
            "; ".join(left_out) or "nothing",
        )
    _append_unique_config_path(config, "html_static_path", _ASSETS)
    _append_unique_config_path(config, "templates_path", TEMPLATES)


def _check_files(app, records):
    """Stop when nobody can know where a file is; warn when the site lacks one."""
    lost = without_a_store(app._ai_learn_stores, records)
    if lost:
        raise ConfigError(
            "ai_learn_media_store does not say where these files are kept: "
            + "; ".join(lost)
        )
    folders = [Path(app.confdir, name) for name in app.config.html_static_path]
    for problem in not_in_the_site(records, app._ai_learn_stores, folders):
        logger_sphinx.warning("AI Learn: %s", problem, type="ai_learn", subtype="media")


def _environment_signature(app):
    """Fingerprint parser semantics plus the normalized catalog snapshot."""
    return _ENV_SCHEMA_REVISION + ":" + getattr(app, "_ai_learn_content_digest", "")


def _outdated_learn_documents(app, env, added, changed, removed):
    """
    Invalidate stale Learn doctrees when catalog/parser semantics change.

    Docutils error nodes are persisted in Sphinx doctrees. Without this guard an
    incremental build can keep an old ``Unknown topic/catalog identifier`` node
    even after the catalog is configured correctly. The first build after this
    lifecycle revision therefore reparses the owned Learn tree automatically.
    """
    current_signature = _environment_signature(app)
    previous_signature = getattr(env, "_ai_learn_environment_signature", None)
    if previous_signature == current_signature:
        previous_feedback = getattr(env, "_ai_learn_feedback_digests", {}) or {}
        current_feedback = getattr(app, "_ai_learn_feedback_digests", {}) or {}
        return feedback_outdated_documents(
            root=app.config.ai_learn_content_root,
            routes=getattr(app, "_ai_learn_routes", {}),
            found_docs=env.found_docs,
            consumers=getattr(env, "_ai_learn_feedback_consumers", {}) or {},
            previous=previous_feedback,
            current=current_feedback,
        )
    root = app.config.ai_learn_content_root.strip("/")
    if not root:
        return []
    prefix = root + "/"
    return sorted(
        docname
        for docname in env.found_docs
        if docname == root or docname.startswith(prefix)
    )


def _remember_environment_signature(app, env):
    env._ai_learn_environment_signature = _environment_signature(app)
    env._ai_learn_feedback_digests = dict(
        getattr(app, "_ai_learn_feedback_digests", {}) or {}
    )


def _purge_feedback_consumer(app, env, docname):
    """Remove stale record->document feedback dependency registrations."""
    consumers = getattr(env, "_ai_learn_feedback_consumers", None)
    if not consumers:
        return
    empty = []
    for record_id, docnames in consumers.items():
        docnames.discard(docname)
        if not docnames:
            empty.append(record_id)
    for record_id in empty:
        consumers.pop(record_id, None)


def _merge_feedback_consumers(app, env, docnames, other):
    """Replace master feedback-consumer state for documents read by a worker.

    ``other`` can carry cached registrations for documents outside the worker's
    read set.  The master can also still carry registrations from the previous
    parse of a document.  First purge every document in ``docnames`` from the
    master, then merge only the worker's current registrations for that exact
    read set.  This gives parallel reads the same replace-on-reread semantics as
    serial ``env-purge-doc`` + parse, without importing unrelated worker cache.
    """
    worker_docs = set(docnames or ())
    if not worker_docs:
        return
    for docname in worker_docs:
        _purge_feedback_consumer(app, env, docname)
    incoming = getattr(other, "_ai_learn_feedback_consumers", None) or {}
    if not incoming:
        return
    consumers = getattr(env, "_ai_learn_feedback_consumers", None)
    if consumers is None:
        consumers = {}
        env._ai_learn_feedback_consumers = consumers
    for record_id, names in incoming.items():
        selected = set(names or ()) & worker_docs
        if selected:
            consumers.setdefault(record_id, set()).update(selected)


def _parts(doctree):
    """Return what stands on a page, as :data:`._scripts.PARTS` names it."""
    found = {node["start"] for node in doctree.findall(Component)}
    if any(doctree.findall(LearnRoot)):
        found.add(LEARN)
    if any(doctree.findall(PageMarker)):
        found.add(RECORD)
    if any(LIVE_MARKER in node.astext() for node in doctree.findall(nodes.raw)):
        found.add(MODELS)
    return found


def _page_assets(app, pagename, templatename, context, doctree):
    """Give a page the scripts of what stands on it, and no other (:mod:`._scripts`)."""
    # A page that is written without a document names its parts itself: _versions.py.
    parts = context.get("learn_parts", ()) if doctree is None else _parts(doctree)
    scripts = scripts_of(parts)
    if LEARN in parts:
        app.add_css_file("ai-learn.css")
    if app.config.ai_learn_runtime != "endpoint":
        scripts = [name for name in scripts if name != RUNTIME]
    elif not CONFIGURED.isdisjoint(scripts):
        # Inline and not deferred: it runs before the scripts that read it.
        app.add_js_file(None, body=page_script(app._ai_learn_endpoint), priority=604)
    for name in scripts:
        app.add_js_file(name, defer="defer", priority=SCRIPTS[name])


def setup_extension(app):
    """Wire public hooks without importing or starting the proxy application."""
    if getattr(app, "_ai_learn_registered", False):
        return {
            "version": __version__,
            "env_version": _ENV_VERSION,
            "parallel_read_safe": True,
            "parallel_write_safe": True,
        }
    root = __package__.rsplit(".", 1)[0]
    # Reuse the sibling namespace guard without importing a public Python library.

    import_module(root + "._extension_setup").check_namespace(app, root)
    # Canonical learn.page.v1 indexes may materialize typed sphinx-design
    # grid/card directives. Declare the dependency here rather than relying on
    # a project conf.py ordering accident; Sphinx setup_extension is idempotent.
    app.setup_extension("sphinx_design")
    app.add_config_value("ai_learn_content_root", "learn-ai", "env")
    app.add_config_value("ai_learn_site_id", "scikit-plots-learn", "env")
    app.add_config_value("ai_learn_runtime", "none", "env")
    app.add_config_value("ai_learn_endpoint", {}, "html")
    app.add_config_value("ai_learn_show_more", USUAL, "env", types=[str, dict])
    app.add_config_value("ai_learn_media", False, "env")
    app.add_config_value("ai_learn_media_store", {}, "env")
    app.add_config_value(
        "ai_learn_buttons_ratings",
        dict(_AI_LEARN_BUTTONS_RATINGS_DEFAULT),
        "html",
    )
    media = app.config.ai_learn_media
    if not isinstance(media, bool):
        raise ConfigError("ai_learn_media must be true or false")
    if media:
        app.setup_extension(root + "._sphinx_gallery_grid")
        app.setup_extension(root + "._sphinxcontrib_youtube")
    app.add_config_value("ai_learn_look_further", {}, "env", types=[dict])
    app.add_config_value("ai_learn_domains", list(DOMAINS), "env")
    app.add_config_value("ai_learn_sections", list(SECTION_PRESETS), "env")
    # Config access honors both conf.py and command-line overrides.
    runtime = app.config.ai_learn_runtime
    if runtime not in RUNTIMES:
        raise ConfigError("ai_learn_runtime must be 'none', 'assistant' or 'endpoint'")
    if runtime == "assistant":
        app.setup_extension(root + "._sphinx_ai_assistant")
    app.add_node(
        LearnRoot,
        html=(_visit_html, _depart_html),
        latex=(_visit_other, _visit_other),
        text=(_visit_other, _visit_other),
        man=(_visit_other, _visit_other),
        texinfo=(_visit_other, _visit_other),
    )
    setup_pages(app)
    setup_explorer(app)
    setup_versions(app)
    app.add_directive("ai-learn", LearnDirective)
    app.add_directive("ai-learn-models", ModelsDirective)
    app.connect("config-inited", _configure)
    app.connect("env-get-outdated", _outdated_learn_documents)
    app.connect("env-updated", _remember_environment_signature)
    app.connect("env-purge-doc", _purge_feedback_consumer)
    app.connect("env-merge-info", _merge_feedback_consumers)
    app.connect("html-page-context", _page_assets)
    app.connect("doctree-resolved", _resolve_routes)
    # Mark registration complete only after every config value, dependency,
    # node, directive and event hook succeeded.  A setup exception must never
    # make a later call look successfully registered on a half-configured app.
    app._ai_learn_registered = True
    return {
        "version": __version__,
        "env_version": _ENV_VERSION,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
