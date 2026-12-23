# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_pages.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Sphinx-native topic pages. RST owns headings; Jinja owns the controls.

All catalog prose stays ordinary text nodes. Only author-written directive
content is parsed as RST. No provider, retrieval or source-writing runs at build.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import ClassVar
from urllib.parse import quote_plus, urlencode

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective
from sphinx.util.osutil import relative_uri

from .._sphinx_collection.show_more import way_of
from ._generation import (
    byline,
    compact_feedback_count,
    count_votes,
    section_generation_id,
)
from ._materialize import GROUP_WORDS, page_size
from ._media import (
    FILE_LIST,
    addresses,
    file_list,
    files,
    film,
    in_words,
    mime_type,
    whiteboard_images,
)
from ._registry import (
    RELATED_KINDS,
    SOURCE_SECTIONS,
    canonical_detail_section_id,
    detail_sections,
    page_order,
    topic_sections,
)

TEMPLATES = Path(__file__).parent / "_templates"

# One renderer-owned registry defines the nine AI Learn creation studios.  The
# same entries power the shared studio navigation and generation-route lookup so
# visible labels cannot drift away from link targets.
STUDIO_DEFINITIONS = (
    ("topic", "Topics", "topics/new"),
    ("source", "Sources", "sources/new"),
    ("problem", "Open Problems", "open-problems/new"),
    ("whiteboard", "Whiteboards", "whiteboards/new"),
    ("video", "Videos", "videos/new"),
    ("audio", "Audio", "audios/new"),
    ("document", "Documents", "documents/new"),
    ("skill", "Skills", "skills/new"),
    ("topic-prompt", "Topic Prompts", "topic-prompts/new"),
)
_STUDIO_LEAF_BY_KIND = {kind: leaf for kind, _label, leaf in STUDIO_DEFINITIONS}


#: What the scripts of a page know of each section.
_SECTION_FIELDS = ("id", "title", "description", "generation")

#: What a media studio knows of each record: what its requests and its links need.
_MEDIA_STUDIO_FIELDS = {
    "topics": ("id", "title", "summary", "domains", "related"),
    "sources": ("id", "title", "summary", "publisher", "format", "url"),
    "made": ("id", "title", "related", "href"),
}


def _studio_navigation():
    """Return the safe relative navigation model used by every new.html studio."""
    return tuple(
        {"kind": kind, "label": label, "href": "../" + leaf + ".html"}
        for kind, label, leaf in STUDIO_DEFINITIONS
    )


def safe_json(value):
    return (
        json.dumps(value, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )


def render(translator, template, context):
    # Studio navigation and quick-feedback presentation are renderer policy, not
    # authored/canonical content. Inject both centrally so HTML-only config can
    # change without being frozen into persisted doctrees.
    app = getattr(translator.builder, "app", None)
    buttons_ratings = getattr(app, "_ai_learn_buttons_ratings", None) or {
        "left_button_rating": "left",
        "right_button_rating": "right",
    }
    merged = {
        **context,
        "studio_nav": _studio_navigation(),
        "ai_learn_buttons_ratings": dict(buttons_ratings),
        # Without a service there is nobody to send an answer to.
        "can_send": (
            getattr(getattr(app, "config", None), "ai_learn_runtime", "none") != "none"
        ),
    }
    return translator.builder.templates.render("learn/" + template, merged)


class PageMarker(nodes.General, nodes.Element):
    """One marker per materialized page, used by the Jinja context hook."""


class Component(nodes.General, nodes.Element):
    """Jinja wrapper around readable, searchable docutils child nodes."""


def visit_marker(translator, node):
    payload = node["payload"]
    translator.body.append(
        render(
            translator,
            "page-data.html",
            {
                "payload": safe_json(payload),
                "has_desk": any(
                    section.get("generation", {}).get("mode") == "chat"
                    for section in payload["sections"]
                ),
            },
        )
    )
    raise nodes.SkipNode


def visit_component(translator, node):
    # A label in front of a component without a heading: links lead here.
    translator.body.extend(
        f'<span id="{escape(identity)}"></span>' for identity in node.get("ids", [])
    )
    translator.body.append(render(translator, node["start"], node["context"]))
    if node.get("replace", False):
        raise nodes.SkipNode


def depart_component(translator, node):
    if node.get("end"):
        translator.body.append(render(translator, node["end"], node["context"]))


def passthrough(translator, node):
    pass


def skip(translator, node):
    raise nodes.SkipNode


def component(start, context, end=None, replace=False):
    result = Component()
    for key, value in {
        "start": start,
        "context": context,
        "end": end,
        "replace": replace,
    }.items():
        result[key] = value
    return result


_LIST_LINE = re.compile(r"[ \t]{0,3}(?:[-*\u2022]|([1-9][0-9]{0,2})[.)])[ \t]+(\S.*)")


def text_blocks(text):
    """
    Split a plain text into paragraphs and lists.

    The text of a catalog record and of an AI draft is plain text, but a list in
    it is still a list. ``textBlocks`` in ``text-generation-ui.js`` follows the
    same rule, so a draft looks as it will look when it is published;
    ``test_text_blocks_js.py`` compares the two.

    Parameters
    ----------
    text : str
        Blank lines separate blocks. A line that begins with ``-``, ``*``, a
        bullet or a number up to 999 is a list item; the lines below it belong
        to it until the next item or blank line.

    Returns
    -------
    list of tuple
        ``("text", 0, [paragraph])``, ``("bullets", 0, items)`` or
        ``("numbers", first, items)``. Blank lines between items do not end a
        list.
    """
    blocks = []
    for part in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n")):
        fresh = True
        for line in part.split("\n"):
            if not line.strip():
                continue
            item = _LIST_LINE.fullmatch(line)
            kind = "text" if not item else "numbers" if item[1] else "bullets"
            last = blocks[-1] if blocks else None
            if (
                item
                and last
                and last[0] == kind
                and (kind == "bullets" or int(item[1]) == last[1] + len(last[2]))
            ):
                last[2].append(item[2].strip())
            elif item:
                blocks.append((kind, int(item[1] or 0), [item[2].strip()]))
            elif fresh or not last:
                blocks.append(("text", 0, [line.strip()]))
            else:
                last[2][-1] += "\n" + line.strip()
            fresh = False
    return blocks


def paragraphs(container, text):
    """Add a plain text to a node: its paragraphs and its lists."""
    for kind, first, parts in text_blocks(text):
        if kind == "text":
            container += nodes.paragraph(text=parts[0])
            continue
        items = [nodes.list_item("", nodes.paragraph(text=part)) for part in parts]
        if kind == "bullets":
            container += nodes.bullet_list("", *items, bullet="-")
        else:
            container += nodes.enumerated_list(
                "", *items, enumtype="arabic", prefix="", suffix=".", start=first
            )


def add_sources(container, citations):
    """Show the sources of a text, numbered, each with the place in it."""
    if not citations:
        return
    rows = nodes.enumerated_list(
        classes=["learn-sources"], enumtype="arabic", prefix="", suffix="."
    )
    for citation in citations:
        source = nodes.paragraph()
        source += nodes.reference(text=citation["title"], refuri=citation["url"])
        if citation["locator"]:
            source += nodes.Text(", " + citation["locator"])
        rows += nodes.list_item("", source)
    container += rows


def _prompts(app):
    return getattr(app, "_ai_learn_prompts", ())


def _skills(app):
    return getattr(app, "_ai_learn_skills", ())


def lookup(directive):
    # The generated Learn tree is invalidated by a tree digest.  External pages
    # that embed ``ai-learn`` also need non-source JSON dependency tracking; note
    # the complete canonical set once per parsed document, not once per directive.
    digest = getattr(directive.env.app, "_ai_learn_content_digest", "")
    marker = directive.env.temp_data.get("_ai_learn_dependencies_noted")
    if marker != digest:
        for dependency in getattr(directive.env.app, "_ai_learn_dependencies", ()):
            directive.env.note_dependency(dependency)
        directive.env.temp_data["_ai_learn_dependencies_noted"] = digest
    return {s["id"]: s for s in directive.env.app._ai_learn_catalog["subjects"]}


def _note_feedback_dependencies(directive, record_id):
    """Track reviewed feedback only for documents that consume this record."""
    record_id = str(record_id or "").strip()
    if not record_id:
        return
    consumers = getattr(directive.env, "_ai_learn_feedback_consumers", None)
    if consumers is None:
        consumers = {}
        directive.env._ai_learn_feedback_consumers = consumers
    consumers.setdefault(record_id, set()).add(directive.env.docname)

    marker_key = "_ai_learn_feedback_dependencies_noted"
    marker = directive.env.temp_data.setdefault(marker_key, set())
    if record_id in marker:
        return
    for dependency in getattr(
        directive.env.app, "_ai_learn_feedback_dependencies", {}
    ).get(record_id, ()):
        directive.env.note_dependency(dependency)
    marker.add(record_id)


def find(directive, identity):
    result = lookup(directive).get(identity)
    if result is None:
        raise directive.error("Unknown topic/catalog identifier")
    return result


def sections(subject, app=None):
    """Return all parts of a record, written or not, in the order of its page."""
    if subject["kind"] == "topic":
        specs = topic_sections(
            subject,
            prompts=_prompts(app) if app is not None else None,
            skills=_skills(app) if app is not None else None,
        )
    else:
        specs = detail_sections(subject)
    return page_order(subject, specs)


def related_records(subject, catalog):
    return [
        s
        for s in catalog.values()
        if s["id"] in subject["related"] or subject["id"] in s["related"]
    ]


def source_records(subject, catalog):
    identities = {c["source_id"] for s in subject["sections"] for c in s["citations"]}
    identities.update(
        s["id"] for s in related_records(subject, catalog) if s["kind"] == "source"
    )
    return [s for s in catalog.values() if s["id"] in identities]


def _stores(app):
    """Return the stores of the site, by kind of file."""
    return getattr(app, "_ai_learn_stores", {})


def _from_page(app, docname, places):
    """Return addresses as a page needs them: relative, unless on another server.

    "/_static/…" is right only for a site at the root of its host, and most are
    below a path, such as "/en/latest/".
    """
    here = app.builder.get_target_uri(docname)
    return [place if "://" in place else relative_uri(here, place) for place in places]


def file_component(app, template, record, words):
    """
    Return a player or a link for the file of *record*.

    :func:`resolve` adds where the file is, seen from the page. *words* name the
    link in a PDF or a manual page, which have no players.
    """
    row = files(record)[0]
    root = component(
        template,
        {
            "subject": record,
            "file": row,
            "words": in_words(row),
            "type": mime_type(row),
        },
        replace=True,
    )
    root["has_file"] = True
    line = nodes.paragraph()
    line += nodes.reference(
        text=words, refuri=next(iter(addresses(_stores(app), record, row)), "")
    )
    root += line
    return root


def add_film(directive, block, record):
    """Put a film into *block*, and return whether there is one to show."""
    app = directive.env.app
    youtube, places = film(_stores(app), record, app.config.ai_learn_media)
    if youtube:
        lines = [
            f".. youtube:: {youtube}",
            f"   :title: {' '.join(record['title'].split())}",
            "   :width: 100%",
            "   :aspect: 16:9",
            "   :privacy_mode:",
            "",
        ]
        directive.state.nested_parse(StringList(lines), 0, block)
    elif places:
        block += file_component(app, "video-player.html", record, "Watch the film")
    return bool(youtube or places)


def picture(app, record, row, classes):
    """
    Return one picture of a whiteboard.

    With copies, it stands in an element that names them: ``media-player.js``
    takes the next one when a place does not answer.
    """
    main, *copies = addresses(_stores(app), record, row)
    image = nodes.image(uri=main, alt=row["alt"], classes=classes)
    if main.startswith("_static/"):
        image["uri"] = "/" + main
    elif "://" not in main:
        # A folder beside the site. Sphinx would look for it among the sources,
        # so it gets the address when the page is written.
        image["uri"], image["learn_place"] = "site://" + main, main
    if not copies:
        return image, image
    holder = component("picture-start.html", {"copies": copies}, "picture-end.html")
    holder["has_copies"] = True
    holder += image
    return holder, image


class AudioPlayerDirective(SphinxDirective):
    """Place the recording of an Audio record. Nothing plays by itself."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "audio":
            raise self.error("ai-audio-player requires an audio subject")
        return [_file_of(self.env.app, subject)]


class VideoPlayerDirective(SphinxDirective):
    """Place the film of a Video record: on YouTube, or as a file of a store."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "video":
            raise self.error("ai-video-player requires a video subject")
        block = nodes.container(classes=["learn-film"])
        if add_film(self, block, subject):
            return [block]
        if subject.get("media", {}).get("youtube_id"):
            return []  # The site shows no players of others; its button leads there.
        return [
            nodes.paragraph(text="No playable video is attached to this record yet.")
        ]


class DocumentViewerDirective(SphinxDirective):
    """Place the link to the file of a Document record."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "document":
            raise self.error("ai-document-viewer requires a document subject")
        return [_file_of(self.env.app, subject)]


class PageDirective(SphinxDirective):
    required_arguments = 1

    def run(self):
        if any(self.state.document.findall(PageMarker)):
            raise self.error("Only one ai-topic-page is allowed in a document")
        subject = find(self, self.arguments[0])
        node = PageMarker()
        node["subject"] = subject
        catalog = lookup(self)
        evidence_sources = [
            {
                "id": source["id"],
                "title": source["title"],
                "url": source.get("url", ""),
                "summary": source.get("summary", ""),
                "publisher": source.get("publisher", ""),
                "format": source.get("format", ""),
                "sections": [
                    {
                        "id": row.get("id", ""),
                        "title": row.get("title", ""),
                        "body": row.get("body", "")[:6000],
                    }
                    for row in source.get("sections", [])[:8]
                ],
            }
            for source in source_records(subject, catalog)
        ]
        node["payload"] = {
            "subject": subject,
            "sections": [
                {key: spec[key] for key in _SECTION_FIELDS}
                for spec in sections(subject, self.env.app)
            ],
            "evidence_sources": evidence_sources,
            "site_id": self.config.ai_learn_site_id,
            "revision": self.env.app._ai_learn_catalog["revision"],
        }
        return [node]


class OverviewDirective(SphinxDirective):
    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        catalog = lookup(self)
        root = component(
            "overview.html",
            {
                "subject": subject,
                "revision": self.env.app._ai_learn_catalog["revision"],
                "sources": source_records(subject, catalog),
                "related": related_records(subject, catalog),
                "citation_search_url": (
                    "https://www.semanticscholar.org/search?q="
                    + quote_plus(subject["title"])
                ),
                "bookmarks_href": "#",
                "collections_href": "#",
                "video_generation_href": "#",
                "audio_generation_href": "#",
                "document_generation_href": "#",
                "whiteboard_generation_href": "#",
            },
            replace=True,
        )
        root["overview_component"] = True
        paragraphs(root, subject["summary"])
        for source in source_records(subject, catalog):
            para = nodes.paragraph()
            para += nodes.reference(text=source["title"], refuri=source["url"])
            root += para
        return [root]


class MediaActionsDirective(SphinxDirective):
    """Render media-specific actions without assuming one mandatory parent kind."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] not in {"video", "whiteboard", "audio", "document"}:
            raise self.error(
                "ai-media-actions requires a video, whiteboard, audio, or document subject"
            )
        catalog = lookup(self)
        related = related_records(subject, catalog)
        priority = ("topic", "source", "skill", "problem")
        context_target = next(
            (row for kind in priority for row in related if row["kind"] == kind),
            None,
        )
        label = {
            "topic": "View Topic",
            "source": "View Source",
            "skill": "View Skill",
            "problem": "View Open Problem",
        }.get(context_target["kind"] if context_target else "", "")
        root = component(
            "media-actions.html",
            {
                "subject": subject,
                "sources": source_records(subject, catalog),
                "context_target": context_target,
                "context_label": label,
                "bookmarks_href": "#",
                "collections_href": "#",
                "video_generation_href": "#",
                "audio_generation_href": "#",
                "document_generation_href": "#",
                "whiteboard_generation_href": "#",
                "revision": self.env.app._ai_learn_catalog["revision"],
            },
            replace=True,
        )
        root["media_actions"] = True
        if context_target:
            root += nodes.paragraph(text=f"{label}: {context_target['title']}")
        return [root]


class MediaGenerationDirective(SphinxDirective):
    """
    Render the studio of one medium; nothing is generated while the site is built.

    The directives ``ai-document-generation``, ``ai-audio-generation``,
    ``ai-whiteboard-generation`` and ``ai-video-generation`` share it.
    """

    has_content = False

    def run(self):
        kind = self.name.lower().split("-")[1]
        records = [
            dict(row)
            for row in sorted(
                lookup(self).values(), key=lambda row: row["title"].casefold()
            )
        ]
        context = {
            "generation_kind": kind,
            "site_id": self.config.ai_learn_site_id,
            "revision": self.env.app._ai_learn_catalog["revision"],
            "runtime": self.config.ai_learn_runtime,
            "topics": [row for row in records if row["kind"] == "topic"],
            "sources": [row for row in records if row["kind"] == "source"],
            "made": [row for row in records if row["kind"] == kind],
            "payload": "{}",
        }
        root = component("media-generation.html", context, replace=True)
        root["media_generator"] = True
        return [root]


class RecordGenerationDirective(SphinxDirective):
    """Render one AI-assisted catalog-record creation studio."""

    required_arguments = 1
    has_content = False

    def run(self):
        kind = self.arguments[0]
        if kind not in {"topic", "source", "problem", "skill", "topic-prompt"}:
            raise self.error(
                "ai-record-generation requires topic, source, problem, skill, or topic-prompt"
            )
        catalog = lookup(self)
        context_rows = [
            {
                "id": row["id"],
                "kind": row["kind"],
                "title": row["title"],
                "summary": row.get("summary", ""),
                "url": row.get("url", ""),
                "domains": row.get("domains", []),
            }
            for row in catalog.values()
            if row["kind"] in {"topic", "source"}
        ]
        topics = sorted(
            (dict(row) for row in context_rows if row["kind"] == "topic"),
            key=lambda row: row["title"].casefold(),
        )
        sources = sorted(
            (dict(row) for row in context_rows if row["kind"] == "source"),
            key=lambda row: row["title"].casefold(),
        )
        context = {
            "creation_kind": kind,
            "runtime": self.config.ai_learn_runtime,
            "site_id": self.config.ai_learn_site_id,
            "revision": self.env.app._ai_learn_catalog["revision"],
            "topics": topics,
            "sources": sources,
            "payload": safe_json(
                {
                    "contract": "learn.record-generation-page.v2",
                    "kind": kind,
                    "site_id": self.config.ai_learn_site_id,
                    "revision": self.env.app._ai_learn_catalog["revision"],
                    "topics": topics,
                    "sources": sources,
                }
            ),
        }
        root = component("record-generation.html", context, replace=True)
        root["record_generator"] = True
        return [root]


class SectionDirective(SphinxDirective):
    required_arguments = 1
    has_content = True
    option_spec: ClassVar = {"topic-id": directives.unchanged_required}

    def run(self):  # ruff: ignore[too-many-branches]
        subject = find(self, self.options.get("topic-id", ""))
        _note_feedback_dependencies(self, subject["id"])
        spec = next(
            (
                s
                for s in sections(subject, self.env.app)
                if s["id"] == self.arguments[0]
            ),
            None,
        )
        if not spec:
            raise self.error(
                "Unknown section identifier; add custom sections to the catalog first"
            )
        catalog = lookup(self)
        # Prefer an exact canonical section, then accept a legacy alias.
        content = next(
            (s for s in subject["sections"] if s["id"] == spec["id"]),
            None,
        )
        if content is None:
            content = next(
                (
                    s
                    for s in subject["sections"]
                    if canonical_detail_section_id(subject["kind"], s["id"])
                    == spec["id"]
                ),
                {"body": "", "citations": [], "links": []},
            )
        citations = [
            {
                **c,
                "title": catalog[c["source_id"]]["title"],
                "url": catalog[c["source_id"]]["url"],
            }
            for c in content["citations"]
        ]
        if spec["id"] in SOURCE_SECTIONS and not citations:
            citations = [
                {
                    "source_id": s["id"],
                    "title": s["title"],
                    "url": s["url"],
                    "locator": "",
                }
                for s in source_records(subject, catalog)
            ]
        related = [
            record
            for record in related_records(subject, catalog)
            if record["kind"] == RELATED_KINDS.get(spec["id"])
        ]
        filled = bool(
            content["body"]
            or self.content
            or related
            or content.get("links")
            or (spec["id"] in SOURCE_SECTIONS and citations)
        )
        # An answer to "Was this text helpful?" belongs to one published text. A medium
        # or a source fills a section, too, but there is no text to answer about.
        generation_id = (
            section_generation_id(subject, content) if content["body"].strip() else ""
        )
        votes = getattr(self.env.app, "_ai_learn_generation_feedback", {}).get(
            (subject["id"], content.get("id"), generation_id), ()
        )
        written = byline(content) if generation_id else {}
        versions = [
            {**byline(row), "blocks": text_blocks(row["body"])}
            for row in sorted(
                content.get("generations", ()),
                key=lambda row: row["created_at"],
                reverse=True,
            )
            if row["id"] != generation_id and row["body"].strip()
        ]
        root = component(
            "section-start.html",
            {
                "subject": subject,
                "spec": spec,
                "filled": filled,
                "citations": citations,
                "byline": written,
                # An AI wrote it and names nothing to check it with. Questions need no source.
                "unsourced": (
                    written.get("by_ai")
                    and not citations
                    and spec["id"] != "continue-learning"
                ),
                "review": content.get("review"),
                "versions": versions,
                "generation_id": generation_id,
                "feedback_section_id": content.get("id", spec["id"]),
                # The number beside each thumb, as text; nothing while there is none.
                "votes": {
                    answer: compact_feedback_count(number) if number else ""
                    for answer, number in count_votes(votes).items()
                },
                "videos_href": "#",
                "video_generation_href": "#",
                "audio_href": "#",
                "audio_generation_href": "#",
                "document_href": "#",
                "document_generation_href": "#",
                "whiteboard_href": "#",
                "whiteboard_generation_href": "#",
                "source_creation_href": "#",
            },
            "section-end.html",
        )
        root["section_component"] = True
        prose = nodes.container(classes=["learn-prose"])
        paragraphs(prose, content["body"])
        root += prose
        if spec["kind"] == "social" and content.get("links"):
            social = nodes.enumerated_list(classes=["learn-social-list"])
            for link in content["links"]:
                item = nodes.list_item()
                para = nodes.paragraph()
                para += nodes.reference(text=link["title"], refuri=link["url"])
                if link.get("meta"):
                    para += nodes.Text(" " + link["meta"])
                item += para
                social += item
            root += social
        if self.content:
            self.state.nested_parse(self.content, self.content_offset, root)
        if related:
            shown = add_media(self, root, related)
            remaining = [record for record in related if record["id"] not in shown]
            if remaining:
                add_cards(self, root, remaining)
        if not filled:
            # A group of the page names what is missing. This is for a page of its own, and
            # for a summary or questions to go on with, which stand in no group.
            root += nodes.paragraph(
                text=spec.get("empty_message") or spec["description"],
                classes=["learn-empty"],
            )
        add_sources(root, citations)
        return [root]


class MissingDirective(SphinxDirective):
    """
    Name what nobody has made yet, each name as the way to make it.

    Notes
    -----
    **Developer note** -- ``section-generation.js`` makes the section of such a part
    from ``section-desk.html`` once a reader writes it, at the place where its text
    will stand. So the page, its search words and its Markdown hold what is there.
    """

    required_arguments = 1
    has_content = True
    option_spec: ClassVar = {"parts": directives.unchanged_required}

    def run(self):
        subject = find(self, self.arguments[0])
        known = {spec["id"]: spec for spec in sections(subject, self.env.app)}
        names = self.options.get("parts", "").split()
        unknown = [name for name in names if name not in known]
        if unknown or not names:
            raise self.error(f"ai-topic-missing: unknown parts: {unknown or 'none'}")
        # What is switched off until a reader wants it is not named to everybody.
        off = {
            row["id"]
            for row in (*_prompts(self.env.app), *_skills(self.env.app))
            if not row["default_enabled"]
        }
        root = component(
            "missing-start.html",
            {
                "subject": subject,
                "parts": [
                    {
                        "id": name,
                        "title": known[name]["title"],
                        "description": known[name]["description"],
                        "medium": known[name]["kind"] == "media",
                        "off": name in off,
                        "href": "#",
                    }
                    for name in names
                ],
            },
            "missing-end.html",
        )
        root["missing_component"] = True
        self.state.nested_parse(self.content, self.content_offset, root)
        return [root]


def _with_state(subject, rows):
    """Say of each prompt or skill whether this record has its text."""
    texts = {row["id"] for row in subject["sections"] if row["body"].strip()}
    return [{**row, "href": "#", "written": row["id"] in texts} for row in rows]


class PromptGroupDirective(SphinxDirective):
    """Render the shared prompt visibility controls on every topic page."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "topic":
            raise self.error("ai-topic-prompts requires a topic subject")
        root = component(
            "prompt-group.html",
            {
                "subject": subject,
                "prompts": _with_state(subject, _prompts(self.env.app)),
                "site_id": self.config.ai_learn_site_id,
                "prompts_href": "",
            },
            replace=True,
        )
        root["prompt_group"] = True
        return [root]


class PromptLibraryDirective(SphinxDirective):
    """Render the topic-prompt library with persistent local preferences."""

    has_content = False

    def run(self):
        prompts = [{**prompt, "href": "#"} for prompt in _prompts(self.env.app)]
        root = component(
            "prompt-library-start.html",
            {
                "prompts": prompts,
                "site_id": self.config.ai_learn_site_id,
                "size": page_size("topic-prompt"),
                "show_more": way_of(self.config.ai_learn_show_more, "prompt"),
            },
            "prompt-library-end.html",
        )
        root["prompt_library"] = True
        for prompt in prompts:
            card = component(
                "prompt-card-start.html",
                {"prompt": prompt, "site_id": self.config.ai_learn_site_id},
                "prompt-card-end.html",
            )
            card["prompt_card"] = True
            paragraphs(card, prompt["description"])
            root += card
        return [root]


class PromptDetailDirective(SphinxDirective):
    """Render one reusable topic prompt on its own document page."""

    required_arguments = 1
    has_content = False

    def run(self):
        prompt = next(
            (
                item
                for item in _prompts(self.env.app)
                if item["id"] == self.arguments[0]
            ),
            None,
        )
        if prompt is None:
            raise self.error("Unknown topic prompt identifier")
        root = component(
            "prompt-detail-start.html",
            {
                "prompt": {**prompt},
                "site_id": self.config.ai_learn_site_id,
                "library_href": "#",
            },
            "prompt-detail-end.html",
        )
        root["prompt_detail"] = True
        paragraphs(root, prompt["instruction"])
        return [root]


class SkillGroupDirective(SphinxDirective):
    """Render reusable skill visibility controls on every topic page."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "topic":
            raise self.error("ai-topic-skills requires a topic subject")
        root = component(
            "skill-group.html",
            {
                "subject": subject,
                "skills": _with_state(subject, _skills(self.env.app)),
                "site_id": self.config.ai_learn_site_id,
                "skills_href": "",
            },
            replace=True,
        )
        root["skill_group"] = True
        return [root]


class SkillLibraryDirective(SphinxDirective):
    """Render the reusable skill library with persistent local preferences."""

    has_content = False

    def run(self):
        skills = [{**skill, "href": "#"} for skill in _skills(self.env.app)]
        root = component(
            "skill-library-start.html",
            {
                "skills": skills,
                "site_id": self.config.ai_learn_site_id,
                "size": page_size("skill"),
                "show_more": way_of(self.config.ai_learn_show_more, "skill"),
            },
            "skill-library-end.html",
        )
        root["skill_library"] = True
        for skill in skills:
            card = component(
                "skill-card-start.html",
                {"skill": skill, "site_id": self.config.ai_learn_site_id},
                "skill-card-end.html",
            )
            card["skill_card"] = True
            paragraphs(card, skill["description"])
            root += card
        return [root]


class SkillDetailDirective(SphinxDirective):
    """Render one reusable skill on its own document page."""

    required_arguments = 1
    has_content = False

    def run(self):
        skill = next(
            (item for item in _skills(self.env.app) if item["id"] == self.arguments[0]),
            None,
        )
        if skill is None:
            raise self.error("Unknown skill identifier")
        root = component(
            "skill-detail-start.html",
            {
                "skill": {**skill},
                "site_id": self.config.ai_learn_site_id,
                "library_href": "#",
            },
            "skill-detail-end.html",
        )
        root["skill_detail"] = True
        paragraphs(root, skill["instruction"])
        return [root]


class WhiteboardGalleryDirective(SphinxDirective):
    """Render semantic whiteboard images; JavaScript adds the modal viewer."""

    required_arguments = 1
    has_content = False

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "whiteboard":
            raise self.error("ai-whiteboard-gallery requires a whiteboard subject")
        images = whiteboard_images(subject)
        if not images:
            return [nodes.paragraph(text="No whiteboard images have been added yet.")]
        root = component(
            "whiteboard-gallery-start.html",
            {"subject": subject, "count": len(images)},
            "whiteboard-gallery-end.html",
        )
        root["whiteboard_gallery"] = True
        for index, item in enumerate(images):
            figure = nodes.figure(classes=["learn-whiteboard-figure"])
            holder, image = picture(
                self.env.app, subject, item, ["learn-whiteboard-image"]
            )
            image["ids"].append(f"learn-whiteboard-{subject['id']}-{index + 1}")
            figure += holder
            if item.get("caption"):
                figure += nodes.caption(text=item["caption"])
            root += figure
        return [root]


def record_docname(app, subject):
    prefix = app.config.ai_learn_content_root.strip("/")
    route = getattr(app, "_ai_learn_routes", {}).get(subject.get("id", ""), "")
    return prefix + "/" + route if prefix and route else ""


def record_href(app, docname, subject):
    target = record_docname(app, subject)
    if target and target in app.env.found_docs:
        return app.builder.get_relative_uri(docname, target)
    return subject.get("url", "#")


def _file_of(app, record):
    """Return the player of a recording, or the link to a document."""
    if record["kind"] == "audio":
        return file_component(
            app, "audio-player.html", record, "Listen to the recording"
        )
    return file_component(app, "document-viewer.html", record, "Open document")


def add_media(directive, root, records):
    """
    Put the films, recordings and documents among *records* into a section.

    Returns the identifiers of those that are shown. A film that has no file and is
    not on YouTube stays an ordinary card, like all other records.
    """
    listing, shown = nodes.container(classes=["learn-topic-media-list"]), set()
    for record in records:
        block = nodes.container(classes=["learn-topic-media"])
        header = component(
            "inline-media-header.html", {"item": {**record, "href": "#"}}, replace=True
        )
        header["inline_media_header"] = True
        block += header
        if record["kind"] == "video":
            if not add_film(directive, block, record):
                continue
        elif record["kind"] in {"audio", "document"}:
            block += _file_of(directive.env.app, record)
        else:
            continue
        listing += block
        shown.add(record["id"])
    if shown:
        root += listing
    return shown


def add_cards(directive, root, records):
    """Add a card for each record that a section names."""
    listing = nodes.container(classes=["learn-items"])
    root += listing
    catalog = lookup(directive)
    for record in records:
        entry = nodes.container(classes=["learn-entry"])
        listing += entry
        item = {
            **record,
            "href": "#",
            "source_count": len(source_records(record, catalog)),
        }
        # A whiteboard shows itself. Other media are placed by add_media.
        preview = (
            whiteboard_images(record)[0]
            if record.get("kind") == "whiteboard" and whiteboard_images(record)
            else None
        )
        if preview:
            card = component(
                "media-card-start.html",
                {"item": item},
                "media-card-end.html",
            )
            entry += card
            holder, image = picture(
                directive.env.app,
                record,
                preview,
                ["learn-whiteboard-image", "learn-whiteboard-index-image"],
            )
            image["width"] = "100%"
            card += holder
            continue

        card = component("card.html", {"item": item}, replace=True)
        entry += card


COLLECTION_MODES = {
    "want-to-read": "Want to Read",
    "currently-reading": "Currently Reading",
    "completed": "Completed",
}


class UserLibraryDirective(SphinxDirective):
    """Render browser-local bookmarks and reading-status collections."""

    required_arguments = 1

    def run(self):
        mode = self.arguments[0]
        if mode not in {"bookmarks", "collections", *COLLECTION_MODES}:
            raise self.error("Unknown user library mode")
        records = sorted(
            lookup(self).values(), key=lambda s: (s["kind"], s["title"].lower())
        )
        context = {
            "mode": mode,
            "collection_name": COLLECTION_MODES.get(mode, ""),
            "site_id": self.config.ai_learn_site_id,
            "revision": self.env.app._ai_learn_catalog["revision"],
            "records": [
                {
                    "id": record["id"],
                    "kind": record["kind"],
                    "title": record["title"],
                    "summary": record["summary"],
                    "domains": record["domains"],
                    "href": "#",
                }
                for record in records
            ],
            "collection_links": [
                {
                    "mode": slug,
                    "title": title,
                    "description": {
                        "want-to-read": (
                            "Learning records you plan to study or revisit."
                        ),
                        "currently-reading": (
                            "Learning records you are actively working through."
                        ),
                        "completed": "Learning records you have finished reviewing.",
                    }[slug],
                    "href": "#",
                }
                for slug, title in COLLECTION_MODES.items()
            ],
            "bookmarks_href": "#",
            "collections_href": "#",
            "payload": "",
            "size": page_size("library"),
            "show_more": way_of(self.config.ai_learn_show_more, "library"),
        }
        context["payload"] = safe_json(
            {
                "mode": mode,
                "collection_name": context["collection_name"],
                "site_id": context["site_id"],
                "revision": context["revision"],
                "records": context["records"],
            }
        )
        root = component("user-library.html", context, replace=True)
        root["user_library"] = True
        paragraphs(
            root,
            "Bookmarks and reading-status collections are browser-local preferences. "
            "Open the HTML site to view or change them.",
        )
        return [root]


class IndexExplorerHeaderDirective(SphinxDirective):
    """Render the shared index explorer masthead and library shortcuts."""

    has_content = False
    option_spec: ClassVar = {
        "kicker": directives.unchanged_required,
        "title": directives.unchanged_required,
    }

    def run(self):
        root = component(
            "index-explorer-header.html",
            {
                "kicker": self.options["kicker"],
                "explorer_title": self.options["title"],
                "bookmarks_href": "#",
                "collections_href": "#",
            },
            replace=True,
        )
        root["index_explorer_header"] = True
        return [root]


def _generation_href(app, docname, kind, **params):
    """Resolve one allowlisted generation page with bounded query context."""
    leaf = _STUDIO_LEAF_BY_KIND.get(kind)
    if not leaf:
        return "#"
    target = app.config.ai_learn_content_root + "/" + leaf
    if target not in app.env.found_docs:
        return "#"
    href = app.builder.get_relative_uri(docname, target)
    query = {key: str(value) for key, value in params.items() if value}
    return href + ("?" + urlencode(query) if query else "")


def _video_generation_href(app, docname, **params):
    return _generation_href(app, docname, "video", **params)


def _audio_generation_href(app, docname, **params):
    return _generation_href(app, docname, "audio", **params)


def _document_generation_href(app, docname, **params):
    return _generation_href(app, docname, "document", **params)


def _whiteboard_generation_href(app, docname, **params):
    return _generation_href(app, docname, "whiteboard", **params)


def _source_creation_href(app, docname, **params):
    return _generation_href(app, docname, "source", **params)


def _for_paper(doctree):
    """Leave out what does nothing on paper: switches, names of what is missing, and groups without a text."""
    for group in list(doctree.findall(nodes.section)):
        if "learn-group" not in group["classes"]:
            continue
        for node in list(group.children):
            if isinstance(node, Component) or "learn-about" in node.get("classes", ()):
                group.remove(node)
        if not any(isinstance(node, nodes.section) for node in group.children):
            group.parent.remove(group)


def resolve(  # ruff: ignore[too-many-branches]
    app,
    doctree,
    docname,
):
    if app.builder.format != "html":
        _for_paper(doctree)
        return
    catalog = {s["id"]: s for s in app._ai_learn_catalog["subjects"]}
    for marker in doctree.findall(PageMarker):
        marker["payload"]["search"] = [
            {
                "id": s["id"],
                "title": s["title"],
                "kind": s["kind"],
                "summary": s["summary"],
                "url": s.get("url", ""),
                "publisher": s.get("publisher", ""),
                "domains": s["domains"],
                "href": record_href(app, docname, s),
            }
            for s in catalog.values()
        ]
    for image in doctree.findall(nodes.image):
        if image.get("learn_place"):
            (image["uri"],) = _from_page(app, docname, [image["learn_place"]])
    for item in doctree.findall(Component):
        ctx = item["context"]
        if "related" in ctx:
            ctx["related"] = [
                {**s, "href": record_href(app, docname, s)} for s in ctx["related"]
            ]
        if item.get("has_file"):
            ctx["places"] = _from_page(
                app,
                docname,
                addresses(_stores(app), ctx["subject"], ctx["file"]),
            )
        if item.get("has_copies"):
            ctx["copies"] = _from_page(app, docname, ctx["copies"])
        if item.get("overview_component"):
            subject = ctx["subject"]
            ctx["contents"] = _contents(subject, sections(subject, app), doctree)
        if item.get("overview_component") or item.get("index_explorer_header"):
            for key, leaf in (
                ("bookmarks_href", "bookmarks/index"),
                ("collections_href", "collections/index"),
            ):
                target = app.config.ai_learn_content_root + "/" + leaf
                ctx[key] = (
                    app.builder.get_relative_uri(docname, target)
                    if target in app.env.found_docs
                    else "#"
                )
            if (
                item.get("overview_component")
                and ctx.get("subject", {}).get("kind") == "source"
            ):
                subject = ctx["subject"]
                ctx["video_generation_href"] = _video_generation_href(
                    app, docname, mode=subject["kind"], id=subject["id"]
                )
                ctx["audio_generation_href"] = _audio_generation_href(
                    app, docname, mode=subject["kind"], id=subject["id"]
                )
                ctx["document_generation_href"] = _document_generation_href(
                    app, docname, mode=subject["kind"], id=subject["id"]
                )
                ctx["whiteboard_generation_href"] = _whiteboard_generation_href(
                    app, docname, mode=subject["kind"], id=subject["id"]
                )
        if item.get("media_actions"):
            if film(_stores(app), ctx["subject"], app.config.ai_learn_media)[0]:
                # YouTube shows it; the file is one press away, too.
                rows = files(ctx["subject"])
                places = rows and addresses(_stores(app), ctx["subject"], rows[0])
                ctx["file_href"] = next(
                    iter(_from_page(app, docname, places or ())), ""
                )
            if ctx.get("subject", {}).get("kind") == "video":
                ctx["video_generation_href"] = _video_generation_href(
                    app, docname, **{"from": "video", "id": ctx["subject"]["id"]}
                )
            elif ctx.get("subject", {}).get("kind") == "audio":
                ctx["audio_generation_href"] = _audio_generation_href(
                    app, docname, **{"from": "audio", "id": ctx["subject"]["id"]}
                )
            elif ctx.get("subject", {}).get("kind") == "document":
                ctx["document_generation_href"] = _document_generation_href(
                    app, docname, **{"from": "document", "id": ctx["subject"]["id"]}
                )
            elif ctx.get("subject", {}).get("kind") == "whiteboard":
                ctx["whiteboard_generation_href"] = _whiteboard_generation_href(
                    app, docname, **{"from": "whiteboard", "id": ctx["subject"]["id"]}
                )
            target = ctx.get("context_target")
            if target:
                ctx["context_target"] = {
                    **target,
                    "href": record_href(app, docname, target),
                }
            bookmarks_target = app.config.ai_learn_content_root + "/bookmarks/index"
            collections_target = app.config.ai_learn_content_root + "/collections/index"
            ctx["bookmarks_href"] = (
                app.builder.get_relative_uri(docname, bookmarks_target)
                if bookmarks_target in app.env.found_docs
                else "#"
            )
            ctx["collections_href"] = (
                app.builder.get_relative_uri(docname, collections_target)
                if collections_target in app.env.found_docs
                else "#"
            )
        if item.get("media_generator"):
            for group in ("topics", "sources", "made"):
                ctx[group] = [
                    {**record, "href": record_href(app, docname, catalog[record["id"]])}
                    for record in ctx[group]
                ]
            ctx["payload"] = safe_json(
                {
                    "contract": "learn.media-generation-page.v1",
                    "site_id": ctx["site_id"],
                    "revision": ctx["revision"],
                    **{
                        group: [
                            {name: row[name] for name in names if row.get(name)}
                            for row in ctx[group]
                        ]
                        for group, names in _MEDIA_STUDIO_FIELDS.items()
                    },
                }
            )
        if item.get("user_library"):
            for record in ctx.get("records", []):
                record["href"] = record_href(app, docname, catalog[record["id"]])
            collections_target = app.config.ai_learn_content_root + "/collections/index"
            bookmarks_target = app.config.ai_learn_content_root + "/bookmarks/index"
            ctx["collections_href"] = (
                app.builder.get_relative_uri(docname, collections_target)
                if collections_target in app.env.found_docs
                else "#"
            )
            ctx["bookmarks_href"] = (
                app.builder.get_relative_uri(docname, bookmarks_target)
                if bookmarks_target in app.env.found_docs
                else "#"
            )
            for link in ctx.get("collection_links", []):
                target = (
                    app.config.ai_learn_content_root
                    + "/collections/"
                    + link["mode"]
                    + "/index"
                )
                link["href"] = (
                    app.builder.get_relative_uri(docname, target)
                    if target in app.env.found_docs
                    else "#"
                )
            ctx["payload"] = safe_json(
                {
                    "mode": ctx["mode"],
                    "collection_name": ctx.get("collection_name", ""),
                    "site_id": ctx["site_id"],
                    "revision": ctx["revision"],
                    "records": ctx["records"],
                }
            )
        if "item" in ctx:
            ctx["item"]["href"] = record_href(app, docname, ctx["item"])
        if item.get("missing_component"):
            for part in ctx["parts"]:
                if part["medium"]:
                    part["href"] = _generation_href(
                        app, docname, part["id"], mode="topic", id=ctx["subject"]["id"]
                    )
        if item.get("section_component"):
            ctx["source_creation_href"] = _source_creation_href(
                app,
                docname,
                subject=ctx.get("subject", {}).get("id", ""),
                section=ctx.get("spec", {}).get("id", ""),
            )
        if item.get("section_component") and ctx.get("spec", {}).get("id") == "video":
            target = app.config.ai_learn_content_root + "/videos/index"
            ctx["videos_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
            ctx["video_generation_href"] = _video_generation_href(
                app, docname, mode="topic", id=ctx["subject"]["id"]
            )
        if item.get("section_component") and ctx.get("spec", {}).get("id") == "audio":
            target = app.config.ai_learn_content_root + "/audios/index"
            ctx["audio_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
            ctx["audio_generation_href"] = _audio_generation_href(
                app, docname, mode="topic", id=ctx["subject"]["id"]
            )
        if (
            item.get("section_component")
            and ctx.get("spec", {}).get("id") == "document"
        ):
            target = app.config.ai_learn_content_root + "/documents/index"
            ctx["document_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
            ctx["document_generation_href"] = _document_generation_href(
                app, docname, mode="topic", id=ctx["subject"]["id"]
            )
        if (
            item.get("section_component")
            and ctx.get("spec", {}).get("id") == "whiteboard"
        ):
            target = app.config.ai_learn_content_root + "/whiteboards/index"
            ctx["whiteboard_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
            ctx["whiteboard_generation_href"] = _whiteboard_generation_href(
                app, docname, mode="topic", id=ctx["subject"]["id"]
            )
        if item.get("prompt_group") or item.get("prompt_library"):
            for prompt in ctx.get("prompts", []):
                target = (
                    app.config.ai_learn_content_root
                    + "/topic-prompts/"
                    + prompt["id"]
                    + "/index"
                )
                prompt["href"] = (
                    app.builder.get_relative_uri(docname, target)
                    if target in app.env.found_docs
                    else "#"
                )
        if item.get("prompt_card"):
            prompt = ctx["prompt"]
            target = (
                app.config.ai_learn_content_root
                + "/topic-prompts/"
                + prompt["id"]
                + "/index"
            )
            prompt["href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
        if item.get("prompt_group"):
            target = app.config.ai_learn_content_root + "/topic-prompts/index"
            ctx["prompts_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
        if item.get("prompt_detail"):
            target = app.config.ai_learn_content_root + "/topic-prompts/index"
            ctx["library_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
        if item.get("skill_group") or item.get("skill_library"):
            for skill in ctx.get("skills", []):
                target = (
                    app.config.ai_learn_content_root
                    + "/skills/"
                    + skill["id"]
                    + "/index"
                )
                skill["href"] = (
                    app.builder.get_relative_uri(docname, target)
                    if target in app.env.found_docs
                    else "#"
                )
        if item.get("skill_card"):
            skill = ctx["skill"]
            target = (
                app.config.ai_learn_content_root + "/skills/" + skill["id"] + "/index"
            )
            skill["href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
        if item.get("skill_group"):
            target = app.config.ai_learn_content_root + "/skills/index"
            ctx["skills_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )
        if item.get("skill_detail"):
            target = app.config.ai_learn_content_root + "/skills/index"
            ctx["library_href"] = (
                app.builder.get_relative_uri(docname, target)
                if target in app.env.found_docs
                else "#"
            )


def _contents(subject, specs, doctree):
    """List what is on the page of a record, in the order of the page: its groups and its texts."""
    place = {
        identity: number
        for number, node in enumerate(doctree.findall(nodes.Element))
        for identity in node.get("ids", [])
    }
    written = {
        node["context"]["spec"]["id"]
        for node in doctree.findall(Component)
        if node.get("section_component") and node["context"]["filled"]
    }
    rows = [spec for spec in specs if spec["id"] in written]
    groups = [
        {"id": label, "title": title, "level": 2}
        for label, title, *_words in GROUP_WORDS.values()
    ]
    found = [
        {**row, "anchor": f"learn-{subject['id']}-{row['id']}"}
        for row in (*rows, *groups)
    ]
    return sorted(
        (row for row in found if row["anchor"] in place),
        key=lambda row: place[row["anchor"]],
    )


def _shows_files(node):
    """Tell whether a component shows a film, a recording or a picture of a store."""
    return (
        node.get("has_file")
        or node.get("has_copies")
        or (node.get("explorer") and node["context"]["kind"] in {"video", "whiteboard"})
    )


def write_file_list(app, exception):
    """Write :data:`_media.FILE_LIST` at the end of a build, if there is something in it."""
    if exception or app.builder.format != "html":
        return
    found = file_list(app._ai_learn_catalog["subjects"], _stores(app))
    if found:
        target = Path(app.outdir, "_static", FILE_LIST)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(found, ensure_ascii=False, indent=1) + "\n"
        target.write_text(text, encoding="utf-8")


def page_context(app, pagename, templatename, context, doctree):
    if doctree is None:
        return None
    if any(_shows_files(node) for node in doctree.findall(Component)):
        app.add_js_file("media-player.js", defer="defer", priority=612)
    markers = list(doctree.findall(PageMarker))
    components = any(doctree.findall(Component))
    if not markers and not components:
        return None
    if not markers:
        return None
    subject = markers[0]["subject"]
    contents = _contents(subject, sections(subject, app), doctree)
    catalog = {s["id"]: s for s in app._ai_learn_catalog["subjects"]}
    related_kind = "topic"
    related = [
        s for s in related_records(subject, catalog) if s["kind"] == related_kind
    ][:6]
    context.update(
        learn_subject=subject,
        learn_sections=contents,
        learn_revision=app._ai_learn_catalog["revision"],
        learn_site=app.config.ai_learn_site_id,
        learn_related=[{**s, "href": record_href(app, pagename, s)} for s in related],
    )
    if app.config.html_theme == "pydata_sphinx_theme":
        context["secondary_sidebar_items"] = ["learn/toc.html"]
    return "learn/page.html"


def setup_pages(app):
    # Register the scoped Learn page assets during extension setup, before any
    # HTML page is rendered. Registering from ``html-page-context`` is too late
    # for the current page in some Sphinx/theme combinations and makes behavior
    # depend on document build order (for example an index page may work while
    # the immediately preceding detail page has dead controls). The CSS/JS are
    # selector-scoped and no-op on pages without Learn markup.
    app.add_css_file("topic.css")
    app.add_js_file("generation-ui.js", defer="defer", priority=606)
    app.add_js_file("text-generation-ui.js", defer="defer", priority=607)
    app.add_js_file("draft-store.js", defer="defer", priority=607)
    app.add_js_file("evidence-review.js", defer="defer", priority=608)
    app.add_js_file("section-generation.js", defer="defer", priority=609)
    app.add_js_file("overview-generation.js", defer="defer", priority=610)
    app.add_js_file("topic.js", defer="defer", priority=611)
    app.add_js_file("rating.js", defer="defer", priority=612)
    app.add_js_file("generation-context.js", defer="defer", priority=613)
    # After generation-ui.js (606), whose discovery it shares; before the
    # studios (615-619), which read its answers.
    app.add_js_file("studio-status.js", defer="defer", priority=614)
    app.add_js_file("media-generation.js", defer="defer", priority=615)
    app.add_js_file("record-generation.js", defer="defer", priority=619)
    app.add_js_file("lens-selection.js", defer="defer", priority=620)
    app.add_js_file("models-page.js", defer="defer", priority=621)
    app.add_node(
        PageMarker,
        html=(visit_marker, passthrough),
        text=(skip, passthrough),
        latex=(skip, passthrough),
        man=(skip, passthrough),
        texinfo=(skip, passthrough),
    )
    app.add_node(
        Component,
        html=(visit_component, depart_component),
        text=(passthrough, passthrough),
        latex=(passthrough, passthrough),
        man=(passthrough, passthrough),
        texinfo=(passthrough, passthrough),
    )
    app.add_directive("ai-topic-page", PageDirective)
    app.add_directive("ai-topic-overview", OverviewDirective)
    app.add_directive("ai-media-actions", MediaActionsDirective)
    for kind in ("document", "audio", "whiteboard", "video"):
        app.add_directive(f"ai-{kind}-generation", MediaGenerationDirective)
    app.add_directive("ai-record-generation", RecordGenerationDirective)
    app.add_directive("ai-audio-player", AudioPlayerDirective)
    app.add_directive("ai-video-player", VideoPlayerDirective)
    app.add_directive("ai-document-viewer", DocumentViewerDirective)
    app.add_directive("ai-topic-section", SectionDirective)
    app.add_directive("ai-topic-missing", MissingDirective)
    app.add_directive("ai-topic-prompts", PromptGroupDirective)
    app.add_directive("ai-topic-prompt-library", PromptLibraryDirective)
    app.add_directive("ai-topic-prompt-detail", PromptDetailDirective)
    app.add_directive("ai-topic-skills", SkillGroupDirective)
    app.add_directive("ai-skill-library", SkillLibraryDirective)
    app.add_directive("ai-skill-detail", SkillDetailDirective)
    app.add_directive("ai-whiteboard-gallery", WhiteboardGalleryDirective)
    app.add_directive("ai-topic-user-library", UserLibraryDirective)
    app.add_directive("ai-index-explorer-header", IndexExplorerHeaderDirective)
    app.connect("doctree-resolved", resolve)
    app.connect("html-page-context", page_context, priority=900)
    app.connect("build-finished", write_file_list)
