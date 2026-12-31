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
from html import escape
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlencode

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective
from sphinx.util.osutil import relative_uri

from .._sphinx_collection.show_more import way_of
from ._form import GROUPS, KINDS, form_kind, section_form
from ._generation import (
    byline,
    compact_feedback_count,
    count_votes,
    section_generation_id,
)
from ._materialize import page_size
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
from ._recipe import record_digest, shown_recipe
from ._registry import (
    CREATES,
    GAP_SECTIONS,
    MEDIA,
    RELATED_KINDS,
    SOURCE_SECTIONS,
    SUMMARY_SECTION,
    canonical_detail_section_id,
    detail_sections,
    page_order,
    topic_sections,
)
from ._searches import search_links
from ._text import (
    check_html,
    text_blocks,
    text_check,
    text_task,
    text_words,
)

TEMPLATES = Path(__file__).parent / "_templates"

#: Where all media of a kind are, and the name of that list.
_MEDIA_LISTS = {
    "video": ("videos", "All videos"),
    "audio": ("audios", "All audio"),
    "document": ("documents", "All documents"),
    "whiteboard": ("whiteboards", "All whiteboards"),
}
#: What the page of all media says of each: its title, and what it is good for.
_MEDIA_WORDS = {
    "whiteboard": (
        "Whiteboards",
        "One picture that shows how the ideas belong together.",
    ),
    "video": ("Videos", "A narrated explanation to watch."),
    "audio": ("Audio", "An explanation to listen to."),
    "document": ("Documents", "A text to keep, print and hand out."),
}

#: The names that the headings of parts of a topic had until 2026-12.
_FORMER_IDS = {
    "summary": ("topic", "summary"),
    "audio": ("audio-explanation",),
    "document": ("document",),
}

#: What the scripts of a page know of each section.
_SECTION_FIELDS = ("id", "title", "description", "generation")

#: What a media studio knows of each record: what its requests and its links need.
_MEDIA_STUDIO_FIELDS = {
    "topics": ("id", "title", "summary", "domains", "related"),
    "sources": ("id", "title", "summary", "publisher", "format", "url"),
    "made": ("id", "title", "related", "href"),
}


def safe_json(value):
    return (
        json.dumps(value, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )


def render(translator, template, context):
    # How a reader rates a text is a setting of the site and no content, so a page gets it when it
    # is written: a changed setting needs no page to be read again.
    app = getattr(translator.builder, "app", None)
    buttons_ratings = getattr(app, "_ai_learn_buttons_ratings", None) or {
        "left_button_rating": "left",
        "right_button_rating": "right",
    }
    merged = {
        **context,
        "ai_learn_buttons_ratings": dict(buttons_ratings),
    }
    return translator.builder.templates.render("learn/" + template, merged)


class PageMarker(nodes.General, nodes.Element):
    """One marker per materialized page, used by the Jinja context hook."""


class Check(nodes.Inline, nodes.Element):
    """The check box of a list item. It shows a state and is no switch."""

    def astext(self):
        """Return its sign and the space behind it."""
        return text_check(self["done"]) + " "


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
                "form": section_form(),
                "has_desk": any(
                    section.get("generation", {}).get("mode") == "chat"
                    for section in payload["sections"]
                ),
            },
        )
    )
    raise nodes.SkipNode


def visit_check(translator, node):
    translator.body.append(check_html(node["done"]))
    raise nodes.SkipNode


def visit_check_latex(translator, node):
    translator.body.append("$\\boxtimes$ " if node["done"] else "$\\Box$ ")
    raise nodes.SkipNode


def visit_check_text(translator, node):
    if hasattr(translator, "add_text"):
        translator.add_text(node.astext())
    else:
        translator.body.append(node.astext())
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


def _inline(node, parts):
    """Add the parts of ``text_words`` to a node."""
    for mark, inner in parts:
        if not mark:
            node += nodes.Text(inner)
        elif mark == "code":
            node += nodes.literal(text=inner)
        else:
            node += _inline(
                nodes.strong() if mark == "bold" else nodes.emphasis(), inner
            )
    return node


def _item(words):
    """Return a list item, with its check box when it has one."""
    done, rest = text_task(words)
    para = nodes.paragraph()
    if done is not None:
        para += Check(done=done)
    item = nodes.list_item("", _inline(para, text_words(rest)))
    if done is not None:
        item["classes"].append("learn-task")
    return item


def _table(sides, head, *rows):
    """
    Return a table that scrolls in itself when it is wider than the page.

    Plain text needs a width for each column. Below a few letters the text writer of
    Sphinx 5 never ends.
    """
    widths = [max(map(len, column)) for column in zip(head, *rows)]

    def line(cells):
        row = nodes.row()
        for side, cell in zip(sides, cells):
            entry = nodes.entry("", _inline(nodes.paragraph(), text_words(cell)))
            if side:
                entry["classes"].append(f"learn-{side}")
            row += entry
        return row

    group = nodes.tgroup(
        "",
        *(nodes.colspec(colwidth=min(max(width, 8), 40)) for width in widths),
        cols=len(head),
    )
    group += nodes.thead("", line(head))
    group += nodes.tbody("", *(line(row) for row in rows))
    return nodes.container(
        "", nodes.table("", group, classes=["colwidths-auto"]), classes=["learn-table"]
    )


def paragraphs(container, text):
    """
    Add a text of a record to a node: what ``text_blocks`` finds in it, as nodes.

    ``text_html`` and ``render`` of ``text.js`` show the same text as HTML.
    """
    for kind, first, parts in text_blocks(text):
        if kind == "text":
            container += _inline(nodes.paragraph(), text_words(parts[0]))
        elif kind == "heading":
            container += _inline(nodes.rubric(), text_words(parts[0]))
        elif kind == "code":
            container += nodes.literal_block(parts[0], parts[0], language="text")
        elif kind == "table":
            container += _table(*parts)
        elif kind == "bullets":
            container += nodes.bullet_list("", *map(_item, parts), bullet="-")
        else:
            container += nodes.enumerated_list(
                "",
                *map(_item, parts),
                enumtype="arabic",
                prefix="",
                suffix=".",
                start=first,
            )


def add_sources(container, citations):
    """
    Add the sources of a text, numbered, each with the place in it.

    They are in the document once: closed on a screen, open in print, in a PDF and in
    plain text.
    """
    if not citations:
        return
    block = component(
        "evidence-start.html", {"count": len(citations)}, "evidence-end.html"
    )
    rows = nodes.enumerated_list(
        classes=["learn-sources"], enumtype="arabic", prefix="", suffix="."
    )
    for citation in citations:
        source = nodes.paragraph()
        source += nodes.reference(text=citation["title"], refuri=citation["url"])
        if citation["locator"]:
            source += nodes.Text(", " + citation["locator"])
        rows += nodes.list_item("", source)
    block += rows
    container += block


def _votes(events):
    """Return the votes on a text as a page shows them."""
    number = count_votes(events)
    total = sum(number.values())
    balance = number["helpful"] - number["not_helpful"]
    return {
        **{answer: compact_feedback_count(count) for answer, count in number.items()},
        "total": f"{compact_feedback_count(total)} rating{'' if total == 1 else 's'}",
        "tone": "positive" if balance > 0 else "negative" if balance < 0 else "neutral",
    }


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


def _writable_parts(kind, app):
    """Return the parts that a model may write for a new record, without its overview."""
    if kind not in SUMMARY_SECTION:
        return []
    return [
        {key: spec[key] for key in ("id", "title", "description", "generation")}
        for spec in sections({"kind": kind, "sections": []}, app)
        if spec["generation"]["mode"] == "chat" and spec["id"] != SUMMARY_SECTION[kind]
    ]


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
                "mark": record_digest(source),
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
        if subject["kind"] != "source":
            return [node]
        original = component("original-source.html", {"source": subject}, replace=True)
        original += nodes.paragraph(
            "",
            "",
            nodes.reference(text="Open the original source", refuri=subject["url"]),
        )
        return [node, original]


class LeadDirective(SphinxDirective):
    """Render the line that an author wrote for the place below the title of a page."""

    required_arguments = 1

    def run(self):
        """Return one paragraph, or nothing when the record has no such line."""
        lead = find(self, self.arguments[0]).get("lead", "")
        if not lead:
            return []
        return [_inline(nodes.paragraph(classes=["learn-lead"]), text_words(lead))]


class OverviewDirective(SphinxDirective):
    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        catalog = lookup(self)
        root = component(
            "overview.html",
            {
                "subject": subject,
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
            "form": form_kind(kind),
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
        if KINDS.get(kind, {}).get("group") != "entry":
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
                "mark": record_digest(row),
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
            "form": form_kind(kind),
            "runtime": self.config.ai_learn_runtime,
            "site_id": self.config.ai_learn_site_id,
            "revision": self.env.app._ai_learn_catalog["revision"],
            "topics": topics,
            "sources": sources,
            "searches": self.env.app._ai_learn_searches,
            "searches_json": json.dumps(self.env.app._ai_learn_searches),
            "payload": safe_json(
                {
                    "contract": "learn.record-generation-page.v2",
                    "kind": kind,
                    "site_id": self.config.ai_learn_site_id,
                    "revision": self.env.app._ai_learn_catalog["revision"],
                    "topics": topics,
                    "sources": sources,
                    # What a page of this kind can have beside its overview, and a model may write.
                    "parts": _writable_parts(kind, self.env.app),
                    # A source can be evidence for a part of any other record, too.
                    "others": [
                        {"id": row["id"], "title": row["title"]}
                        for row in catalog.values()
                        if kind == "source"
                        and row["kind"] not in {"topic", "source", "skill"}
                    ],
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
        # A rating belongs to one published text. A medium or a source fills a part,
        # too, but there is no text to rate.
        generation_id = (
            section_generation_id(subject, content) if content["body"].strip() else ""
        )
        ratings = getattr(self.env.app, "_ai_learn_generation_feedback", {})

        def votes(generation):
            events = ratings.get((subject["id"], content.get("id"), generation), ())
            return _votes(events)

        written = byline(content) if generation_id else {}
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
                "part": content,  # Its versions are added when the page is written.
                "generation_id": generation_id,
                "feedback_section_id": content.get("id", spec["id"]),
                "votes": votes(generation_id),
                "studio": {},
                "source_creation_href": "#",
            },
            "section-end.html",
        )
        root["section_component"] = True
        if subject["kind"] == "topic":
            # Links to the headings that stood here until 2026-12 still lead to these parts.
            document = self.state.document
            for old in _FORMER_IDS.get(spec["id"], ()):
                if old not in document.ids:
                    document.ids[old] = root
                    root["ids"].append(old)
        # What *Hide content* hides. The sources and the actions stay.
        text = nodes.container(
            ids=[f"content-{subject['id']}-{spec['id']}"],
            classes=["learn-section-content"],
        )
        root += text
        prose = nodes.container(classes=["learn-prose"])
        paragraphs(prose, content["body"])
        text += prose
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
            text += social
        if self.content:
            self.state.nested_parse(self.content, self.content_offset, text)
        if related:
            shown = add_media(self, text, related)
            remaining = [record for record in related if record["id"] not in shown]
            if remaining:
                add_cards(self, text, remaining)
        if not filled:
            if spec["id"] == SUMMARY_SECTION.get(subject["kind"]):
                # Nobody has written the overview yet: the short text of the lists stands here.
                paragraphs(prose, subject["summary"])
            text += nodes.paragraph(
                text=spec.get("empty_message") or spec["description"],
                classes=["learn-empty"],
            )
        add_sources(root, citations)
        return [root]


class MediaGroupDirective(SphinxDirective):
    """Render the menu of the media: what a page has, and the switches of its sections."""

    required_arguments = 1

    def run(self):
        subject = find(self, self.arguments[0])
        if subject["kind"] != "topic":
            raise self.error("ai-page-media requires a topic subject")
        linked = related_records(subject, lookup(self))
        own = {row["id"] for row in subject["sections"] if row.get("body")}
        root = component(
            "media-group.html",
            {
                "subject": subject,
                "media": [
                    {
                        "id": spec["id"],
                        "title": spec["title"],
                        "count": (
                            sum(s["kind"] == spec["id"] for s in linked)
                            or int(spec["id"] in own)
                        ),
                        "href": "#",
                    }
                    for spec in sections(subject, self.env.app)
                    if spec["kind"] == "media"
                ],
                "site_id": self.config.ai_learn_site_id,
                "media_href": "#",
            },
            replace=True,
        )
        root["media_group"] = True
        return [root]


class MediaLibraryDirective(SphinxDirective):
    """Render the page of all media: what there is, where it is made, and the same switches."""

    has_content = False

    def run(self):
        catalog = lookup(self).values()
        root = component(
            "media-library.html",
            {
                "media": [
                    {
                        "id": kind,
                        "title": _MEDIA_WORDS[kind][0],
                        "description": _MEDIA_WORDS[kind][1],
                        "count": sum(s["kind"] == kind for s in catalog),
                        "href": "#",
                        "make": "#",
                        "all": _MEDIA_LISTS[kind][1],
                    }
                    for kind in MEDIA
                ],
                "site_id": self.config.ai_learn_site_id,
            },
            replace=True,
        )
        root["media_library"] = True
        for row in root["context"]["media"]:
            root += nodes.paragraph(text=f"{row['title']}: {row['description']}")
        return [root]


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
                "prompts": [
                    {**prompt, "href": "#"} for prompt in _prompts(self.env.app)
                ],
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
                "recipe": shown_recipe(prompt.get("recipe"), lookup(self)),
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
                "skills": [{**skill, "href": "#"} for skill in _skills(self.env.app)],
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
                "recipe": shown_recipe(skill.get("recipe"), lookup(self)),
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


def library_links(app, docname):
    """Return the addresses of the bookmarks and the collections of a reader, "#" without such a page."""
    links = {}
    for name in ("bookmarks", "collections"):
        target = f"{app.config.ai_learn_content_root}/{name}/index"
        there = target in app.env.found_docs
        links[f"{name}_href"] = (
            app.builder.get_relative_uri(docname, target) if there else "#"
        )
    return links


def _form_kinds(app, docname):
    """Return what a reader can create on this site, in its two groups. A kind without a page is left out."""
    groups = []
    for group, words in GROUPS.items():
        kinds = [
            {"key": kind, "name": row["name"], "href": href}
            for kind, row in KINDS.items()
            if row["group"] == group
            and (href := _generation_href(app, docname, kind)) != "#"
        ]
        if kinds:
            groups.append({"name": words["name"], "kinds": kinds})
    return groups


def _generation_href(app, docname, kind, **params):
    """Resolve one allowlisted generation page with bounded query context."""
    leaf = KINDS.get(kind, {}).get("page")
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


def _way_on(app, docname, context):
    """Add what a reader can create from a section, with its record as the topic of the form. Not on a site without the form."""
    record, part = context["subject"], context["spec"]["id"]
    kind, label = CREATES.get((record["kind"], part), ("", ""))
    about = {"mode": record["kind"], "id": record["id"]}
    context["create"] = {
        "href": _generation_href(app, docname, kind, **about),
        "label": label,
    }
    has_gaps = record["kind"] == "topic" and part in GAP_SECTIONS
    context["problem_href"] = (
        _generation_href(app, docname, "problem", **about) if has_gaps else "#"
    )


def _media_places(app, docname, kind, **params):
    """Return where a medium is made and where all of them are, "#" for a page that this site has not."""
    leaf, name = _MEDIA_LISTS[kind]
    target = f"{app.config.ai_learn_content_root}/{leaf}/index"
    there = target in app.env.found_docs
    return {
        "make": _generation_href(app, docname, kind, **params),
        "all": app.builder.get_relative_uri(docname, target) if there else "#",
        "name": name,
    }


def _without_dead_media(app, docname, doctree):
    """
    Leave out a medium that a page does not have, and that this site can neither make nor show.

    Its section said that nobody had made one yet, and had nothing to press. The menu of the
    media lists the ones that are left.
    """
    left = set()
    for node in list(doctree.findall(Component)):
        if (
            not node.get("section_component")
            or node["context"]["spec"]["kind"] != "media"
        ):
            continue
        spec = node["context"]["spec"]
        places = _media_places(app, docname, spec["id"])
        if node["context"]["filled"] or {places["make"], places["all"]} != {"#"}:
            left.add(spec["id"])
        elif isinstance(node.parent, nodes.section):
            node.parent.parent.remove(node.parent)
        else:
            node.parent.remove(node)
    for menu in list(doctree.findall(Component)):
        if not menu.get("media_group"):
            continue
        rows = [row for row in menu["context"]["media"] if row["id"] in left]
        menu["context"]["media"] = rows
        if not rows and isinstance(menu.parent, nodes.section):
            menu.parent.parent.remove(menu.parent)


def _for_paper(doctree):
    """Leave out what does nothing on paper: the switches, and parts that nobody has written."""
    touched = []
    for node in list(doctree.findall(Component)):
        empty = node.get("section_component") and not node["context"]["filled"]
        menus = ("prompt_group", "skill_group", "media_group")
        if empty or any(node.get(menu) for menu in menus):
            touched.append(node.parent)
            node.parent.remove(node)
    for part in reversed(touched):
        if isinstance(part, nodes.section) and all(
            isinstance(child, (nodes.title, nodes.target)) for child in part.children
        ):
            part.parent.remove(part)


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
        subject = marker["subject"]
        used = {c["source_id"] for s in subject["sections"] for c in s["citations"]}
        used.update(subject["related"])
        # Only what the drafts of this page name. All records are in learn-records.js: a copy
        # in every page made a site grow with the square of its records.
        marker["payload"]["records"] = [
            {
                "id": s["id"],
                "title": s["title"],
                "kind": s["kind"],
                "summary": s["summary"],
                "url": s.get("url", ""),
                "publisher": s.get("publisher", ""),
                "domains": s["domains"],
                "href": record_href(app, docname, s),
                "mark": record_digest(s),
            }
            for s in catalog.values()
            if s["id"] in used
        ]
    for image in doctree.findall(nodes.image):
        if image.get("learn_place"):
            (image["uri"],) = _from_page(app, docname, [image["learn_place"]])
    _without_dead_media(app, docname, doctree)
    head = _head(doctree)
    for item in doctree.findall(Component):
        ctx = item["context"]
        if item is head:
            ctx.update(_page_facts(app, docname, ctx["subject"], doctree))
        for row in ctx.get("recipe", {}).get("records", ()):
            if row["id"] in catalog:
                row["href"] = record_href(app, docname, catalog[row["id"]])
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
        if item.get("index_explorer_header"):
            ctx.update(library_links(app, docname))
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
        if item.get("media_generator") or item.get("record_generator"):
            ctx["form_kinds"] = _form_kinds(app, docname)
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
            ctx.update(library_links(app, docname))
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
        if item.get("section_component"):
            spec, record = ctx["spec"], ctx["subject"]["id"]
            ctx["source_creation_href"] = _source_creation_href(
                app, docname, subject=record, section=spec["id"]
            )
            _way_on(app, docname, ctx)
            if spec["kind"] == "media":
                ctx["studio"] = _media_places(
                    app, docname, spec["id"], mode=ctx["subject"]["kind"], id=record
                )
        if item.get("media_group") or item.get("media_library"):
            for row in ctx["media"]:
                places = _media_places(app, docname, row["id"])
                row["href"], row["make"] = places["all"], places["make"]
            target = f"{app.config.ai_learn_content_root}/media/index"
            if target in app.env.found_docs:
                ctx["media_href"] = app.builder.get_relative_uri(docname, target)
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


def _head(doctree):
    """
    Return the component that carries what belongs to the whole page of a record, or None.

    Notes
    -----
    **Developer note** -- It is the first part of the page, whatever its kind and whatever an
    author left out. So the reading mark, the bookmark and the facts about a record have one
    place and one template. A medium without any part has them beside its player.
    """
    if not any(True for _ in doctree.findall(PageMarker)):
        return None
    items = list(doctree.findall(Component))
    for wanted in (("overview_component", "section_component"), ("media_actions",)):
        for item in items:
            if any(item.get(name) for name in wanted):
                return item
    return None


def _page_facts(app, docname, subject, doctree):
    """Return what :func:`_head` shows: the marks of a reader, and the facts about the record."""
    catalog = {s["id"]: s for s in app._ai_learn_catalog["subjects"]}
    return {
        "head": True,
        "record_byline": byline(subject),
        "recipe": shown_recipe(subject.get("recipe"), catalog),
        "sources": source_records(subject, catalog),
        "related": related_records(subject, catalog),
        "contents": _contents(app, subject, doctree),
        "look_further": search_links(app._ai_learn_searches, subject["title"]),
        **library_links(app, docname),
    }


def _contents(app, subject, doctree):
    """List the parts on the page of a record. An author can place only some of them."""
    place = {
        identity: number
        for number, node in enumerate(doctree.findall(nodes.Element))
        for identity in node.get("ids", [])
    }
    off = {
        row["id"]
        for row in (*_prompts(app), *_skills(app))
        if not row["default_enabled"]
    }
    rows = [
        {
            **spec,
            "anchor": f"learn-{subject['id']}-{spec['id']}",
            "off": spec["id"] in off,
        }
        for spec in sections(subject, app)
    ]
    # The old name of the overview leads to the same place, and is no part of its own.
    topic, summary = (
        place.get(f"learn-{subject['id']}-{part}") for part in ("topic", "summary")
    )
    if topic is not None and topic == summary:
        rows = [row for row in rows if row["id"] != "topic"]
    return sorted(
        (row for row in rows if row["anchor"] in place),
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
    catalog = {s["id"]: s for s in app._ai_learn_catalog["subjects"]}
    related_kind = "topic"
    related = [
        s for s in related_records(subject, catalog) if s["kind"] == related_kind
    ][:6]
    context.update(
        learn_subject=subject,
        learn_sections=_contents(app, subject, doctree),
        learn_revision=app._ai_learn_catalog["revision"],
        learn_site=app.config.ai_learn_site_id,
        learn_related=[{**s, "href": record_href(app, pagename, s)} for s in related],
    )
    if app.config.html_theme == "pydata_sphinx_theme":
        context["secondary_sidebar_items"] = ["learn/toc.html"]
    return "learn/page.html"


def setup_pages(app):
    # The scripts of a page come with what stands on it: _scripts.py.
    app.add_css_file("topic.css")
    app.add_node(
        PageMarker,
        html=(visit_marker, passthrough),
        text=(skip, passthrough),
        latex=(skip, passthrough),
        man=(skip, passthrough),
        texinfo=(skip, passthrough),
    )
    app.add_node(
        Check,
        html=(visit_check, None),
        latex=(visit_check_latex, None),
        text=(visit_check_text, None),
        man=(visit_check_text, None),
        texinfo=(visit_check_text, None),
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
    app.add_directive("ai-record-lead", LeadDirective)
    app.add_directive("ai-media-actions", MediaActionsDirective)
    for kind in ("document", "audio", "whiteboard", "video"):
        app.add_directive(f"ai-{kind}-generation", MediaGenerationDirective)
    app.add_directive("ai-record-generation", RecordGenerationDirective)
    app.add_directive("ai-audio-player", AudioPlayerDirective)
    app.add_directive("ai-video-player", VideoPlayerDirective)
    app.add_directive("ai-document-viewer", DocumentViewerDirective)
    app.add_directive("ai-topic-section", SectionDirective)
    app.add_directive("ai-page-media", MediaGroupDirective)
    app.add_directive("ai-media-library", MediaLibraryDirective)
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
