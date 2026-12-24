# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_explorer.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The lists of records: twelve rows in the page, one catalog for all the rest.

A list is written in pages of twelve records, the newest first, so it can be
read without scripts. Search, filters, the order and "Show more" have to know
every record. They read ``_static/learn-catalog.js``, which a page loads when a
reader uses one of them (``explorer.js``).

One box asks for records everywhere (``search.html``, ``explore.js``). Above a
record and on the start page it answers in itself. Above a list, the list is its
answer. :func:`explore_box` gives the box its words and its addresses.

:func:`describe` says once what lists show of a record. The rows of a page, the
empty row that the browser copies and the catalog are made from it, so they
cannot differ. What a list shows of a kind is one entry of :data:`KINDS`.

Notes
-----
**User note** -- A list needs no setting. ``ai_learn_show_more`` chooses how a
long list goes on: at each press, by itself, or by itself after one press.
``.. ai-topic-search::`` puts the box on any page.

**Developer note** -- A new detail is a field of :func:`describe` and a line in
:data:`KINDS`. It then stands in the rows, in the orders and in the catalog
wherever a record has it. A detail that no record has stands nowhere.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import ClassVar, NamedTuple

from docutils.parsers.rst import directives
from sphinx.search import IndexBuilder
from sphinx.util.docutils import SphinxDirective
from sphinx.util.osutil import relative_uri

from .._sphinx_collection.show_more import setup_show_more, show_more_option, way_of
from ._materialize import DIRECTORIES, page_count, page_size
from ._media import addresses, film, whiteboard_images
from ._pages import (
    Component,
    PageMarker,
    _generation_href,
    component,
    library_links,
    lookup,
    record_docname,
    safe_json,
)

#: The catalog in ``_static``. A script, not JSON: a browser loads it also for a
#: page that was opened from a disk, where it refuses ``fetch``.
CATALOG = "learn-catalog.js"

#: What *Explore a topic* reads (``explore.js``): the records with their texts.
#: A file of its own, because a list does not need the texts.
RECORDS = "learn-records.js"

#: Characters of one part of a record in :data:`RECORDS`.
MAX_PART = 4000

#: Words of an English question that name nothing. Sphinx has such a list for many
#: languages, but without the words that ask (how, which) in its older versions.
_SMALL_WORDS = """
a about above actually after again all also am an and any are as at be because
been before being below best better between both but by can cannot could did do
does doing down during each else enough explain few for from further get give
good had has have having he help helps her here hers him his how i if in into
is it its just know make makes many me mean means more most much my need no nor
not of off on once only or other our out over own please really same say she
should show so some such tell than that the their them then there these they
this those through to too under until up us use used using very vs want was way
we were what when where whether which while who whom why will with work works
would you your
"""
SMALL_WORDS = frozenset(_SMALL_WORDS.split())


class Detail(NamedTuple):
    """One fact in a row. ``order`` names it as an order of the list."""

    field: str
    label: str
    order: str
    descending: bool = False


class Kind(NamedTuple):
    """How a list speaks of its records, and what it shows of each."""

    one: str
    many: str
    layout: str
    details: tuple = ()


KINDS = {
    "topic": Kind(
        "topic",
        "topics",
        "table",
        (
            Detail("sources", "Sources", "Most sources", True),
            Detail("citations", "Citations", "Most citations", True),
            Detail("youtube", "YouTube", "Most on YouTube", True),
            Detail("github", "GitHub", "Most on GitHub", True),
            Detail("reddit", "Reddit", "Most on Reddit", True),
            Detail("hackernews", "Hacker News", "Most on Hacker News", True),
            Detail("x", "X", "Most on X", True),
        ),
    ),
    "problem": Kind(
        "open problem",
        "open problems",
        "table",
        (
            Detail("status", "Status", "Status"),
            Detail("sources", "Sources", "Most sources", True),
        ),
    ),
    "source": Kind(
        "source",
        "sources",
        "table",
        (
            Detail("publisher", "Publisher", "Publisher"),
            Detail("format", "Format", "Format"),
            Detail("used", "Used by", "Most used", True),
        ),
    ),
    "video": Kind("video", "videos", "cards"),
    "audio": Kind("audio item", "audio items", "cards"),
    "document": Kind("document", "documents", "cards"),
    "whiteboard": Kind("whiteboard", "whiteboards", "cards"),
}

#: Every list that can grow long. ``ai_learn_show_more`` may name them.
LISTS = (*KINDS, "prompt", "skill", "library")


class Catalog(NamedTuple):
    """Every record of the site as lists show it, and the file that holds them."""

    rows: list
    text: str
    version: str


def spoken(identifier):
    """Return an identifier in words: ``data-science`` is "Data Science"."""
    return identifier.replace("-", " ").title()


def _uses(records):
    """
    Return the sources of each record, and the records that use each source.

    A record uses a source that one of its sections cites, or that is related to
    it, whichever of the two names the other.
    """
    kinds = {record["id"]: record["kind"] for record in records}
    sources = {name: set() for name in kinds}
    users = {name: set() for name in kinds}
    for record in records:
        mine = record["id"]
        pairs = {
            (mine, citation["source_id"])
            for section in record["sections"]
            for citation in section["citations"]
        }
        for other in record["related"]:
            pairs |= {(mine, other), (other, mine)}
        for user, source in pairs:
            if kinds.get(source) == "source" and kinds.get(user, "source") != "source":
                sources[user].add(source)
                users[source].add(user)
    return kinds, sources, users


def _picture(app, record):
    """Return the places of the first picture, from the root of the site, and its text."""
    first = next(iter(whiteboard_images(record)), None)
    if not first:
        return (), ""
    places = addresses(app._ai_learn_stores, record, first)
    copied = app.env.images.get(places[0])
    if copied:
        places = (f"{app.builder.imagedir}/{copied[1]}", *places[1:])
    return places, first["alt"]


def describe(app, record, sources=(), users=()):
    """
    Return what lists show of one record.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        After all documents are read: the addresses depend on them.
    record : dict
        A record of the validated content.
    sources : collection of str
        The sources that the record uses.
    users : iterable of str
        The kinds of the records that use this source, one for each record.

    Returns
    -------
    dict
        Only what the record has. ``href``, ``image`` with its ``copies`` and the
        places of a ``film`` are addresses from the root of the site, or on another
        server; ``original`` is the address of a source elsewhere.
    """
    docname, users = record_docname(app, record), list(users)
    # A player of another site stands only where the site has switched them on.
    youtube, reel = "", ()
    if record["kind"] == "video":
        youtube, reel = film(app._ai_learn_stores, record, app.config.ai_learn_media)
    pictures, alt = _picture(app, record)
    counted = [
        f"{users.count(name)} {words.one if users.count(name) == 1 else words.many}"
        for name, words in KINDS.items()
        if name in users
    ]
    row = {
        "id": record["id"],
        "kind": record["kind"],
        "title": record["title"],
        "summary": record["summary"],
        "categories": record["domains"],
        "created": record.get("created_at", ""),
        "href": (
            app.builder.get_target_uri(docname)
            if docname in app.env.found_docs
            else record.get("url", "")
        ),
        "original": record.get("url", "") if record["kind"] == "source" else "",
        "image": pictures[0] if pictures else "",
        "copies": list(pictures[1:]),
        "alt": alt,
        "embed": youtube and "https://www.youtube-nocookie.com/embed/" + youtube,
        "film": list(reel),
        "sources": len(sources),
        "status": spoken(record.get("status", "")),
        "publisher": record.get("publisher", ""),
        "format": record.get("format", ""),
        "used": ", ".join(counted),
        **record.get("metrics", {}),
    }
    return {field: value for field, value in row.items() if value}


def catalog(app):
    """
    Return the catalog of the site, the newest records first.

    It is made once for a build. The same content gives the same text.
    """
    made = getattr(app, "_ai_learn_list_catalog", None)
    if made is None:
        records = [r for r in app._ai_learn_catalog["subjects"] if r["kind"] in KINDS]
        kinds, sources, users = _uses(records)
        rows = [
            describe(
                app,
                record,
                sources[record["id"]],
                [kinds[user] for user in users[record["id"]]],
            )
            for record in records
        ]
        rows.sort(key=lambda row: (row["title"].casefold(), row["id"]))
        rows.sort(key=lambda row: row.get("created", ""), reverse=True)
        text = f"window.AI_LEARN_CATALOG={safe_json(rows)};\n"
        version = hashlib.sha256(text.encode()).hexdigest()[:8]
        made = app._ai_learn_list_catalog = Catalog(rows, text, version)
    return made


def small_words(config, env):
    """Return the words of the site's language that name nothing, and the English ones."""
    language = config.html_search_language or config.language or "en"
    index = IndexBuilder(env, language, config.html_search_options, None)
    return sorted(SMALL_WORDS | set(index.lang.stopwords))


def search_records(app):
    """
    Return what *Explore a topic* searches: every record with its texts and links.

    Returns
    -------
    Catalog
        Made once for a build. A row has the ``title``, the ``summary``, the
        ``categories``, the texts (``parts``: title and body), the address of a
        source (``url``) and of its ``page``, and the ids of the ``related``
        records.

    Notes
    -----
    **Developer note** -- Two records belong together when one names the other as
    related or cites it. The browser sees the link from both sides.
    """
    made = getattr(app, "_ai_learn_search_records", None)
    if made is None:
        shown = {row["id"]: row for row in catalog(app).rows}
        by_id = {r["id"]: r for r in app._ai_learn_catalog["subjects"]}
        records = [by_id[identity] for identity in shown]
        links = defaultdict(set)
        for record in records:
            cited = {c["source_id"] for s in record["sections"] for c in s["citations"]}
            for other in cited.union(record["related"]) - {record["id"]}:
                links[record["id"]].add(other)
                links[other].add(record["id"])
        rows = [
            {
                "id": record["id"],
                "kind": record["kind"],
                "called": KINDS[record["kind"]].one,
                "title": record["title"],
                "summary": record["summary"],
                "categories": [spoken(name) for name in record["domains"]],
                "url": record.get("url", ""),
                "href": shown[record["id"]].get("href", ""),
                "page": record_docname(app, record) in app.env.found_docs,
                "related": sorted(links[record["id"]] & shown.keys()),
                "parts": [
                    [part["title"], part["body"][:MAX_PART]]
                    for part in record["sections"]
                    if part["body"].strip()
                ],
            }
            for record in records
        ]
        found = {"small": small_words(app.config, app.env), "rows": rows}
        text = f"window.AI_LEARN_RECORDS={safe_json(found)};\n"
        version = hashlib.sha256(text.encode()).hexdigest()[:8]
        made = app._ai_learn_search_records = Catalog(rows, text, version)
    return made


def write_catalog(app, exception):
    """Write :data:`CATALOG` and :data:`RECORDS` at the end of a build, if they have changed."""
    if exception or app.builder.format != "html":
        return
    for name, made in ((CATALOG, catalog(app)), (RECORDS, search_records(app))):
        target, raw = Path(app.outdir, "_static", name), made.text.encode()
        if not target.is_file() or target.read_bytes() != raw:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)


def explore_box(app, docname, kind=""):
    """
    Return the words and the addresses of the box that asks for records.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        After all documents are read.
    docname : str
        The page that has the box. The addresses are relative to it.
    kind : str, default=""
        A key of :data:`KINDS` above the list of that kind, else "".

    Returns
    -------
    dict
        ``new`` names the page where a record of each kind is started, "#" where
        the site has none. ``search`` is the search of the whole site.

    Notes
    -----
    **Developer note** -- The field of a list is not named ``q``: the search of
    Sphinx empties each field of that name when a page opens.
    """
    here = app.builder.get_target_uri(docname)
    address = relative_uri(here, "_static/" + RECORDS)
    asks = "A word or a question"
    if kind in ("", "source"):
        asks = "A word, a question, or the address of a source"
    return {
        "id": f"learn-{kind}-query" if kind else "learn-query",
        "list": bool(kind),
        "field": "find" if kind else "q",
        "name": f"Explore {KINDS[kind].many}" if kind else "Explore a topic",
        "hint": asks,
        "site": app.config.ai_learn_site_id,
        "search": app.builder.get_relative_uri(docname, "search"),
        "records": f"{address}?v={search_records(app).version}",
        "new": {name: _generation_href(app, docname, name) for name in KINDS},
    }


def explore_context(app, pagename, templatename, context, doctree):
    """Give the box above a record its words and addresses."""
    if doctree is not None and any(doctree.findall(PageMarker)):
        context["learn_explore"] = explore_box(app, pagename)


class SearchDirective(SphinxDirective):
    """
    Place the box that asks for the records of AI Learn.

    Notes
    -----
    **User note** -- ``.. ai-topic-search::`` has no options. It stands on the
    start page of AI Learn, and can stand on the first page of a site.
    """

    def run(self):
        root = component("search-box.html", {}, replace=True)
        root["topic_search"] = True
        return [root]


class ExplorerDirective(SphinxDirective):
    """Place the list of one kind. ``offset`` counts the records of earlier pages."""

    required_arguments = 1
    option_spec: ClassVar = {
        "offset": directives.nonnegative_int,
        "show-more": show_more_option,
    }

    def run(self):
        kind = self.arguments[0]
        if kind not in KINDS:
            raise self.error("Unknown explorer kind")
        lookup(self)  # The page changes with the content.
        root = component(
            "explorer.html",
            {
                "kind": kind,
                "offset": self.options.get("offset", 0),
                "show_more": (
                    self.options.get("show-more")
                    or way_of(self.config.ai_learn_show_more, kind)
                ),
            },
            replace=True,
        )
        root["explorer"] = True
        return [root]


def _page_of_list(app, docname, number):
    """Return the address of page *number* of a list, counted from 0, or ""."""
    name = f"page-{number + 1}" if number else "index"
    target = "/".join([*docname.split("/")[:-1], name])
    if target not in app.env.found_docs:
        return ""
    return app.builder.get_relative_uri(docname, target)


def _lists(app, docname):
    """Return the list of each kind that has records and a page: its words and its address."""
    kinds, found = {row["kind"] for row in catalog(app).rows}, []
    for kind, words in KINDS.items():
        target = f"{app.config.ai_learn_content_root}/{DIRECTORIES[kind]}/index"
        if kind in kinds and target in app.env.found_docs:
            href = app.builder.get_relative_uri(docname, target)
            found.append(
                {"kind": kind, "one": words.one, "many": words.many, "href": href}
            )
    return found


def list_context(app, docname, kind, offset=0):
    """
    Return what ``explorer.html`` needs for one page of a list.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        After all documents are read.
    docname : str
        The page. The addresses are relative to it.
    kind : str
        A key of :data:`KINDS`.
    offset : int, default=0
        How many records the pages before this one hold.

    Returns
    -------
    dict
        The records of this page, and what the controls offer: the categories,
        details and orders that occur in the whole list. ``lists`` names the
        lists of the other kinds, as JSON for ``explorer.js``.
    """
    here, size = app.builder.get_target_uri(docname), page_size(kind)
    number = offset // size
    site, address = catalog(app), relative_uri(here, "_static/" + CATALOG)
    rows = [row for row in site.rows if row["kind"] == kind]
    last = number + 1 >= page_count(len(rows), size)
    end = len(rows) if last else offset + size
    details = [d for d in KINDS[kind].details if any(d.field in row for row in rows)]
    categories = {name for row in rows for name in row.get("categories", ())}
    orders = {
        "created:desc": "Newest first",
        "created:asc": "Oldest first",
        "title:asc": "Title, A to Z",
        "title:desc": "Title, Z to A",
        **{f"{d.field}:{'desc' if d.descending else 'asc'}": d.order for d in details},
    }

    def from_here(row):
        def near(address):
            return address if "://" in address else relative_uri(here, address)

        moved = {name: near(row[name]) for name in ("href", "image") if name in row}
        for name in ("copies", "film"):
            if name in row:
                moved[name] = [near(address) for address in row[name]]
        return {**row, **moved}

    return {
        "words": KINDS[kind],
        "size": size,
        "total": len(rows),
        "records": [from_here(row) for row in rows[offset:end]],
        "details": details,
        "names": {name: spoken(name) for name in categories},
        "orders": orders,
        "previous": _page_of_list(app, docname, number - 1) if number else "",
        "next": "" if last else _page_of_list(app, docname, number + 1),
        "catalog": f"{address}?v={site.version}",
        "lists": safe_json([r for r in _lists(app, docname) if r["kind"] != kind]),
        "learn_explore": explore_box(app, docname, kind),
        **library_links(app, docname),
    }


def fill_lists(app, doctree, docname):
    """Complete the lists and the boxes of a page, now that every document is known."""
    if app.builder.format != "html":
        return
    for node in doctree.findall(Component):
        context = node["context"]
        if node.get("explorer"):
            context.update(
                list_context(app, docname, context["kind"], context["offset"])
            )
        elif node.get("topic_search"):
            context["learn_explore"] = explore_box(app, docname)


def setup_explorer(app):
    """Register the lists."""
    setup_show_more(app)
    # The lists ask what explore.js knows.
    app.add_js_file("explore.js", defer="defer", priority=610)
    app.add_js_file("explorer.js", defer="defer", priority=611)
    app.add_directive("ai-topic-search", SearchDirective)
    app.add_directive("ai-topic-explorer", ExplorerDirective)
    app.connect("doctree-resolved", fill_lists)
    # Before page_context (900), whose answer is the last one that Sphinx asks for.
    app.connect("html-page-context", explore_context, priority=899)
    app.connect("build-finished", write_catalog)
