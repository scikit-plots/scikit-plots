# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_versions.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Show the versions of a text: the newest below it, all of them on pages of their own.

Notes
-----
**User note** -- Below a text stand its published version and the newest others,
:data:`SHOWN` in all. *All versions* leads to a page with every version of that text,
:data:`ON_A_PAGE` on each. A version keeps its number: 1 is the first that was
published. No version is deleted, and a page of a record is as long with a thousand
versions as with six.

**Developer note** -- A page gets a record without its history
(:func:`._schema.published_only`), and the versions are added when it is written, so no
stored document has them. The pages with all versions are no documents: Sphinx collects
them at the end of a build. So a text that was replaced is in no search, in no list and in
no page file for the AI, and search engines are asked to leave it out.
"""

from __future__ import annotations

from html import escape

from sphinx.locale import __

from ._generation import byline
from ._pages import Component, _votes, record_docname, record_href
from ._recipe import shown_recipe
from ._text import text_html

#: Versions below a text, with the published one.
SHOWN = 5

#: Versions on one page of all versions.
ON_A_PAGE = 50

#: Builders that write one page for each document.
BUILDERS = frozenset({"html", "dirhtml"})


def numbered(rows):
    """
    Return the versions that have words, the newest first, each with its number.

    Parameters
    ----------
    rows : iterable of dict
        The versions of a text in the order in which they were published.

    Returns
    -------
    list of tuple
        The number of a version, the version, and the one that it replaced or None.
    """
    written = [row for row in rows if row["body"].strip()]
    before = [None, *written]
    return [
        (number, row, before[number - 1])
        for number, row in reversed(list(enumerate(written, 1)))
    ]


class History:
    """
    All versions of one text, and the pages that show them.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The site.
    record : dict
        The record of the text, as a page gets it.
    part : dict
        The part of the record. A part without a text has no versions.
    """

    def __init__(self, app, record, part):
        rows = app._ai_learn_versions.get(record["id"], {}).get(part.get("id"), ())
        self.app, self.record, self.part = app, record, part
        self.published = part.get("active_generation_id")
        self.versions = numbered(rows)

    def pages(self):
        """Return the names of the pages with all versions. No page is needed for a few."""
        if self.app.builder.name not in BUILDERS or len(self.versions) <= SHOWN:
            return []
        folder = record_docname(self.app, self.record).rsplit("/", 1)[0]
        count = -(-len(self.versions) // ON_A_PAGE)
        leaves = ("index", *(f"page-{number}" for number in range(2, count + 1)))
        return [f"{folder}/versions/{self.part['id']}/{leaf}" for leaf in leaves]

    def address(self, docname, number):
        """
        Return the address of the page that shows a version, or "" where there is none.

        Parameters
        ----------
        docname : str
            The page that has the link.
        number : int
            The version.
        """
        pages = self.pages()
        if not pages:
            return ""
        page = pages[(len(self.versions) - number) // ON_A_PAGE]
        return self.app.builder.get_relative_uri(docname, page)

    def newest(self):
        """Return the published version and the newest others, :data:`SHOWN` in all."""
        first = sorted(self.versions, key=lambda row: row[1]["id"] != self.published)
        return first[:SHOWN]

    def shown(self, docname, here):
        """
        Return versions as ``learn/version.html`` shows them.

        Parameters
        ----------
        docname : str
            The page that shows them.
        here : list of tuple
            The versions, from :func:`numbered`.

        Returns
        -------
        list of dict
            What :func:`._generation.byline` says, ``id``, ``number``, ``published``,
            ``recipe``, ``replaces`` (``href`` and ``date``), ``votes`` and ``html``.
        """
        app, record, part = self.app, self.record, self.part
        catalog = {row["id"]: row for row in app._ai_learn_catalog["subjects"]}
        dates = {
            row["id"]: row["created_at"][:10]
            for rows in app._ai_learn_versions.get(record["id"], {}).values()
            for row in rows
        }
        ratings = getattr(app, "_ai_learn_generation_feedback", {})
        on_this_page = {row["id"] for _, row, _ in here}
        shown = []
        for number, row, before in here:
            recipe = shown_recipe(row.get("recipe"), catalog, own=record, dates=dates)
            for source in recipe.get("records", ()):
                if source["id"] in catalog:
                    source["href"] = record_href(app, docname, catalog[source["id"]])
            replaces = {}
            if before:
                near = before["id"] in on_this_page
                page = "" if near else self.address(docname, number - 1)
                replaces = {
                    "href": f"{page}#text-{before['id']}",
                    "date": before["created_at"][:10],
                }
            votes = ratings.get((record["id"], part["id"], row["id"]), ())
            shown.append(
                {
                    **byline(row),
                    "id": row["id"],
                    "number": number,
                    "published": row["id"] == self.published,
                    "recipe": recipe,
                    "replaces": replaces,
                    "votes": _votes(votes),
                    "html": text_html(row["body"]),
                }
            )
        return shown


def show_versions(app, doctree, docname):
    """
    Give each text on a page its published version and the newest others.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The site.
    doctree : docutils.nodes.document
        The page.
    docname : str
        Its name.
    """
    if app.builder.format != "html":
        return
    for item in doctree.findall(Component):
        if item.get("section_component"):
            ctx = item["context"]
            history = History(app, ctx["subject"], ctx["part"])
            shown = history.shown(docname, history.newest())
            ctx["generations"] = shown
            ctx["published"] = next((row for row in shown if row["published"]), {})
            ctx["versions"] = len(history.versions)
            ctx["all_versions"] = history.address(docname, len(history.versions))


def version_pages(app):
    """
    Yield the pages with all versions of a text.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The site, after its documents were written.

    Yields
    ------
    tuple
        The name of a page, what its template gets, and the template of the theme.
    """
    for record in app._ai_learn_catalog["subjects"]:
        for part in record["sections"]:
            history = History(app, record, part)
            pages = history.pages()
            for index, name in enumerate(pages):
                first = index * ON_A_PAGE
                near = {"newer": index - 1, "older": index + 1}
                title = __("All versions of %s") % part["title"]
                home = record_href(app, name, record)
                context = {
                    "title": title,
                    "record": record,
                    "home": home,
                    "rows": history.shown(
                        name, history.versions[first : first + ON_A_PAGE]
                    ),
                    "versions": len(history.versions),
                    "page": index + 1,
                    "pages": len(pages),
                    **{
                        side: app.builder.get_relative_uri(name, pages[other])
                        for side, other in near.items()
                        if 0 <= other < len(pages)
                    },
                }
                yield (
                    name,
                    # A theme prints the titles as they are: from Sphinx it gets them as HTML.
                    {
                        "title": escape(f"{title} · {record['title']}"),
                        "body": app.builder.templates.render(
                            "learn/versions.html", context
                        ),
                        "parents": [{"link": home, "title": escape(record["title"])}],
                        "metatags": '<meta name="robots" content="noindex">',
                        "learn_parts": ("versions.html",),
                    },
                    "page.html",
                )


def setup_versions(app):
    """Connect the versions of the texts to a site."""
    app.connect("doctree-resolved", show_versions)
    app.connect("html-collect-pages", version_pages)
