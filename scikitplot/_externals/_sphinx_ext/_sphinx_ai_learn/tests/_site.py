"""A small site for the tests of the lists: records, and an app that knows their pages."""

from __future__ import annotations

from types import SimpleNamespace

from sphinx.util.osutil import relative_uri

from _sphinx_ext._sphinx_ai_learn._materialize import page_count
from _sphinx_ext._sphinx_ai_learn._stores import media_stores


def record(kind, name, day=1, **more):
    """A valid record. ``day`` is the day in October 2026 on which it was added."""
    return {
        "id": f"{kind}-{name.lower()}", "kind": kind, "title": name, "summary": "", "domains": [], "related": [],
        "sections": [], "created_at": f"2026-10-{day:02d}T08:00:00Z", **more,
    }


class Environment(SimpleNamespace):
    """Of the search index of Sphinx only the list of small words is used, so the index is empty."""

    def __getattr__(self, name):
        if name.startswith("_search_index_"):
            return {}
        raise AttributeError(name)


def app(records, media=True, builder="html", images=None, pages=None, stores=None, language="en"):
    """
    What the lists use of Sphinx.

    Each record has a page, and each list has one where a new record starts. ``pages``
    says how many pages each list has; it is counted from the records when it is not given. ``stores`` is the setting
    ``ai_learn_media_store``.
    """
    folders = {"topic": "topics", "problem": "open-problems", "source": "sources", "video": "videos", "audio": "audios",
               "document": "documents", "whiteboard": "whiteboards"}
    routes = {row["id"]: f"{folders[row['kind']]}/{row['id']}/index" for row in records}
    found = {"learn-ai/bookmarks/index", "learn-ai/collections/index", *("learn-ai/" + route for route in routes.values())}
    for kind, folder in folders.items():
        count = pages or page_count(sum(row["kind"] == kind for row in records), 12)
        found |= {f"learn-ai/{folder}/index", f"learn-ai/{folder}/new", *(f"learn-ai/{folder}/page-{number}" for number in range(2, count + 1))}

    def target(docname):
        if builder == "dirhtml":
            return docname[: -len("index")] if docname.endswith("/index") else docname + "/"
        return docname + ".html"

    return SimpleNamespace(
        builder=SimpleNamespace(
            format="html", imagedir="_images", get_target_uri=target,
            get_relative_uri=lambda here, there: relative_uri(target(here), target(there)),
        ),
        config=SimpleNamespace(ai_learn_content_root="learn-ai", ai_learn_media=media, ai_learn_site_id="farm", language=language, html_search_language=None, html_search_options={}),
        env=Environment(found_docs=found, images=images or {}, domains=None, version=None),
        _ai_learn_catalog={"subjects": records},
        _ai_learn_stores=media_stores(stores or {}),
        _ai_learn_routes=routes,
    )
