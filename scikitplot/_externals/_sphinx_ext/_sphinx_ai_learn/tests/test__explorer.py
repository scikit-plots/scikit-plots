"""What a list shows, and the catalog behind it (``_explorer.py``, ``explorer.html``)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")
pytest.importorskip("sphinx")

from _sphinx_ext._sphinx_ai_learn import _explorer as E  # noqa: E402
from _sphinx_ext._sphinx_ai_learn._materialize import DIRECTORIES, page_count  # noqa: E402

from _site import app, record  # noqa: E402

TEMPLATES = Path(__file__).resolve().parents[1] / "_templates"


def rendered(site, kind, offset=0, docname=None, **options):
    """One page of a list, as Sphinx writes it."""
    docname = docname or f"learn-ai/{DIRECTORIES[kind]}/{'index' if not offset else f'page-{offset // 12 + 1}'}"
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES)), autoescape=False)  # noqa: S701 - as Sphinx does
    return env.get_template("learn/explorer.html").render(
        **{"kind": kind, "offset": offset, "show_more": "press-then-scroll", **E.list_context(site, docname, kind, offset), **options}
    )


class Words(HTMLParser):
    """The texts of a page without its scripts and templates, and its links."""

    def __init__(self, html):
        super().__init__()
        self.words, self.links, self.inside = [], [], 0
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.inside += tag in ("template", "script")
        if not self.inside:
            self.links += [value for name, value in attrs if name in ("href", "src")]

    def handle_endtag(self, tag):
        self.inside -= tag in ("template", "script")

    def handle_data(self, data):
        if not self.inside and data.strip():
            self.words.append(" ".join(data.split()))


def test_every_kind_with_a_folder_has_a_list():
    assert set(E.KINDS) == set(DIRECTORIES)
    assert {words.layout for words in E.KINDS.values()} == {"table", "cards"}


def test_the_newest_record_is_first_and_a_tie_goes_by_title():
    site = app([record("topic", name, day) for name, day in (("Pine", 2), ("Beech", 1), ("ash", 1), ("Yew", 9))])
    assert [row["title"] for row in E.catalog(site).rows] == ["Yew", "Pine", "ash", "Beech"]
    assert E.catalog(site) is E.catalog(site)


def test_a_record_shows_what_it_has_and_nothing_else():
    site = app([record("topic", "Plain")])
    assert E.catalog(site).rows == [
        {"id": "topic-plain", "kind": "topic", "title": "Plain", "created": "2026-10-01T08:00:00Z",
         "href": "learn-ai/topics/topic-plain/index.html"}
    ]
    words = Words(rendered(site, "topic")).words
    assert "Plain" in words
    # The words of the template that no record needs: a label, an order.
    assert not {"Sources", "Citations", "Most sources", "—", "0"} & set(words)


def test_metrics_and_status_stand_where_a_record_has_them():
    site = app([
        record("topic", "Loud", metrics={"citations": 1200, "x": 0}), record("topic", "Quiet"),
        record("problem", "Hard", status="partial"), record("problem", "New"),
    ])
    context = E.list_context(site, "learn-ai/topics/index", "topic")
    assert [detail.field for detail in context["details"]] == ["citations"]
    assert list(context["orders"].items())[-1] == ("citations:desc", "Most citations")
    words = Words(rendered(site, "topic")).words
    assert words.count("1200") == words.count("Citations") == 1
    words = Words(rendered(site, "problem")).words
    assert words.count("Partial") == 1 and "Unverified" not in words


def test_a_source_names_who_uses_it():
    cited = {"sections": [{"title": "Summary", "body": "", "citations": [{"source_id": "source-book"}, {"source_id": "source-book"}]}]}
    site = app([
        record("topic", "One", **cited), record("topic", "Two", related=["source-book"]), record("problem", "Three", **cited),
        record("source", "Book", related=["topic-one"], publisher="Press", format="HD video", url="https://example.org/book"),
        record("source", "Alone", related=["source-book"], url="https://example.org/alone"),
    ])
    rows = {row["id"]: row for row in E.catalog(site).rows}
    assert rows["source-book"]["used"] == "2 topics, 1 open problem"
    assert "used" not in rows["source-alone"], "a source is not used by another source"
    assert [rows[name]["sources"] for name in ("topic-one", "topic-two", "problem-three")] == [1, 1, 1]
    page = Words(rendered(site, "source"))
    assert {"2 topics, 1 open problem", "Press", "HD video", "Open original source ↗"} <= set(page.words)
    assert "https://example.org/book" in page.links


@pytest.mark.parametrize("count", [0, 1, 12, 13, 18, 19, 25, 30, 31])
def test_the_pages_of_a_list_hold_every_record_once(count):
    site = app([record("topic", f"T{number:02d}", number % 28 + 1) for number in range(count)])
    seen, here, steps = [], "index", 0
    while here:
        docname, offset = f"learn-ai/topics/{here}", steps * 12
        context = E.list_context(site, docname, "topic", offset)
        seen += [row["id"] for row in context["records"]]
        steps += 1
        assert bool(context["previous"]) == (steps > 1)
        here = context["next"][: -len(".html")]
    assert sorted(seen) == sorted(row["id"] for row in site._ai_learn_catalog["subjects"])
    assert steps == page_count(count, 12)


@pytest.mark.parametrize(("size", "pages"), [(12, {0: 1, 12: 1, 18: 1, 19: 2, 30: 2, 31: 3, 402: 33}), (5, {5: 1, 7: 1, 8: 2}), (1, {1: 1, 2: 2})])
def test_no_page_is_written_for_a_few_records(size, pages):
    """The browser counts in the same way: ``test_a_short_rest_comes_along`` in ``test_show_more_js.py``."""
    assert {total: page_count(total, size) for total in pages} == pages


def test_a_link_never_leads_to_a_page_that_is_not_there():
    site = app([record("topic", f"T{number}") for number in range(19)], pages=1)
    context = E.list_context(site, "learn-ai/topics/index", "topic")
    assert context["next"] == ""


def test_the_controls_know_what_is_on_other_pages():
    site = app([
        *(record("topic", f"T{number}", 20, domains=["data-science"]) for number in range(18)),
        record("topic", "Old", 1, domains=["poisonous"]),
    ])
    html = rendered(site, "topic")
    assert '<option value="poisonous">Poisonous</option>' in html
    assert "Old" not in Words(html).words
    assert "19 topics" in Words(html).words
    assert "Topics 13 to 19 of 19" in Words(rendered(site, "topic", 12)).words


def test_the_page_says_how_the_list_goes_on():
    assert 'data-show-more="scroll"' in rendered(app([record("topic", "Pine")]), "topic", show_more="scroll")


def test_an_empty_list_says_so_and_can_be_asked():
    """The first reader of a new site asks as well, and is led to the page where the first record starts."""
    html = rendered(app([]), "audio")
    assert {"No audio items yet.", "Explore audio items"} <= set(Words(html).words)
    assert re.search(r'<button[^>]*data-explorer-filter-toggle[^>]* hidden>', html)
    table = rendered(app([]), "topic")
    assert re.search(r'<div class="learn-table-scroll"[^>]* hidden>', table)


def test_the_box_has_the_words_and_the_addresses_of_its_page():
    site = app([record("topic", "Pine"), record("source", "Book", url="https://example.org/")])
    site.env.found_docs.remove("learn-ai/videos/new")
    above, lists = E.explore_box(site, "learn-ai/topics/topic-pine/index"), E.explore_box(site, "learn-ai/sources/index", "source")
    assert (above["name"], above["field"], above["list"]) == ("Explore a topic", "q", False)
    assert (lists["name"], lists["field"], lists["list"]) == ("Explore sources", "find", True)
    assert "address of a source" in above["hint"] and "address of a source" in lists["hint"]
    assert "address" not in E.explore_box(site, "learn-ai/topics/index", "topic")["hint"]
    assert above["records"] == f"../../../_static/{E.RECORDS}?v={E.search_records(site).version}"
    assert (above["new"]["topic"], lists["new"]["topic"], lists["new"]["video"]) == ("../new.html", "../topics/new.html", "#")
    assert (above["search"], lists["search"]) == ("../../../search.html", "../../search.html")
    assert len({E.explore_box(site, "x", kind)["id"] for kind in ("", *E.KINDS)}) == len(E.KINDS) + 1, "two boxes of a page need two names"


def test_a_list_knows_the_other_lists_that_have_something():
    site = app([record("topic", "Pine"), record("source", "Book"), record("video", "Film"), record("problem", "Why")])
    site.env.found_docs.remove("learn-ai/videos/index")
    others = json.loads(E.list_context(site, "learn-ai/topics/index", "topic")["lists"])
    assert others == [{"kind": "problem", "one": "open problem", "many": "open problems", "href": "../open-problems/index.html"},
                      {"kind": "source", "one": "source", "many": "sources", "href": "../sources/index.html"}]


def test_a_list_leads_to_the_marks_of_the_reader_where_a_site_has_them():
    site = app([record("topic", "Pine")])
    assert ["../bookmarks/index.html", "../collections/index.html"] == Words(rendered(site, "topic")).links[:2]
    site.env.found_docs -= {"learn-ai/bookmarks/index", "learn-ai/collections/index"}
    assert not {"Bookmarks", "Collections"} & set(Words(rendered(site, "topic")).words)


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
def test_every_address_is_right_from_the_page_it_stands_on(builder):
    site = app([
        record("whiteboard", "Board", media={"image": "/_static/a b.svg", "alt": "A <drawing>"}),
        record("video", "Film", media={"youtube_id": "abcdefghijk"}),
    ], builder=builder, images={"_static/a b.svg": ({"x"}, "a b1.svg")})
    end = "" if builder == "dirhtml" else "index.html"
    board = Words(rendered(site, "whiteboard"))
    assert board.links == [f"../bookmarks/{end}", f"../collections/{end}", f"whiteboard-board/{end}", "../../_images/a b1.svg"]
    assert 'alt="A &lt;drawing&gt;"' in rendered(site, "whiteboard")
    assert "https://www.youtube-nocookie.com/embed/abcdefghijk" in Words(rendered(site, "video")).links
    context = E.list_context(site, "learn-ai/videos/index", "video")
    assert context["catalog"] == f"../../_static/learn-catalog.js?v={E.catalog(site).version}"
    # Without a copy among the pictures of the site, the file in _static is named.
    assert E.describe(app([]), record("whiteboard", "B", media={"image": "/_static/x.svg", "alt": "x"}))["image"] == "_static/x.svg"


def test_a_player_of_another_site_needs_the_consent_of_the_site():
    film = record("video", "Film", media={"youtube_id": "abcdefghijk"})
    assert "embed" not in E.describe(app([film], media=False), film)
    assert "youtube" not in " ".join(Words(rendered(app([film], media=False), "video")).links)


def test_text_of_a_record_stays_text():
    bad = '</script></template><img src=x onerror="run()">'
    site = app([record("source", bad, summary=bad, publisher=bad, format=bad, domains=["a-b"], url="https://example.org/?a=1&b=2")])
    html = rendered(site, "source")
    assert "<img" not in html.replace("&lt;img", "") and "</script" not in html
    assert Words(html).words.count(bad) == 4
    text = E.catalog(site).text
    assert "<" not in text and text.isascii()
    assert json.loads(text.split("=", 1)[1].rstrip(";\n"))[0]["title"] == bad


def test_the_catalog_is_written_once_and_only_for_a_finished_site(tmp_path):
    site = app([record("topic", "One")])
    site.outdir, target = tmp_path, tmp_path / "_static" / E.CATALOG
    E.write_catalog(site, RuntimeError("the build failed"))
    site.builder.format = "latex"
    E.write_catalog(site, None)
    assert not target.exists()
    site.builder.format = "html"
    E.write_catalog(site, None)
    first = target.stat().st_mtime_ns
    assert target.read_text(encoding="utf-8").startswith('window.AI_LEARN_CATALOG=[{"id": "topic-one"')
    E.write_catalog(site, None)
    assert target.stat().st_mtime_ns == first
    other = app([record("topic", "Two")])
    other.outdir = tmp_path
    E.write_catalog(other, None)
    assert "topic-two" in target.read_text(encoding="utf-8")
