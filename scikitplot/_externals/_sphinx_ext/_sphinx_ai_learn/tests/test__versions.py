# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/tests/test__versions.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""A text can have any number of versions: what a page shows of them, and where the others are."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from _sphinx_ext._sphinx_ai_learn import _materialize, _schema
from _sphinx_ext._sphinx_ai_learn._generation import byline
from _sphinx_ext._sphinx_ai_learn._materialize import canonical_record_json_files, load_content_tree
from _sphinx_ext._sphinx_ai_learn._pages import component
from _sphinx_ext._sphinx_ai_learn._publication_request_cli import REQUEST_CONTRACT, SECTION_DRAFT_CONTRACT, plan_publication_request
from _sphinx_ext._sphinx_ai_learn._schema import LearnValidationError, published_only, validate_catalog
from _sphinx_ext._sphinx_ai_learn._versions import ON_A_PAGE, SHOWN, numbered, show_versions, version_pages

import _site

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parent
AI = {"authorship": "ai-generated", "model": "lab/Small-1"}


def version(number, **more):
    """One version of a text, as a record has it."""
    return {"id": f"v{number}", "created_at": f"2026-10-{1 + number % 28:02d}T08:00:00Z", "body": f"Text {number}.", "citations": [], "links": [],
            "contributors": ["Ada"], "provenance": AI, **more}


def text(rows, shown=None):
    """A part of a record with these versions. The last one is published, or *shown*."""
    now = next(row for row in rows if row["id"] == (shown or rows[-1]["id"]))
    return {"id": "summary", "title": "Summary", **{key: now[key] for key in ("body", "citations", "links", "contributors")},
            "generations": rows, "active_generation_id": now["id"]}


def site(part, builder="html", title="Owl"):
    """What the module uses of Sphinx, with one topic whose summary has these versions."""
    record = {**_site.record("topic", "Owl", sections=[part]), "title": title}
    app = _site.app([published_only(record)], builder=builder)
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE.parent / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    app.builder.name = builder
    app.builder.templates = SimpleNamespace(render=lambda name, context: env.get_template(name).render(context))
    app._ai_learn_versions = {record["id"]: {part["id"]: part["generations"]}}
    return app


def on_the_page(app):
    """The versions below the text on the page of the topic."""
    (record,) = app._ai_learn_catalog["subjects"]
    node = component("section-start.html", {"subject": record, "part": record["sections"][0]}, "section-end.html")
    node["section_component"] = True
    show_versions(app, SimpleNamespace(findall=lambda kind: [node]), "learn-ai/topics/topic-owl/index")
    return node["context"]


def test_a_version_keeps_its_number_and_knows_what_it_replaced():
    first, empty, second, third = version(1), version(2, body=" \n"), version(3), version(4)
    # Somebody took the words away once. That is no version that can be read.
    assert numbered([first, empty, second, third]) == [(3, third, second), (2, second, first), (1, first, None)]
    assert numbered([]) == numbered([empty]) == []


@pytest.mark.parametrize("count", [1, 2, SHOWN, SHOWN + 1, 1000])
def test_a_page_is_as_long_with_a_thousand_versions(count):
    ctx = on_the_page(site(text([version(number) for number in range(1, count + 1)])))
    assert [row["number"] for row in ctx["generations"]] == list(range(count, max(0, count - SHOWN), -1))
    assert ctx["versions"] == count
    assert ctx["published"]["id"] == f"v{count}"
    assert ctx["all_versions"] == ("versions/summary/index.html" if count > SHOWN else "")


def test_the_published_version_is_the_first_also_when_it_is_old():
    rows = [version(number) for number in range(1, 11)]
    ctx = on_the_page(site(text(rows, shown="v2")))
    assert [(row["number"], row["published"]) for row in ctx["generations"]] == [(2, True), (10, False), (9, False), (8, False), (7, False)]
    assert ctx["published"]["number"] == 2
    # A text without words is no text: nothing is published, and nobody made it.
    nothing = text([*rows, version(11, body="")])
    assert on_the_page(site(nothing))["published"] == {}


def pages_of(app):
    return [(name, context, theirs) for name, context, theirs in version_pages(app)]


@pytest.mark.parametrize("builder", ["html", "dirhtml"])
@pytest.mark.parametrize("count", [SHOWN + 1, ON_A_PAGE, ON_A_PAGE + 1, 2 * ON_A_PAGE + 20])
def test_every_version_is_on_one_page_and_every_link_leads_to_it(builder, count):
    rows = [version(number, recipe={"from": [{"id": "topic-owl", "generation": f"v{max(1, number - 1)}"}]}) for number in range(1, count + 1)]
    app = site(text(rows), builder)
    pages = pages_of(app)
    folder = "learn-ai/topics/topic-owl/versions/summary/"
    assert [name for name, _, _ in pages] == [folder + ("index" if index == 0 else f"page-{index + 1}") for index in range(-(-count // ON_A_PAGE))]
    where, found = {}, []
    for name, context, template in pages:
        assert template == "page.html"
        # An old text is nothing that a search should find.
        assert context["metatags"] == '<meta name="robots" content="noindex">'
        assert context["title"] == "All versions of Summary · Owl"
        here = re.findall(r'<details id="text-(v\d+)">', context["body"])
        found += here
        where.update(dict.fromkeys(here, name))
        assert context["parents"] == [{"link": app.builder.get_relative_uri(name, "learn-ai/topics/topic-owl/index"), "title": "Owl"}]
    assert found == [f"v{number}" for number in range(count, 0, -1)]
    assert sum(context["body"].count("<strong>published</strong>") for _, context, _ in pages) == 1

    def leads_to(name, link):
        """The page that a relative address on another page means."""
        targets = {app.builder.get_relative_uri(name, other): other for other in where.values()}
        return targets[link] if link else name

    for name, context, _ in pages:
        for number, link, target in re.findall(r'<details id="text-v(\d+)">(?:(?!</li>).)*?<dt>Replaces</dt><dd><a href="([^"#]*)#text-(v\d+)">', context["body"], re.DOTALL):
            assert (target, leads_to(name, link)) == (f"v{int(number) - 1}", where[target])
        near = {rel: leads_to(name, link) for rel, link in re.findall(r'<a class="learn-button" rel="(\w+)" href="([^"]+)">', context["body"])}
        place = [other for other, _, _ in pages].index(name)
        assert near == {rel: pages[other][0] for rel, other in (("prev", place - 1), ("next", place + 1)) if 0 <= other < len(pages)}
    # The page of the text itself: what is not below it is on the page that the link names.
    for row in on_the_page(app)["generations"]:
        link, _, place = row["replaces"]["href"].partition("#")
        target = app.builder.get_relative_uri("learn-ai/topics/topic-owl/index", where[place[len("text-"):]])
        assert link == ("" if place in {f"text-v{number}" for number in range(count, count - SHOWN, -1)} else target)


@pytest.mark.parametrize(("builder", "count"), [("html", SHOWN), ("singlehtml", 200), ("epub", 200)])
def test_no_page_is_made_that_nobody_needs_or_can_open(builder, count):
    app = site(text([version(number) for number in range(1, count + 1)]), builder)
    assert pages_of(app) == []
    assert on_the_page(app)["all_versions"] == ""


def test_the_words_of_a_version_are_no_markup():
    hostile = "<img src=x onerror=alert(1)>"
    rows = [version(number, contributors=[hostile], body=f"{hostile} {number}", provenance={**AI, "model": hostile}) for number in range(1, 9)]
    ((_, context, _),) = pages_of(site({**text(rows), "title": hostile}))
    assert "<img" not in context["body"]
    assert context["body"].count("&lt;img src=x onerror=alert(1)&gt; 8") == 1


def test_a_title_is_no_markup():
    part = {**text([version(number) for number in range(1, SHOWN + 2)]), "title": "Is a < b?"}
    ((_, context, _),) = pages_of(site(part, title='Owl <img src=x> & "co"'))
    owl = "Owl &lt;img src=x&gt; &amp; &quot;co&quot;"
    # The theme prints both as they are, the head of the page and the way back to the topic.
    assert context["title"] == f"All versions of Is a &lt; b? · {owl}"
    assert [parent["title"] for parent in context["parents"]] == [owl]
    assert "<img" not in context["body"]
    assert re.search(r"<h1>(.*?)</h1>", context["body"])[1] == "All versions of Is a &lt; b?"


def test_a_page_gets_a_record_without_its_history():
    rows = [version(1), version(2, recipe={"depth": "deep"}), version(3)]
    record = _site.record("topic", "Owl", sections=[text(rows, shown="v2"), {"id": "simple", "title": "Simple", "body": "Hoo.", "citations": [], "links": []}])
    before = json.dumps(record)
    summary, simple = published_only(record)["sections"]
    assert "generations" not in summary
    assert {key: summary[key] for key in ("body", "active_generation_id", "created_at", "provenance", "recipe")} == {
        "body": "Text 2.", "active_generation_id": "v2", "created_at": rows[1]["created_at"], "provenance": AI, "recipe": {"depth": "deep"}}
    assert byline(summary) == byline(rows[1])
    assert simple == record["sections"][1]
    assert json.dumps(record) == before


def test_only_published_texts_count_for_the_size_of_a_site(monkeypatch):
    long = "word " * 200

    def catalog(records, versions):
        subjects = [{**_site.record("topic", f"Owl{number}"), "sections": [text([version(row, body=f"{long}{row}") for row in range(versions)])]} for number in range(records)]
        return {"contract": _schema.CATALOG_CONTRACT, "revision": "r", "subjects": subjects}

    monkeypatch.setattr(_schema, "MAX_BYTES", 6000)
    assert len(validate_catalog(catalog(1, 100))["subjects"][0]["sections"][0]["generations"]) == 100
    with pytest.raises(LearnValidationError, match=r"all records with their published texts have [\d,]+ bytes, and 6,000 are possible"):
        validate_catalog(catalog(8, 1))


def test_a_text_can_be_published_again_and_again(tmp_path, monkeypatch):
    record = _site.record("topic", "Owl", sections=[text([version(number) for number in range(1, 41)])])
    root = tmp_path.resolve() / "learn-ai"
    for name, raw in canonical_record_json_files(record, ()).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(raw)
    tree = load_content_tree(root)
    # The pages do not get the forty versions, and the planner does.
    assert [len(rows) for rows in tree.versions["topic-owl"].values()] == [40]
    assert '"generations"' not in json.dumps(tree.published)
    assert tree.published["revision"] == tree.catalog["revision"]
    request = {"contract": REQUEST_CONTRACT, "action": "publish", "base_revision": tree.catalog["revision"], "subject_id": "topic-owl", "section_id": "summary",
               "section_title": "Summary", "draft": {"contract": SECTION_DRAFT_CONTRACT, "title": "Summary", "body": "One more.", "generated_at": "2026-12-25T08:00:00Z"}}
    ((name, raw),) = plan_publication_request(root, request)["files"].items()
    made = json.loads(raw)["section"]
    assert name.endswith("/summary.json")
    assert [row["body"] for row in made["generations"]][-2:] == ["Text 40.", "One more."]
    assert (len(made["generations"]), made["active_generation_id"]) == (41, made["generations"][-1]["id"])
    # The size of a file is the only limit, and whoever publishes reads which file is full.
    monkeypatch.setattr(_materialize, "MAX_JSON_BYTES", len(raw) - 1)
    with pytest.raises(LearnValidationError, match=rf"summary\.json has {len(raw):,} bytes, and {len(raw) - 1:,} are possible"):
        plan_publication_request(root, request)
