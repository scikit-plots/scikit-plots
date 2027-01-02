"""The table of the forms (``_form.py``), and what the real templates draw from each row.

One more kind is one more row, so every rule here holds for each row that is there.
What the scripts do with a form is tested in ``test_create_form_js.py``.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import pytest

from .. import _form
from .._form import GROUPS, KINDS, LENSES, SECTION, WISHES, form_kind, lenses, section_form

jinja2 = pytest.importorskip("jinja2")
HERE = Path(__file__).resolve().parents[1]
STATIC = HERE / "_static"
TOPICS = [{"id": "topic-a", "title": "Apples", "summary": "Red and green."}, {"id": "topic-b", "title": "Bees", "summary": ""}]
SOURCES = [{"id": "source-c", "title": "A Book", "summary": "On paper."}]
VOID = {"input", "br", "img", "hr"}


class Drawn(HTMLParser):
    """A page as a list of its elements: the tag, the attributes, the words in it, and what is around it."""

    def __init__(self, html):
        super().__init__()
        self.all, self.open = [], []
        self.feed(html)
        self.close()
        assert self.open == [], "an element has no end"

    def handle_starttag(self, tag, attrs):
        node = SimpleNamespace(tag=tag, at=dict(attrs), words="", around=tuple(self.open))
        self.all.append(node)
        if tag not in VOID:
            self.open.append(node)

    def handle_endtag(self, tag):
        assert self.open and self.open[-1].tag == tag, f"</{tag}> ends <{self.open[-1].tag if self.open else ''}>"
        self.open.pop()

    def handle_data(self, data):
        if not self.open or self.open[-1].tag not in ("script", "style"):
            for node in self.open:
                node.words += data

    def having(self, mark, value=None):
        return [node for node in self.all if mark in node.at and value in (None, node.at[mark])]


def template(name, **given):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HERE / "_templates")), autoescape=False)  # noqa: S701 - as Sphinx does
    return env.get_template(f"learn/{name}.html").render(**{"learn_explore": {"records": "_static/learn-records.js", "new": {}}, **given})


def links():
    """What ``_form_kinds`` of ``_pages.py`` gives on a site that has a page for every kind."""
    return [{"name": words["name"], "kinds": [{"key": kind, "name": row["name"], "href": f"../{row['page']}.html"} for kind, row in KINDS.items() if row["group"] == group]}
            for group, words in GROUPS.items()]


def drawn(kind, **given):
    """The whole page of one kind, as the directive writes it."""
    form = form_kind(kind)
    return template("record-generation" if form["group"] == "entry" else "media-generation",
                    **{"form": form, "form_kinds": links(), "topics": TOPICS, "sources": SOURCES, "payload": "{}", "site_id": "site", "revision": "r1", "runtime": "endpoint", **given})


def one_line(text):
    return " ".join(text.split())


# --- the table ------------------------------------------------------------------


def test_the_kinds_stand_in_one_order_everywhere():
    """The maintainer chose it: the page itself first, then what is not known, then what it rests on, then the tools."""
    assert [kind for kind, row in KINDS.items() if row["group"] == "entry"] == ["topic", "problem", "source", "topic-prompt", "skill"]
    assert [kind for kind, row in KINDS.items() if row["group"] == "media"] == ["whiteboard", "video", "audio", "document"]
    assert list(KINDS) == ["topic", "problem", "source", "topic-prompt", "skill", "whiteboard", "video", "audio", "document"]
    assert list(GROUPS) == ["entry", "media"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_row_says_all_that_a_form_needs(kind):
    form = form_kind(kind)
    assert re.fullmatch(r"[a-z-]+/new", form["page"])
    for key in ("name", "send", "ask", "promise", "group_name", "made_many", "feature"):
        assert form[key] and form[key] == one_line(form[key]), key
    assert form["send"].startswith("Generate ")
    assert all(isinstance(form[key], int) and form[key] >= 4000 for key in ("wish_most", "text_most"))
    assert form["address"].endswith(".")
    assert {"title_field", "needs_model", "standard", "choices", "ticks", "wishes", "lenses"} <= set(form)
    # The order of the attributes in one row is not the order of another row, but each has the same ones.
    assert set(form) == set(form_kind("topic"))


@pytest.mark.parametrize("form", [*map(form_kind, KINDS), section_form()], ids=lambda form: form["key"])
def test_a_choice_always_has_a_value_and_every_value_a_name(form):
    keys = [choice["key"] for choice in form["choices"]] + [tick["key"] for tick in form["ticks"]]
    assert len(keys) == len(set(keys))
    for choice in form["choices"]:
        values, names = zip(*choice["values"])
        assert len(values) == len(set(values)) > 1 and len(names) == len(set(names)), choice["key"]
        assert choice["first"] in values and all(names) and choice["name"], choice["key"]
    for tick in form["ticks"]:
        # The line of the settings says it in words when it is changed, in both directions.
        assert isinstance(tick["on"], bool) and tick["name"] and tick["on_words"] and tick["off_words"] and tick["on_words"] != tick["off_words"], tick["key"]
    # One of them is always said in the closed line, so that the line is never empty.
    assert any(choice["named"] for choice in form["choices"])


def test_the_readers_are_the_same_for_every_form_and_one_task_is_for_entries_alone():
    everybody, section, entry = ({row["key"]: [key for key, _ in row["values"]] for row in lenses(group)} for group in ("media", "section", "entry"))
    assert entry == {**everybody, "skill": [*everybody["skill"], "structure"]}
    assert section == everybody
    assert [group["key"] for group in LENSES if not group["more"]] == ["audience", "purpose"]
    # A medium can do without a task and without a role. The request of a text always names one.
    assert {group: [row["without"] for row in lenses(group)] for group in ("entry", "section", "media")} == {"entry": [""] * 4, "section": [""] * 4, "media": ["", "", "no task", "no role"]}


def test_a_ready_sentence_is_a_sentence_and_none_is_part_of_another():
    """A press adds it and the next press takes it away again, so each has to be found in the text."""
    names, sentences = zip(*WISHES)
    assert all(text.endswith(".") and text == one_line(text) for text in sentences)
    assert len(set(names)) == len(names)
    assert not [(one, other) for one in sentences for other in sentences if one != other and one in other]


@pytest.mark.parametrize("kind", ["", "video ", "Video", "gone", None])
def test_there_is_no_form_for_a_kind_that_is_not_in_the_table(kind):
    with pytest.raises(ValueError, match="there is no form for"):
        form_kind(kind)


def test_a_form_that_is_changed_does_not_change_the_table():
    form = form_kind("video")
    form["send"] = "x"
    form["lenses"][0]["values"].clear()
    section_form()["ask"] = "x"
    assert form_kind("video")["send"] == "Generate video"
    assert len(form_kind("video")["lenses"][0]["values"]) == 9
    assert SECTION["ask"] != "x"


# --- the forms ------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_every_form_has_the_same_parts_in_the_same_order(kind):
    html, form = drawn(kind), form_kind(kind)
    page = Drawn(html)
    lines = [node.at["data-form-line"] for node in page.having("data-form-line")]
    assert lines == ["kinds", "model", "about", "whom", "settings"]
    order = ['data-form-line="kinds"', 'data-form-line="model"', "data-form-left ", *(["data-form-title"] if form["group"] == "entry" else []), "data-generation-context-picker", 'data-form-line="about"', "data-form-wish dir",
             'data-form-line="whom"', 'data-form-line="settings"', "data-generation-status-message", "data-generation-submit", "data-generation-copy-request", "data-studio-status-line",
             "data-form-kept", "data-record-result " if form["group"] == "entry" else "data-media-result", "data-generation-library-grid"]
    assert [html.count(mark) for mark in order] == [1] * len(order)
    assert sorted(order, key=html.index) == order
    # A source is its address and its text, so they stand in the open. For everything else they are two of the tabs.
    own = [any(outer.at.get("data-form-line") == "about" for outer in page.having(mark)[0].around) for mark in ("data-generation-context-url", "data-generation-context-prompt")]
    assert own == [kind != "source"] * 2


def test_the_form_of_a_section_has_the_same_order():
    html = template("section-desk", form=section_form())
    order = ['data-form-line="model"', 'data-form-line="about"', "data-form-wish dir", 'data-form-line="whom"', 'data-form-line="settings"', "data-section-ai-run"]
    assert [html.count(mark) for mark in order] == [1] * len(order)
    assert sorted(order, key=html.index) == order


@pytest.mark.parametrize("kind", KINDS)
def test_one_button_sends_and_nothing_stops_a_press(kind):
    """A press on an empty form says what is missing. A gray button says nothing."""
    page, form = Drawn(drawn(kind)), form_kind(kind)
    (whole,) = page.having("data-create-form")
    inside = [node for node in page.all if whole in node.around]
    assert (whole.tag, whole.at["data-form-kind"], whole.at["data-form-group"]) == ("form", kind, form["group"])
    assert "novalidate" in whole.at
    # A press before the scripts are there loads nothing, so the words stay. What comes back after a reload is up to create-form.js.
    assert (whole.at["method"], whole.at["autocomplete"]) == ("dialog", "off")
    buttons = [node for node in inside if node.tag == "button"]
    assert {node.at.get("type") for node in buttons} == {"button", "submit"}
    (main,) = (node for node in buttons if node.at["type"] == "submit")
    assert one_line(main.words) == form["send"]
    assert not [node for node in inside if {"disabled", "required", "autofocus"} & set(node.at)]
    # Beside the main button only the way back; the others stand below, out of the way.
    assert [one_line(node.words) for node in buttons if main.around[-1] in node.around] == ["Undo", form["send"]]
    assert [one_line(node.words) for node in buttons][-2:] == ["Copy request", "Clear"]


@pytest.mark.parametrize("kind", [*KINDS, "section"])
def test_everybody_can_tell_what_a_field_is_and_one_value_is_always_set(kind):
    page = Drawn(template("section-desk", form=section_form()) if kind == "section" else drawn(kind))
    form = section_form() if kind == "section" else form_kind(kind)
    ids = [node.at["id"] for node in page.all if "id" in node.at]
    assert len(ids) == len(set(ids))
    for node in page.all:
        for name in ("aria-controls", "aria-labelledby"):
            assert node.at.get(name, ids[0]) in ids, node.at
        if node.tag in ("input", "textarea", "select", "button", "a", "summary"):
            named = one_line(node.words) or node.at.get("aria-label") or any(outer.tag == "label" and one_line(outer.words) for outer in node.around)
            assert named or node.at.get("data-media-link") is not None, node.at
    # What somebody types in another script begins where it should.
    assert {node.at.get("dir") for node in page.all if node.tag == "textarea" or (node.tag == "input" and node.at.get("type", "text") in ("text", "search"))} == {"auto"}
    for choice in form["choices"]:
        rows = page.having("data-form-setting", choice["key"])
        assert [(node.at["type"], node.at["value"]) for node in rows] == [("radio", value) for value, _ in choice["values"]]
        assert [node.at["value"] for node in rows if "checked" in node.at] == [choice["first"]]
        assert {node.at["name"] for node in rows} == {choice["key"]}
    for tick in form["ticks"]:
        (node,) = page.having("data-form-setting", tick["key"])
        assert (node.at["type"], "checked" in node.at) == ("checkbox", tick["on"])
    for group in form["lenses"]:
        rows = page.having(f"data-form-{group['key']}")
        assert [node.at[f"data-form-{group['key']}"] for node in rows if "checked" in node.at] == [group["values"][0][0]]
        assert [any("data-form-needed" in outer.at for outer in node.around) for node in rows] == [not group["without"]] * len(group["values"])
        assert [any("data-form-named" in outer.at for outer in node.around) for node in rows] == [not group["more"]] * len(group["values"])
        assert [any(outer.at.get("class") == "learn-form-more" for outer in node.around) for node in rows] == [group["more"]] * len(group["values"])


@pytest.mark.parametrize("kind", KINDS)
def test_what_the_site_always_adds_is_shown_in_full(kind):
    page, text = Drawn(drawn(kind)), KINDS[kind]["standard"]
    rows = page.having("data-form-standard")
    assert [node.at["data-form-standard"] for node in rows] == ([text] if text else [])
    if text:
        assert "checked" in rows[0].at
        assert f"“{text}”" in one_line(rows[0].around[-3].words)


@pytest.mark.parametrize("kind", KINDS)
def test_a_form_leads_to_every_other_one(kind):
    page = Drawn(drawn(kind))
    (line,) = page.having("data-form-line", "kinds")
    rows = [node for node in page.all if node.tag == "a" and line in node.around]
    assert [one_line(node.words) for node in rows] == [row["name"] for row in KINDS.values()]
    assert [node.at["href"] for node in rows if "aria-current" in node.at] == [f"../{KINDS[kind]['page']}.html"]
    # A site with this page alone needs no way to another one.
    assert Drawn(drawn(kind, form_kinds=[])).having("data-form-line", "kinds") == []


@pytest.mark.parametrize("kind", KINDS)
def test_a_site_without_a_topic_and_without_a_source_has_a_form_that_works(kind):
    html = drawn(kind, topics=[], sources=[])
    page = Drawn(html)
    assert one_line(" ".join(node.words for node in page.having("data-generation-context-empty"))) == "There are none yet. There are none yet."
    assert not [node for node in page.having("data-generation-context-empty") if "hidden" in node.at]
    assert "The AI gets its title and its summary." not in html


@pytest.mark.parametrize("kind", KINDS)
def test_the_form_speaks_plain_words(kind):
    """The words of the programmers stay in the code. What a reader sees names things that a reader knows."""
    (whole,) = Drawn(drawn(kind)).having("data-create-form")
    said = whole.words + " ".join(str(node.at.get(name, "")) for node in Drawn(drawn(kind)).all if whole.at["data-form-kind"] == kind for name in ("placeholder", "title", "aria-label"))
    inner = r"runtime|authorit\w*|payload|lens\w*|studios?|provenance|handoff|modalit\w*|artifacts?|canonical|metadata|polic\w+|workflow|orchestrat\w*|catalog"
    assert re.findall(rf"\b(?:{inner})\b", said, re.IGNORECASE) == []


SCRIPTS = {"entry": ("create-form.js", "generation-context.js", "record-generation.js"), "media": ("create-form.js", "generation-context.js", "media-generation.js")}


@pytest.mark.parametrize("kind", KINDS)
def test_a_form_has_every_part_that_its_scripts_look_for(kind):
    """A part that is missing is often no error: a script asks with ``?.``, and then something is dead without a word."""
    group, html = KINDS[kind]["group"], drawn(kind)
    looked = set()
    for name in SCRIPTS[group]:
        code = re.sub(r"(?m)^\s*//.*$", "", re.sub(r"/\*.*?\*/", "", (STATIC / name).read_text(encoding="utf-8"), flags=re.DOTALL))
        looked |= set(re.findall(r"\[(data-[a-z-]+)(?:\]|=)", code))
    only = {
        # A field that this kind does not have, and why.
        "data-form-title": kind in ("whiteboard", "video", "audio"),  # it is called after its topic
        "data-form-standard": not KINDS[kind]["standard"],
        "data-generation-context-none": group == "entry",  # an entry can be about nothing without a word, and uses everything
        "data-generation-context-idle": group == "entry",
        "data-context-part": kind != "source",  # only a source is evidence for a part of a record
        "data-context-part-said": kind != "source",
        "data-form-only": group == "entry",  # an entry leaves nothing behind
        "data-studio-generation": False,
        "data-record-metadata-reviewed": kind != "source",
        "data-draft-parts-said": kind not in ("topic", "source", "problem"),  # a prompt or a skill is one text
        "data-form-linked": kind not in ("topic", "problem"),  # only these are linked with what they were made from
        "data-look-further": kind not in ("topic", "source", "problem"),  # a prompt or a skill is found on no search page
        "data-generation-authority-open": kind == "whiteboard", "data-generation-authority-label": kind == "whiteboard",
    }
    assert sorted(mark for mark in looked if mark not in html) == sorted(mark for mark, gone in only.items() if gone and mark in looked)


@pytest.mark.parametrize("kind", [kind for kind, row in KINDS.items() if row["group"] == "media"])
def test_each_setting_of_a_medium_changes_the_request(kind):
    """And the request asks for no setting that the form does not have."""
    code = (STATIC / "media-generation.js").read_text(encoding="utf-8")
    block = re.search(rf"\n    {kind}: \{{\n.*?\n    \}},\n", code, re.DOTALL).group(0)
    form = form_kind(kind)
    offered = {row["key"] for row in (*form["choices"], *form["ticks"])} | ({"document_title"} if form["title_field"] else set())
    assert set(re.findall(r"\bset\.(\w+)", block)) == offered


def test_each_setting_of_an_entry_and_of_a_section_is_read():
    entry, section = ((STATIC / f"{name}-generation.js").read_text(encoding="utf-8") for name in ("record", "section"))
    for kind in ("problem", "source", "topic", "topic-prompt", "skill"):
        assert {row["key"] for row in (*KINDS[kind]["choices"], *KINDS[kind]["ticks"])} == {"depth", "strategy", "surface_evidence_gaps", "include_review_questions"}
    assert "set:{depth,...advanced}" in entry
    assert all(f"a.{name}" in entry for name in ("strategy", "surface_evidence_gaps", "include_review_questions"))
    assert [choice["key"] for choice in SECTION["choices"]] == ["depth"] and "depth" in section


def test_the_page_of_a_kind_that_a_site_does_not_have_is_not_offered():
    pages = pytest.importorskip("_sphinx_ext._sphinx_ai_learn._pages")
    app = SimpleNamespace(config=SimpleNamespace(ai_learn_content_root="learn-ai"), env=SimpleNamespace(found_docs={"learn-ai/topics/new", "learn-ai/videos/new"}),
                          builder=SimpleNamespace(get_relative_uri=lambda start, target: f"../../{target}.html"))
    found = pages._form_kinds(app, "learn-ai/topics/new")
    assert [(group["name"], [(kind["key"], kind["href"]) for kind in group["kinds"]]) for group in found] == [
        ("Entry", [("topic", "../../learn-ai/topics/new.html")]), ("Media", [("video", "../../learn-ai/videos/new.html")])]
    app.env.found_docs = {"learn-ai/videos/new"}
    assert [group["name"] for group in pages._form_kinds(app, "learn-ai/videos/new")] == ["Media"]


def test_the_module_offers_what_it_says():
    assert sorted(name for name in vars(_form) if not name.startswith("_") and name != "annotations") == sorted(_form.__all__)
