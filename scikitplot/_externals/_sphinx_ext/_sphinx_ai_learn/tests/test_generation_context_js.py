"""
``generation-context.js``: what a form is about, and whether that is enough.

The tabs Topic, Source, Web address and Your text of every form show one of:

- ``required``: needed on its own and empty (the address and the text of a source);
- ``invalid``: a URL that is not a public HTTPS address;
- ``needed``: one of a group is needed and none is filled (a topic, a source or
  a text for a new topic, open problem, skill or topic prompt, where the wish of
  the reader also counts);
- ``ready``: filled in and valid;
- ``optional``: nothing to show.

A medium (audio, document, whiteboard, video) is about one thing, the one that was
chosen or typed last, or about nothing but the wish of the reader.

Notes
-----
**Developer.** ``readiness`` is a pure function exported as
``AI_LEARN_CONTEXT_API.readiness``; Node calls it with each case. What a reader does
with the tabs is played on ``_page.js`` with the real template. The URL rule is the
shared ``AI_LEARN_GENERATION_UI.cleanPublicReferenceUrl``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from .._form import KINDS, form_kind

jinja2 = pytest.importorskip("jinja2")
NODE = shutil.which("node")
STATIC = Path(__file__).resolve().parents[1] / "_static"
TEMPLATES = Path(__file__).resolve().parents[1] / "_templates"
pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node.js")

HARNESS = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const [uiPath, contextPath, raw] = process.argv.slice(1);
const doc = {querySelectorAll: () => [], querySelector: () => null, addEventListener() {}};
const win = {document: doc, addEventListener() {}, location: {href: 'https://learn.test/', origin: 'https://learn.test'}};
win.window = win;
const ctx = vm.createContext(Object.assign(win, {console, URL, CustomEvent: class {}}));
for (const file of [uiPath, contextPath]) vm.runInContext(fs.readFileSync(file, 'utf8'), ctx, {filename: file});
const {cases, urls} = JSON.parse(raw);
const readiness = ctx.window.AI_LEARN_CONTEXT_API.readiness;
const clean = ctx.window.AI_LEARN_GENERATION_UI.cleanPublicReferenceUrl;
process.stdout.write(JSON.stringify({
  results: cases.map(c => readiness(c)),
  urls: urls.map(u => clean(u)),
}));
"""


def _run(cases, urls=()):
    out = subprocess.run(
        [NODE, "-e", HARNESS, str(STATIC / "generation-ui.js"),
         str(STATIC / "generation-context.js"), json.dumps({"cases": cases, "urls": list(urls)})],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
    )
    return json.loads(out.stdout)


def _counts(**kw):
    return {"topic": 0, "source": 0, "url": 0, "prompt": 0, **kw}


SOURCE = {"policy": "composable", "active": "url", "required": ["url", "prompt"]}
RECORD = {"policy": "composable", "active": "topic", "oneOf": ["topic", "source", "prompt"]}


@pytest.mark.parametrize(
    ("case", "states", "ready"),
    [
        pytest.param(
            {**SOURCE, "counts": _counts()},
            {"topic": "optional", "source": "optional", "url": "required", "prompt": "required"},
            False, id="source-empty",
        ),
        pytest.param(
            {**SOURCE, "counts": _counts(url=1), "urlValid": True},
            {"topic": "optional", "source": "optional", "url": "ready", "prompt": "required"},
            False, id="source-url-only",
        ),
        pytest.param(
            {**SOURCE, "counts": _counts(url=1, prompt=1), "urlValid": False},
            {"topic": "optional", "source": "optional", "url": "invalid", "prompt": "ready"},
            False, id="source-invalid-url",
        ),
        pytest.param(
            {**SOURCE, "counts": _counts(url=1, prompt=1, topic=2), "urlValid": True},
            {"topic": "ready", "source": "optional", "url": "ready", "prompt": "ready"},
            True, id="source-ready",
        ),
        pytest.param(
            {**RECORD, "counts": _counts()},
            {"topic": "needed", "source": "needed", "url": "optional", "prompt": "needed"},
            False, id="record-empty",
        ),
        pytest.param(
            {**RECORD, "counts": _counts(source=1)},
            {"topic": "optional", "source": "ready", "url": "optional", "prompt": "optional"},
            True, id="record-one-source",
        ),
        pytest.param(
            {**RECORD, "counts": _counts(), "alsoFilled": True},
            {"topic": "optional", "source": "optional", "url": "optional", "prompt": "optional"},
            True, id="record-brief-only",
        ),
        pytest.param(
            {**RECORD, "counts": _counts(url=1), "urlValid": True},
            {"topic": "needed", "source": "needed", "url": "ready", "prompt": "needed"},
            False, id="record-url-alone-is-not-content",
        ),
        pytest.param(
            {**RECORD, "counts": _counts(prompt=1, url=1), "urlValid": False},
            {"topic": "optional", "source": "optional", "url": "invalid", "prompt": "ready"},
            False, id="record-optional-url-invalid",
        ),
        pytest.param(
            {"policy": "composable", "active": "url", "oneOf": ["url", "prompt"],
             "counts": _counts(url=1), "urlValid": False},
            {"topic": "optional", "source": "optional", "url": "invalid", "prompt": "needed"},
            False, id="an-invalid-url-does-not-satisfy-a-group",
        ),
        pytest.param(
            {"policy": "exclusive", "active": "prompt", "counts": _counts(topic=1)},
            {"topic": "optional", "source": "optional", "url": "optional", "prompt": "required"},
            False, id="exclusive-selected-type-empty",
        ),
        pytest.param(
            {"policy": "exclusive", "active": "url", "counts": _counts(url=1), "urlValid": True,
             "required": ["prompt"], "oneOf": ["topic"]},
            {"topic": "optional", "source": "optional", "url": "ready", "prompt": "optional"},
            True, id="exclusive-ignores-composable-rules",
        ),
        pytest.param(
            {"policy": "exclusive", "active": "", "counts": _counts()},
            {"topic": "optional", "source": "optional", "url": "optional", "prompt": "optional"},
            False, id="exclusive-about-nothing",
        ),
        pytest.param(
            {"policy": "exclusive", "active": "", "counts": _counts(), "alsoFilled": True},
            {"topic": "optional", "source": "optional", "url": "optional", "prompt": "optional"},
            True, id="exclusive-only-a-wish",
        ),
    ],
)
def test_each_tab_state_and_overall_readiness(case, states, ready):
    (result,) = _run([case])["results"]
    assert result["states"] == states
    assert result["ready"] is ready
    assert result["missing"] == [k for k, v in states.items() if v in ("required", "invalid")]


def test_unknown_input_is_safe_and_deterministic():
    """Nonsense types and counts change nothing; the same input gives the same answer."""
    case = {"policy": "other", "active": "nope", "counts": {"topic": -3, "evil": 9},
            "required": "url;evil prompt", "oneOf": None}
    first, second = _run([case, case])["results"]
    assert first == second
    assert first == {"states": dict.fromkeys(("topic", "source", "url", "prompt"), "optional"), "ready": False, "missing": [], "groupSatisfied": False}


def test_the_record_studio_accepts_names_starting_fc_or_fd():
    """Its own copy refused fdic.gov and fcc.gov as if they were private IPv6 addresses."""
    urls = _run([], ["https://fdic.gov/a", "https://www.fcc.gov/", "https://[fd00::1]/",
                     "https://user@example.org/", "http://example.org/",
                     "https://example.org:8443/", "https://example.org:443/x"])["urls"]
    assert urls == ["https://fdic.gov/a", "https://www.fcc.gov/", "", "", "", "",
                    "https://example.org/x"]
    record = (STATIC / "record-generation.js").read_text(encoding="utf-8")
    assert "const publicUrl=" not in record
    assert "cleanPublicReferenceUrl" in record


TOPICS = [{"id": f"topic-{name}", "title": title, "summary": f"About {title}."} for name, title in (("a", "Apples"), ("b", "Bees"))]
SOURCES = [{"id": "source-c", "title": "A Book", "summary": ""}]


def act(kind, story):
    """A reader uses the real picker of the form of `kind`; `c` is what the scripts are given."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES)), autoescape=False)  # noqa: S701 - as Sphinx does
    html = f'<form>{env.get_template("learn/generation-context.html").render(form=form_kind(kind), topics=TOPICS, sources=SOURCES)}<textarea data-form-wish></textarea></form>'
    code = ((STATIC.parent / "tests" / "_page.js").read_text(encoding="utf-8") + f"""
const page = new Page({json.dumps(html)}), {{document}} = page, fs = require('node:fs');
const window = {{document, addEventListener() {{}}, location: {{href: 'https://learn.test/', origin: 'https://learn.test'}}}};
window.window = window;
const world = require('node:vm').createContext(Object.assign(window, {{console, URL, URLSearchParams, Event: page.Event, CustomEvent: page.CustomEvent}}));
for (const file of process.argv.slice(2)) require('node:vm').runInContext(fs.readFileSync(file, 'utf8'), world, {{filename: file}});
const c = window.AI_LEARN_CONTEXT_API.get(document), one = selector => document.querySelector(selector), told = [];
one('form').addEventListener('ai-learn-context-change', event => told.push(event.detail.active));
const tab = name => page.press(`[data-generation-context-tab="${{name}}"]`), row = id => page.press(`[data-generation-context-record][value="${{id}}"]`);
const type = (name, value) => {{ const field = one(`[data-generation-context-${{name}}]`); field.value = value; field.dispatchEvent(new page.Event('input', {{bubbles: true}})); }};
const open = () => one('[data-generation-context-tab][aria-selected="true"]').dataset.generationContextTab, state = name => one(`[data-generation-context-tab="${{name}}"]`).dataset.contextState ?? '';
document.querySelectorAll('details').forEach(node => {{ node.open = true; }});
process.stdout.write(JSON.stringify((() => {{ {story} }})()));""")
    done = subprocess.run([NODE, "-", str(STATIC / "generation-ui.js"), str(STATIC / "generation-context.js")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


NOTHING = {"topic_ids": [], "source_ids": [], "url": "", "prompt": ""}


def test_an_address_gives_a_kind_and_a_record():
    """What a page of this site links to is a kind and a record. What is sent, the reader has written."""
    asked = "c.applyQuery(new URLSearchParams('mode=topic&id=topic-b&prompt=A+kite&url=https://example.org/kite'))"
    assert act("topic", f"return [{asked}, c.snapshot()];") == [True, {**NOTHING, "policy": "composable", "active": "topic", "topic_ids": ["topic-b"], "last": {"kind": "topic", "id": "topic-b"}}]
    assert act("video", f"return [{asked}, c.snapshot(), c.chosen(), told];") == [True, {**NOTHING, "policy": "exclusive", "active": "topic", "topic_ids": ["topic-b"], "last": {"kind": "topic", "id": "topic-b"}}, ["Bees"], ["topic"]]


@pytest.mark.parametrize("query", ["mode=topic&id=topic-gone", "mode=topic", "id=", "mode=url&id=topic-a", "mode=prompt&id=x", ""])
def test_an_address_without_a_record_of_this_site_fills_in_nothing(query):
    assert act("audio", f"return [c.applyQuery(new URLSearchParams({json.dumps(query)})), c.chosen(), told];") == [False, [], []]


def test_a_medium_is_about_what_was_chosen_or_typed_last():
    """Looking into another tab chooses nothing. What is marked is what is used, so a text takes the mark from a topic."""
    out = act("video", """
      const said = [c.activeType()], look = () => said.push([c.activeType(), ...c.chosen(), marked()]), marked = () => document.querySelectorAll('[data-generation-context-list] input').filter(node => node.checked).map(node => node.value || 'none').join();
      tab('source'); look(); tab('topic'); row('topic-a'); look(); tab('prompt'); look(); type('prompt', 'My own notes about bees'); look();
      tab('topic'); row('topic-a'); look(); tab('source'); row('source-c'); look(); tab('url'); type('url', 'https://example.org/a'); look(); type('url', ''); look(); return {said, state: c.snapshot()};
    """)
    assert out["said"] == ["", ["", "none"], ["topic", "Apples", "topic-a"], ["topic", "Apples", "topic-a"], ["prompt", "My own notes about bees", "none"],
                           ["topic", "Apples", "topic-a"], ["source", "A Book", "source-c"], ["url", "https://example.org/a", "none"], ["", "none"]]
    # The words stay in their field, and nothing uses them before the reader says so.
    assert out["state"] == {**NOTHING, "policy": "exclusive", "active": "", "prompt": "My own notes about bees"}


def test_words_that_a_medium_does_not_use_are_named_and_one_press_uses_them():
    out = act("video", """
      const idle = name => !one(`[data-generation-context-idle="${name}"]`).hidden, both = () => [idle('url'), idle('prompt'), c.activeType()], said = [both()];
      tab('prompt'); type('prompt', 'My notes'); said.push(both()); tab('topic'); row('topic-b'); said.push(both()); tab('prompt'); page.press('[data-generation-context-idle="prompt"] button'); said.push(both(), c.chosen());
      const keyboard = document.activeElement === one('[data-generation-context-prompt]'); tab('url'); type('url', 'https://example.org/a'); said.push(both()); tab('prompt'); type('prompt', ''); said.push(both()); return {said, keyboard, marked: c.selectedIds('topic'), told: told.length};
    """)
    assert out["said"] == [[False, False, ""], [False, False, "prompt"], [False, True, "topic"], [False, False, "prompt"], ["My notes"], [False, True, "url"],
                           # Words that are not used can go without a change of what it is about.
                           [False, False, "url"]]
    assert (out["keyboard"], out["marked"], out["told"]) == (True, [], 5)


def test_only_what_i_write_below_is_a_choice_and_uses_no_other_words():
    out = act("audio", """
      tab('prompt'); type('prompt', 'My notes'); tab('topic'); row('topic-a'); page.press('[data-generation-context-panel="topic"] [data-generation-context-none] input'); const now = [c.activeType(), c.prompt(), c.readiness().ready];
      const kept = c.snapshot(); type('prompt', ''); c.restore(kept); const back = [c.activeType(), c.prompt()]; tab('source'); const rows = document.querySelectorAll('[data-generation-context-none] input').map(node => node.checked); return {now, back, rows};
    """)
    # It is the same after a reload, and the row is marked in the list that is open.
    assert out == {"now": ["", "My notes", False], "back": ["", "My notes"], "rows": [False, True]}


def test_an_entry_can_be_about_many_things():
    out = act("topic", """
      row('topic-a'); row('topic-b'); tab('source'); row('source-c'); tab('prompt'); type('prompt', 'word '.repeat(40)); return {chosen: c.chosen(), last: c.snapshot().last, open: open(), told};
    """)
    assert out["chosen"][:3] == ["Apples", "Bees", "A Book"]
    assert out["chosen"][3] == ("word " * 12).strip() + "…"  # a long text is named by its beginning
    assert out["last"] == {"kind": "source", "id": "source-c"}
    assert out["open"] == "prompt"
    assert len(out["told"]) == 4  # each change is told, and a look into a tab is none


def test_what_was_kept_comes_back_and_a_medium_takes_one_thing_of_it():
    kept = {"active": "source", "topic_ids": ["topic-a"], "source_ids": ["source-c"], "url": "https://example.org/a", "prompt": "Notes", "last": {"kind": "source", "id": "source-c"}}
    assert act("topic", f"c.restore({json.dumps(kept)}); return c.snapshot();") == {**kept, "policy": "composable"}
    assert act("video", f"c.restore({json.dumps(kept)}); return [c.snapshot(), open()];") == [{**kept, "policy": "exclusive", "topic_ids": []}, "source"]
    # A record that the site does not have any more, and what is no snapshot at all.
    assert act("video", "c.restore({active: 'topic', topic_ids: ['topic-gone']}); return [c.activeType(), c.chosen(), one('[data-generation-context-none] input').checked];") == ["", [], True]
    assert act("video", "row('topic-a'); for (const what of [null, 7, 'x']) c.restore(what); return c.chosen();") == ["Apples"]


def test_a_tab_says_in_words_what_is_missing():
    out = act("source", "const said = () => ['url', 'prompt'].map(name => one(`[data-generation-context-${name}]`).getAttribute('aria-invalid')); type('url', 'http://10.0.0.1/a'); const bad = said(); type('url', 'https://example.org/a'); return [bad, said(), c.readiness().missing];")
    assert out == [["true", None], [None, None], ["prompt"]]
    out = act("topic", "const first = ['topic', 'source', 'url', 'prompt'].map(state); row('topic-a'); return [first, ['topic', 'source'].map(state), one('[data-generation-context-tab-state=\"topic\"]').textContent];")
    assert out == [["needed", "needed", "", "needed"], ["ready", ""], ", Chosen"]


def test_the_list_is_searched_and_the_arrow_keys_change_the_tab():
    out = act("video", """
      type('filter="topic"', 'bee'); const shown = document.querySelectorAll('[data-generation-context-list="topic"] [data-generation-context-row]').filter(node => !node.hidden).map(node => node.textContent.trim().split(/\\s{2,}|\\n/)[0]);
      type('filter="topic"', 'zebra'); const none = !one('[data-generation-context-empty="topic"]').hidden; const press = key => one('[aria-selected="true"]').dispatchEvent(Object.assign(new page.Event('keydown'), {key}));
      press('ArrowRight'); const right = open(); press('ArrowLeft'); press('ArrowLeft'); return {shown, none, right, around: open(), keyboard: document.activeElement.id};
    """.replace("\\\\", "\\"))
    assert "Bees" in out["shown"][0] and len(out["shown"]) == 1
    assert (out["none"], out["right"], out["around"], out["keyboard"]) == (True, "source", "prompt", "learn-form-about-prompt-tab")


@pytest.mark.parametrize("kind", KINDS)
def test_each_form_declares_its_own_rule(kind):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES)), autoescape=False)  # noqa: S701 - as Sphinx does
    html = env.get_template("learn/generation-context.html").render(form=form_kind(kind), topics=TOPICS, sources=SOURCES)
    media = KINDS[kind]["group"] == "media"
    assert (f'data-generation-context-policy="{"exclusive" if media else "composable"}"') in html
    assert ('data-generation-context-required="url prompt"' in html) == (kind == "source") == ("Required</span>" in html)
    assert ('data-generation-context-one-of="topic source prompt"' in html) == (not media and kind != "source") == ('data-generation-context-also="[data-form-wish]"' in html)
    assert html.count("data-generation-context-none") == (2 if media else 0)
    assert html.count('type="radio"') == (5 if media else 0) and html.count('type="checkbox"') == (0 if media else 4 if kind == "source" else 3)
