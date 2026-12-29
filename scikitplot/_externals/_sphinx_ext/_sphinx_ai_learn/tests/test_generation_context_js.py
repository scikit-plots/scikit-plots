"""
``generation-context.js``: each context tab shows whether it is ready.

The Topic / Source / URL / Prompt tabs of every AI Learn studio show one of:

- ``required``: needed on its own and empty (a Source's URL and notes);
- ``invalid``: a URL that is not a public HTTPS address;
- ``needed``: one of a group is needed and none is filled (Topic, Source or
  Prompt on a new Topic, Open Problem, Skill or Topic Prompt, where a brief
  also counts);
- ``ready``: filled in and valid;
- ``optional``: nothing to show.

With the exclusive policy (audio, document, whiteboard, video) the selected
type is required and the others are optional.

Notes
-----
**Developer.** ``readiness`` is a pure function exported as
``AI_LEARN_CONTEXT_API.readiness``; Node runs the shipped scripts in a
``vm`` context with a stub ``window`` and ``document`` and calls it with
each case. The URL rule is the shared
``AI_LEARN_GENERATION_UI.cleanPublicReferenceUrl``, which the record studio
now uses too.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
STATIC = Path(__file__).resolve().parents[1] / "_static"
TEMPLATES = Path(__file__).resolve().parents[1] / "_templates" / "learn"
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
    assert first["states"]["topic"] == "required"  # exclusive, default type topic
    assert set(first["states"]) == {"topic", "source", "url", "prompt"}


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



def test_an_address_gives_a_kind_and_a_record():
    """What a page of this site links to is a kind and a record. What is sent, the reader has written."""
    rows = "".join(f'<input type="checkbox" value="topic-{name}" data-generation-context-record data-context-kind="topic">' for name in "ab")
    html = ('<form><div data-generation-context-picker data-generation-context-policy="composable">'
            f'{rows}<input data-generation-context-url><textarea data-generation-context-prompt></textarea></div></form>')
    code = ((STATIC.parent / "tests" / "_page.js").read_text(encoding="utf-8") + f"""
const page = new Page({json.dumps(html)}), {{document}} = page, fs = require('node:fs');
const window = {{document, addEventListener() {{}}, location: {{href: 'https://learn.test/', origin: 'https://learn.test'}}}};
window.window = window;
const world = require('node:vm').createContext(Object.assign(window, {{console, URL, URLSearchParams, CustomEvent: page.Event}}));
for (const file of process.argv.slice(2)) require('node:vm').runInContext(fs.readFileSync(file, 'utf8'), world, {{filename: file}});
const chooser = window.AI_LEARN_CONTEXT_API.get(document);
chooser.applyQuery(new URLSearchParams('mode=topic&id=topic-b&prompt=A+kite&url=https://example.org/kite'));
process.stdout.write(JSON.stringify(chooser.snapshot()));""")
    done = subprocess.run([NODE, "-", str(STATIC / "generation-ui.js"), str(STATIC / "generation-context.js")],
                          input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"policy": "composable", "active": "topic", "topic_ids": ["topic-b"], "source_ids": [], "url": "", "prompt": ""}


def test_the_templates_declare_the_rules():
    context = (TEMPLATES / "generation-context.html").read_text(encoding="utf-8")
    assert 'data-generation-context-required="{{ context_required|join(\' \') }}"' in context
    assert "data-generation-context-one-of" in context and "data-generation-context-also" in context
    assert 'data-generation-context-tab-state="{{ key }}"' in context
    assert "generation-context-url-required" not in context
    record = (TEMPLATES / "record-generation.html").read_text(encoding="utf-8")
    assert "{% set context_one_of = 'topic source prompt' %}" in record
    assert "{% set context_also = '[data-record-brief]' %}" in record
