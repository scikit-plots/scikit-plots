"""Which scripts a page loads (``_scripts.py``), held against the scripts and the templates themselves.

A script that is missing on a page is often no error: most are asked with ``?.``, and then a part of
the page is dead without a word. So the table is not believed here. What a script takes from others,
and which template a script looks for, is read from the files. That a page of a real build names
exactly these scripts is in ``_integration/test_sphinx_build.py``.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("sphinx")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from _sphinx_ext._sphinx_ai_learn import _scripts as S  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
STATIC, TEMPLATES = HERE / "_static", HERE / "_templates" / "learn"
#: Not in the table: it depends on the files of a record (``page_context`` in ``_pages.py``).
ELSEWHERE = {"media-player.js"}

#: A script reads the name of another one and works without it. Each has its reason.
WITHOUT = {
    ("explorer.js", "explore.js"): "only a list asks it, and explorer.html names both; a list of cards does not",
    ("explore.js", "answer.js"): "only the page of a record writes answers, and it names both",
    ("explore.js", "text-generation-ui.js"): "without it the page says itself whether there is a service",
    ("explore.js", "endpoint-runtime.js"): "it would ask the AI proxy; the configuration in the page is enough",
}

#: The mark that a script looks for, and the script. ``None``: the page of a record has it (page.html).
MARKS = {
    "data-topic-search": "explore.js",
    "data-learn-explorer": "explorer.js",
    "data-card-list": "explorer.js",
    "data-user-library": "topic.js",
    "data-whiteboard-gallery": "topic.js",
    "data-prompt-toggle": "topic.js",
    "data-skill-toggle": "topic.js",
    "data-enhanced": "topic.js",
    "data-overview-generation": "overview-generation.js",
    "data-media-generation": "media-generation.js",
    "data-record-generation-form": "record-generation.js",
    "data-generation-context-picker": "generation-context.js",
    "data-studio-status-line": "studio-status.js",
    "data-ai-lens-profile-summary": "lens-selection.js",
    "data-publication-box": "publication-box.js",
}
#: Templates that stand on the page of a record and on no other: page.html, page-data.html and what they hold.
OF_A_RECORD = ("page.html", "page-data.html", "section-end.html", "toc.html")


def code_of(name):
    """Return a script without its comments."""
    text = (STATIC / name).read_text(encoding="utf-8")
    return re.sub(r"(?m)^\s*//.*$", "", re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL))


def names_of(code):
    """Return what a script puts on ``window``, and what else it reads there."""
    made = set(re.findall(r"window\.([A-Z][A-Z_]+)\s*=(?!=)", code))
    made |= set(re.findall(r"defineProperty\(window,\s*'([A-Z_]+)'", code))
    return made, set(re.findall(r"window\.([A-Z][A-Z_]+)", code)) - made


ALL = sorted(path.name for path in STATIC.glob("*.js"))
CODE = {name: names_of(code_of(name)) for name in ALL}
MAKER = {made: name for name in ALL for made in CODE[name][0]}


def with_its_includes(template):
    """Return a template and all that it includes."""
    found, waiting = set(), [template]
    while waiting:
        name = waiting.pop()
        if name not in found:
            found.add(name)
            waiting += re.findall(r'{%-?\s*include\s+"learn/([\w-]+\.html)"', (TEMPLATES / name).read_text(encoding="utf-8"))
    return found


def components():
    """Return the templates that the directives place on a page, each with the one that ends it."""
    found = {}
    for path in HERE.glob("_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("component", "file_component"):
                names = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and str(arg.value).endswith(".html")]
                if names:
                    found[names[0]] = names
    return found


def test_every_script_has_a_line_and_every_line_a_script():
    assert set(S.SCRIPTS) | ELSEWHERE == set(ALL)
    assert {name for part in S.PARTS.values() for name in part} <= set(S.SCRIPTS)
    # Nothing is left that no page loads.
    assert set(S.scripts_of(S.PARTS)) == set(S.SCRIPTS)


@pytest.mark.parametrize("name", sorted(set(ALL) - ELSEWHERE))
def test_a_script_comes_with_all_that_it_reads(name):
    reads = {MAKER[read] for read in CODE[name][1] if read in MAKER}
    allowed = {other for script, other in WITHOUT if script == name}
    assert allowed <= reads, "an exception that no longer holds"
    assert set(S.NEEDS.get(name, ())) == reads - allowed


def test_every_part_of_a_page_has_a_line():
    placed = components()
    assert len(placed) > 20 and set(placed) | {S.LEARN, S.MODELS, S.RECORD, "versions.html"} == set(S.PARTS)


@pytest.mark.parametrize("part", sorted(set(S.PARTS) - {S.LEARN, S.MODELS, S.RECORD, "versions.html"}))
def test_a_part_comes_with_the_scripts_that_look_for_it(part):
    names = [name for name in components()[part] if name not in OF_A_RECORD]
    held = "".join((TEMPLATES / name).read_text(encoding="utf-8") for start in names for name in with_its_includes(start))
    wanted = {script for mark, script in MARKS.items() if re.search(rf"\s{mark}\b(?!-)", held)}
    assert wanted <= set(S.scripts_of([part]))


def test_the_page_of_a_record_comes_with_the_scripts_that_look_for_it():
    held = "".join((TEMPLATES / name).read_text(encoding="utf-8") for start in OF_A_RECORD for name in with_its_includes(start))
    wanted = {script for mark, script in MARKS.items() if re.search(rf"\s{mark}\b(?!-)", held)}
    wanted |= {name for name in S.SCRIPTS if "[data-learn-page]" in code_of(name)} - {"overview-generation.js"}
    assert {"explore.js", "section-generation.js", "publication-box.js", "lens-selection.js", "rating.js", "answer.js"} <= wanted
    assert wanted <= set(S.scripts_of([S.RECORD]))


def test_the_marks_are_what_the_scripts_look_for():
    for mark, script in MARKS.items():
        assert mark in code_of(script), (mark, script)


def test_a_script_runs_after_those_that_it_reads_at_its_start():
    # text.js before the first script that shows a text, topic.js before answer.js, and so on.
    for first, then in [("text.js", "ai-learn.js"), ("explore.js", "explorer.js"), ("topic.js", "answer.js"), ("text-generation-ui.js", "answer.js"),
                        ("draft-store.js", "answer.js"), ("answer.js", "questions.js"), ("generation-ui.js", "studio-status.js"),
                        ("endpoint-runtime.js", "generation-ui.js"), ("generation-context.js", "media-generation.js"),
                        ("studio-status.js", "media-generation.js"), ("evidence-review.js", "section-generation.js"),
                        ("publication-box.js", "section-generation.js"), ("generation-context.js", "record-generation.js")]:
        assert S.SCRIPTS[first] < S.SCRIPTS[then], (first, then)
    assert list(S.SCRIPTS.values()) == sorted(S.SCRIPTS.values()), "the table is not in the order of the page"


def test_only_what_writes_with_ai_or_shows_the_models_asks_the_proxy():
    asks = {part for part in S.PARTS if S.RUNTIME in S.scripts_of([part])}
    assert asks == {S.RECORD, S.MODELS, "overview.html", "media-actions.html", "media-generation.html", "record-generation.html"}


def test_an_unknown_part_stops_the_build():
    with pytest.raises(KeyError):
        S.scripts_of(["new-part.html"])
