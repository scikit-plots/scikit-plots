"""
Every expandable AI Learn section shows that it expands.

A ``<summary>`` normally shows the browser's disclosure triangle. A summary
laid out with ``display:flex`` or ``grid``, or given ``list-style:none``,
loses it, so the section no longer looks expandable. Such a summary must
draw its own marker (a ``::before`` or ``::after`` with ``content``) and
turn it when the section opens, unless it is an icon button listed in
:data:`ICON_SUMMARIES` with the reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "_static"

#: Summaries that show their own glyph instead of a disclosure marker.
ICON_SUMMARIES = {
    ".learn-generation-library-menu>summary": "a round menu button with its own glyph",
}

_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_SUMMARY = re.compile(r"(?:^|[\s>+~])summary$")


def _rules(text: str) -> list[tuple[str, str]]:
    """``(selector, body)`` per rule, comments removed, ``@media`` bodies included."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    out = []
    for match in _RULE.finditer(text):
        for selector in match.group(1).split(","):
            selector = selector.strip()
            # A rule right after "@media (...) {" carries that prefix.
            selector = selector.rsplit("{", 1)[-1].strip()
            if selector.startswith("@"):
                continue
            out.append((re.sub(r"\s*>\s*", ">", selector), match.group(2)))
    return out


def _hides_marker(body: str) -> bool:
    display = re.search(r"(?:^|;)\s*display\s*:\s*([a-z-]+)", body)
    return bool(display and display.group(1) != "list-item") or bool(
        re.search(r"list-style\s*:\s*none", body)
    )


def _summaries_without_marker(rules):
    return sorted({sel for sel, body in rules if _SUMMARY.search(sel) and _hides_marker(body)})


def _has_marker(rules, selector: str) -> bool:
    return any(
        sel in (f"{selector}::after", f"{selector}::before") and "content" in body
        for sel, body in rules
    )


def _turns_when_open(rules, selector: str) -> bool:
    details, _, _ = selector.rpartition(">summary")
    opened = f"{details}[open]>summary"
    return any(
        sel in (f"{opened}::after", f"{opened}::before") and "transform" in body
        for sel, body in rules
    )


@pytest.mark.parametrize("css", sorted(p.name for p in STATIC.glob("*.css")))
def test_a_summary_without_the_browser_marker_draws_its_own(css):
    rules = _rules((STATIC / css).read_text(encoding="utf-8"))
    missing = [
        sel
        for sel in _summaries_without_marker(rules)
        if sel not in ICON_SUMMARIES
        and not (_has_marker(rules, sel) and _turns_when_open(rules, sel))
    ]
    assert missing == [], f"{css}: summaries that no longer look expandable: {missing}"


def test_the_advanced_options_summary_has_a_chevron():
    """The reported case: ``Advanced ... options`` showed no marker."""
    rules = _rules((STATIC / "topic.css").read_text(encoding="utf-8"))
    selector = ".learn-generation-advanced>summary"
    assert selector in _summaries_without_marker(rules)
    assert _has_marker(rules, selector) and _turns_when_open(rules, selector)


def test_the_check_sees_a_missing_marker():
    """The check itself: a flex summary with no marker is reported."""
    rules = _rules(".a>summary { display:flex; } .b>summary { list-style:none; }")
    assert _summaries_without_marker(rules) == [".a>summary", ".b>summary"]
    assert not _has_marker(rules, ".a>summary")
    marked = _rules(
        ".a>summary { display:flex; } .a>summary::after { content:''; }"
        " .a[open]>summary::after { transform:rotate(45deg); }"
    )
    assert _has_marker(marked, ".a>summary") and _turns_when_open(marked, ".a>summary")


def test_every_listed_icon_summary_still_exists():
    """An entry outlives its rule only by mistake."""
    rules = [r for p in STATIC.glob("*.css") for r in _rules(p.read_text(encoding="utf-8"))]
    present = set(_summaries_without_marker(rules))
    assert set(ICON_SUMMARIES) <= present
