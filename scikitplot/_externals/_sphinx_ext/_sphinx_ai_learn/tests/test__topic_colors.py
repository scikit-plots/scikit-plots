"""The colors of ``topic.css`` reach every part that uses them.

A border whose color is an unknown variable is no border: the buttons above each
list looked like words, because the colors were defined for a list of containers
and theirs was not in it.
"""

from __future__ import annotations

import re
from pathlib import Path

CSS = re.sub(
    r"/\*.*?\*/",
    "",
    (Path(__file__).parents[1] / "_static" / "topic.css").read_text(encoding="utf-8"),
    flags=re.DOTALL,
)
SHARED = ("--learn-line", "--learn-soft", "--learn-accent")


def _rules():
    """Return (selector, declarations) of each innermost rule."""
    return [
        (selector.strip(), body)
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", CSS)
    ]


def _where(name):
    """Return the selectors of the rules that define *name*."""
    return [
        selector
        for selector, body in _rules()
        if re.search(rf"(?<![\w-]){name}\s*:", body)
    ]


def test_the_shared_colors_hold_on_the_whole_page():
    for name in SHARED:
        # On the body too: a theme may name its dark colors there.
        assert _where(name)[0] == ":root,body", name


def test_no_part_defines_the_shared_colors_again():
    # The studios have a darker line for a theme that has no color for it.
    dark = 'html[data-theme="dark"] .learn-generation-shell,\nbody[data-theme="dark"] .learn-generation-shell'
    assert _where("--learn-line")[1:] == [dark]
    assert _where("--learn-soft")[1:] == []
    assert _where("--learn-accent")[1:] == []


def test_every_color_that_is_used_is_defined():
    used = set(re.findall(r"var\((--learn-[\w-]+)", CSS))
    assert used, "the file uses variables"
    assert sorted(name for name in used if not _where(name)) == []


def test_the_badge_of_a_draft_has_a_background_outside_its_section():
    # It stands in the studios too, where the color of the section is unknown.
    rules = "".join(body for selector, body in _rules() if selector == ".learn-section-ai-badge")
    assert "background:color-mix(" in rules
    assert "var(--learn-section-ai-bg,var(--pst-color-background,#fff))" in rules
