"""The styles of the documentation site leave the theme's own controls working."""

import re
from pathlib import Path

import pytest

SCSS = Path(__file__).resolve().parents[3] / "docs" / "source" / "scss"


def _own_declarations(text, selector):
    """Return the declarations directly in the blocks of a selector, not in nested ones."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    out = []
    for match in re.finditer(rf"(?m)^{re.escape(selector)}\s*\{{", text):
        depth, piece = 1, ""
        for char in text[match.end():]:
            if char == "{":
                # What stands before a brace is a nested selector, no declaration.
                depth, piece = depth + 1, "" if depth == 1 else piece
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            elif depth == 1:
                if char == ";":
                    out.append(piece.strip())
                    piece = ""
                else:
                    piece += char
    return out


@pytest.mark.parametrize("path", sorted(SCSS.glob("*.scss")), ids=lambda path: path.name)
def test_the_sidebar_can_collapse(path):
    """
    "Collapse Sidebar" works only while the theme decides the width.

    It sets ``--pst-sidebar-primary-width`` to 4rem. A ``width`` or
    ``min-width`` of the site wins over it: the entries disappear and an empty
    column of full size stays (seen on 2026-12-22).
    """
    names = [row.split(":")[0].strip() for row in
             _own_declarations(path.read_text(encoding="utf-8"), ".bd-sidebar-primary")]
    assert not {"width", "min-width", "flex-basis"} & set(names)


def test_the_reader_of_declarations_sees_only_its_own_block():
    """The check above would be empty if nested blocks hid or added names."""
    text = ".a {\n /* width: 1px; */ width: 2px;\n b { min-width: 3px; }\n &:not(.c) { --w: 1; }\n color: red;\n}\n"
    assert _own_declarations(text, ".a") == ["width: 2px", "color: red"]
