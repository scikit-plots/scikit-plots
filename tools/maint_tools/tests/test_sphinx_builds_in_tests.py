# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
A test that builds with Sphinx cleans up after itself, wherever it is.

``Sphinx(...)`` registers roles, directives and nodes in docutils for the whole
process. Without ``docutils_namespace`` the next build warns "already
registered", and a test in another folder that expects no warning fails. The
guard in ``scikitplot/_externals/_sphinx_ext/conftest.py`` sees only its own
folder, and a pull request runs only the submodules it changes, so the leak of
#1301 was first seen on ``main``. This check reads every test file.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FOLDERS = ("scikitplot", "tools", "maintenances", "libs")


def _name(node):
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)


def leaks(source):
    """Return the lines where an application is made outside ``docutils_namespace``."""
    found = []

    def visit(node, inside):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            inside = inside or any(
                isinstance(item.context_expr, ast.Call) and _name(item.context_expr.func) == "docutils_namespace"
                for item in node.items
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            inside = False  # it may be called later, outside the block
        if isinstance(node, ast.Call) and _name(node.func) == "Sphinx" and not inside:
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(ast.parse(source), False)
    return found


def test_no_build_leaks():
    wrong, seen = [], 0
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            if "tests" not in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "Sphinx(" not in text or "class Sphinx(" in text:
                continue
            seen += 1
            wrong += [f"{path.relative_to(ROOT)}:{line}" for line in leaks(text)]
    assert seen >= 3
    assert not wrong, "wrap it in `with sphinx.util.docutils.docutils_namespace():`: " + ", ".join(wrong)


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        ("Sphinx()", [1]),
        ("with docutils_namespace():\n    application.Sphinx().build()", []),
        ("with a.docutils_namespace(), b:\n    Sphinx()", []),
        ("with other():\n    Sphinx()", [2]),
        ("with docutils_namespace():\n    def later():\n        Sphinx()", [3]),
        ("def f(app: Sphinx):\n    isinstance(app, Sphinx)", []),
    ],
)
def test_what_counts(source, lines):
    assert leaks(source) == lines
