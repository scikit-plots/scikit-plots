# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Contract for :mod:`_hf_spaces_proxy._space.__init__`: a marker, no side effects."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest


def test_package_init_is_a_documented_marker_only():
    from ...._hf_spaces_proxy import _space as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    # A docstring and nothing else: importing the package starts no server.
    assert ast.get_docstring(tree)
    assert len(tree.body) == 1


@pytest.mark.parametrize("name", ["_server", "_utils", "_providers", "_page_feedback"])
def test_every_runtime_part_lives_in_the_package(name):
    from ...._hf_spaces_proxy import _space as mod

    root = Path(mod.__file__).parent
    assert (root / f"{name}.py").is_file() or (root / name / "__init__.py").is_file()
