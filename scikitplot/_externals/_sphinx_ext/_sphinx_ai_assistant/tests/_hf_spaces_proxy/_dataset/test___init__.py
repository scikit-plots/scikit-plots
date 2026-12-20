# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Contract for :mod:`_hf_spaces_proxy._dataset.__init__`: a marker, no side effects."""
from __future__ import annotations

import ast
from pathlib import Path


def test_package_init_is_a_documented_marker_only():
    from ...._hf_spaces_proxy import _dataset as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    # A docstring and nothing else: importing the package runs no export.
    doc = ast.get_docstring(tree)
    assert doc and "python -m _dataset.deduplicate" in doc
    assert len(tree.body) == 1


def test_the_tool_lives_in_the_package():
    from ...._hf_spaces_proxy import _dataset as mod

    assert (Path(mod.__file__).parent / "deduplicate.py").is_file()
