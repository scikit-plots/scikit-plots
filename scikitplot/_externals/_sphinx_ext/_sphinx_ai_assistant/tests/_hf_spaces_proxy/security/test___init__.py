# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Contract for :mod:`_hf_spaces_proxy.security.__init__`: a marker with no side effects."""
from __future__ import annotations

import ast
from pathlib import Path


def test_security_package_init_is_a_marker_only():
    from ...._hf_spaces_proxy import security as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    # A docstring and nothing else: importing the package runs no gate.
    assert ast.get_docstring(tree)
    assert len(tree.body) == 1
    assert "gate.py" in ast.get_docstring(tree)
