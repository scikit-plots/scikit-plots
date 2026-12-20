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


def test_no_gate_tries_a_sibling_under_its_bare_name(tmp_path):
    """A gate imports its siblings relatively only, never ``import <sibling>`` first.

    With ``security/`` itself on ``sys.path`` (a shell in that folder, a test
    runner, a stray ``PYTHONPATH``), a flat-first import finds the sibling's
    file and starts running it a second time under its bare name; the import
    then fails inside it and is retried relatively, so its top-level code runs
    twice and any error it raised is replaced by the retry's.
    """
    import json
    import subprocess
    import sys

    from ... import _paths
    from ...._hf_spaces_proxy import security as mod

    folder = Path(mod.__file__).resolve().parent
    proxy = folder.parent
    bootstrap = _paths.RELEASE_BOOTSTRAP  # skips outside a checkout
    code = (
        "import importlib, importlib.util, json, sys\n"
        f"sys.path.insert(0, {str(folder)!r})\n"
        f"sys.path.insert(0, {str(proxy)!r})\n"
        f"spec = importlib.util.spec_from_file_location('gate', {str(bootstrap)!r})\n"
        "gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)\n"
        "gate.register()\n"
        "stems = sorted(n.split('.', 1)[1] for n in gate.runnable() if n.startswith('security.'))\n"
        "asked = set()\n"
        "class Watch:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name in stems:\n"
        "            asked.add(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Watch())\n"
        "for stem in stems:\n"
        "    importlib.import_module('_hf_spaces_proxy.security.' + stem)\n"
        "print(json.dumps(sorted(asked)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
