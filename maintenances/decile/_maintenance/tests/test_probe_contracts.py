"""tools/probe_contracts.py is a maintenance-plane file: reading it must not import the runtime."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "probe_contracts.py"


def test_no_module_scope_runtime_import():
    tree = ast.parse(TOOL.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any(n.startswith("scikitplot") for n in names), ast.dump(node)


def test_help_runs_isolated():
    r = subprocess.run([sys.executable, "-I", str(TOOL), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "--json" in r.stdout
