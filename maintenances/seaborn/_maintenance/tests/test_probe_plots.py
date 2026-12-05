"""Build-free tests for ``tools/probe_plots.py``."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "probe_plots.py"
_spec = importlib.util.spec_from_file_location("seaborn_probe_plots", TOOL)
probe = importlib.util.module_from_spec(_spec)
assert _spec.loader
_spec.loader.exec_module(probe)


def test_no_package_import_at_module_scope():
    tree = ast.parse(TOOL.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            assert not any(n.startswith(("scikitplot", "matplotlib", "sklearn")) for n in names)


def test_probe_records_value_or_error():
    assert probe._probe(lambda: 3) == {"ok": True, "value": 3}
    rec = probe._probe(lambda: 1 / 0)
    assert rec["ok"] is False and rec["error"].startswith("ZeroDivisionError")


def test_summarise_formats_each_probe():
    rec = {
        "n_rows": 2,
        "modelplot": {"ok": True, "value": {"n_bars": 1}},
        "wrapped_plot": {"ok": True, "value": {"aucplot": {"ok": True}, "evalplot": {"ok": False, "error": "E"}}},
        "decile_table": {"ok": False, "error": "ValueError: x"},
    }
    lines = probe.summarise(rec)
    assert lines[0] == "n_rows: 2"
    assert "decile_table: ERROR ValueError: x" in lines
    assert 'modelplot: {"n_bars": 1}' in lines
    assert "wrapped_plot: aucplot=ok, evalplot=E" in lines


def test_compare_lists_changes():
    a = {"x": 1, "y": 2, "gone": 0}
    b = {"x": 1, "y": 3, "new": 0}
    assert probe.compare(a, b) == ["removed: gone", "added: new", "changed: y"]


def test_main_compare_exit_status(tmp_path):
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    p1.write_text(json.dumps({"x": 1}))
    p2.write_text(json.dumps({"x": 1}))
    assert probe.main(["--compare", str(p1), str(p2)]) == 0
    p2.write_text(json.dumps({"x": 2}))
    assert probe.main(["--compare", str(p1), str(p2)]) == 1
