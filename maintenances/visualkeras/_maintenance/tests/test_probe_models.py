"""Tests of tools/probe_models.py that need neither a build nor Keras."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "probe_models.py"


def _load():
    spec = importlib.util.spec_from_file_location("probe_models_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_import_does_not_import_scikitplot_or_keras():
    before = set(sys.modules)
    _load()
    added = set(sys.modules) - before
    assert not {m for m in added if m.split(".")[0] in {"scikitplot", "keras", "tensorflow"}}


def test_parses_on_the_python_floor():
    ast.parse(TOOL.read_text(encoding="utf-8"), feature_version=(3, 8))


def test_list_names_every_case_and_view():
    done = subprocess.run([sys.executable, "-B", str(TOOL), "--list"], capture_output=True, text=True, check=False)
    assert done.returncode == 0
    module = _load()
    for name in [*module.CASES, *module.VIEWS]:
        assert name in done.stderr


def test_a_root_without_visualkeras_is_a_usage_error(tmp_path):
    done = subprocess.run([sys.executable, "-B", str(TOOL), "--root", str(tmp_path)], capture_output=True, text=True, check=False)
    assert done.returncode == 2
    assert "--root must hold the scikitplot.visualkeras package" in done.stderr


def test_every_view_setting_names_a_public_view():
    module = _load()
    assert {view for view, _ in module.VIEWS.values()} <= {"graph_view", "layered_view", "functional_view", "lenet_view"}
