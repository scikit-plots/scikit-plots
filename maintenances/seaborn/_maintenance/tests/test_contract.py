"""Build-free tests for ``tools/check_contract.py`` (seaborn).

The live tree must pass; each mutation reintroduces one fixed defect on a
disposable copy and must be reported. Copies hold only what the checker reads.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]
TOOL = HERE.parents[1] / "tools" / "check_contract.py"
spec = importlib.util.spec_from_file_location("seaborn_contract_tests", TOOL)
c = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(c)

RT = "scikitplot/seaborn"
SKILL = "plugins/scikitplot-dev/skills/scikitplot-seaborn-dev"


def clone(tmp_path):
    """Copy the runtime, records and dev skill into a disposable repo."""
    dst = tmp_path / "repo"
    ignore = shutil.ignore_patterns(".pytest_cache", "__pycache__")
    for rel in (RT, "maintenances/seaborn", SKILL):
        shutil.copytree(REPO / rel, dst / rel, ignore=ignore)
    return dst


def edit(root, rel, old, new):
    """Replace *old* with *new* once in a copied file; fail loudly if absent."""
    p = root / rel
    s = p.read_text(encoding="utf-8")
    assert old in s, (rel, old)
    p.write_text(s.replace(old, new, 1), encoding="utf-8")


def runtime_errs(root):
    return c.run_checks(root)[4]


def maint_errs(root):
    return c.run_checks(root)[3]


# -- live tree ---------------------------------------------------------------


def test_live_maintenance_passes():
    assert maint_errs(REPO) == []


def test_live_runtime_passes():
    # SBN-COMPAT-001, SBN-MODEL-001, SBN-DEC-001/002/003 are fixed.
    assert runtime_errs(REPO) == []


def test_copy_runtime_passes(tmp_path):
    assert runtime_errs(clone(tmp_path)) == []


# -- SBN-COMPAT-001: default colors -------------------------------------------


def test_private_color_call_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_auc.py", "_resolve_color(ax)", "_default_color(ax.plot, None, None, {})")
    assert any("private _default_color" in x and "_auc.py" in x for x in runtime_errs(r))


def test_private_color_import_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_model.py", "    from seaborn.utils import _check_argument\n",
         "    from seaborn.utils import _check_argument, _default_color\n")
    assert any("private _default_color" in x and "_model.py" in x for x in runtime_errs(r))


def test_resolver_inspecting_name_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_utils.py", '    if kind == "line":\n',
         '    if kind == "line" or ax.plot.__name__ == "plot":\n')
    assert any("inspects __name__" in x for x in runtime_errs(r))


def test_missing_resolver_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_utils.py", "def _resolve_color(", "def _resolve_colour(")
    assert any("_resolve_color is missing" in x for x in runtime_errs(r))


# -- SBN-MODEL-001: modelplot ---------------------------------------------------


def test_model_not_reading_importances_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_model.py", "            values = estimator.feature_importances_\n",
         "            values = estimator.coef_\n")
    assert any("x_estimator.feature_importances_" in x for x in runtime_errs(r))


def test_model_ignoring_estimator_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_model.py", "    plotter = _ModelPlotter(x_estimator)\n",
         "    plotter = _ModelPlotter(data)\n")
    assert any("x_estimator.feature_importances_" in x for x in runtime_errs(r))


def test_model_confusion_matrix_detected(tmp_path):
    r = clone(tmp_path)
    p = r / f"{RT}/_model.py"
    p.write_text(p.read_text() + "\nfrom sklearn.metrics import confusion_matrix  # noqa\n")
    assert any("x_estimator.feature_importances_" in x for x in runtime_errs(r))


def test_docstring_mention_does_not_satisfy_rule(tmp_path):
    # The phrase in a docstring must not pass for a real read.
    r = clone(tmp_path)
    edit(r, f"{RT}/_model.py", "            values = estimator.feature_importances_\n",
         '            values = "x_estimator.feature_importances_"\n')
    assert any("x_estimator.feature_importances_" in x for x in runtime_errs(r))


# -- SBN-DEC-001/003: weights and decile assignment ----------------------------


def test_weights_not_forwarded_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_decile.py", "y_true, y_score, n_deciles, sample_weight=sample_weight",
         "y_true, y_score, n_deciles")
    assert any("weights" in x and "ignored" in x for x in runtime_errs(r))


def test_weights_forwarded_as_none_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_decile.py", "y_true, y_score, n_deciles, sample_weight=sample_weight",
         "y_true, y_score, n_deciles, sample_weight=None")
    assert any("weights" in x and "ignored" in x for x in runtime_errs(r))


def test_linspace_assignment_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_decile.py",
         '        dt["decile"] = _assign_deciles(\n            n_deciles, len(dt), dt["w"].to_numpy() if weighted else None\n        )\n',
         '        dt["decile"] = np.linspace(1, n_deciles + 1, len(dt), False, dtype=int)\n')
    assert any("_assign_deciles" in x for x in runtime_errs(r))


# -- SBN-DEC-002: hue options ---------------------------------------------------


def test_hue_options_not_forwarded_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_decile.py", "p.map_hue(palette=palette, order=hue_order, norm=hue_norm)",
         "p.map_hue()")
    assert any("palette/hue_order/hue_norm" in x for x in runtime_errs(r))


def test_hue_options_swapped_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_decile.py", "p.map_hue(palette=palette, order=hue_order, norm=hue_norm)",
         "p.map_hue(palette=palette, order=hue_norm, norm=hue_order)")
    assert any("palette/hue_order/hue_norm" in x for x in runtime_errs(r))


# -- surface, planes, imports ---------------------------------------------------


def test_missing_required_file_detected(tmp_path):
    r = clone(tmp_path)
    (r / f"{RT}/_auc.py").unlink()
    assert any("missing required runtime file" in x for x in runtime_errs(r))


def test_unlisted_module_detected(tmp_path):
    r = clone(tmp_path)
    (r / f"{RT}/extra.py").write_text("x = 1\n")
    assert any("surface changed" in x for x in runtime_errs(r))


def test_unlisted_test_module_detected(tmp_path):
    r = clone(tmp_path)
    (r / f"{RT}/tests/test_extra.py").write_text("x = 1\n")
    assert any("manifest lists" in x for x in runtime_errs(r))


def test_public_symbol_drift_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_auc.py", "def aucplot(", "def aucplot_REMOVED(")
    assert any("aucplot" in x and "missing" in x for x in runtime_errs(r))


def test_top_level_api_drift_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/__init__.py", "from ._model import modelplot", "# removed")
    assert any("top-level seaborn API" in x for x in runtime_errs(r))


def test_runtime_plane_violation_detected(tmp_path):
    r = clone(tmp_path)
    p = r / f"{RT}/_auc.py"
    p.write_text("import maintenances.seaborn\n" + p.read_text())
    assert any("runtime plane violation" in x for x in runtime_errs(r))


def test_absolute_scikitplot_import_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_auc.py", "from ._utils import _resolve_color",
         "from scikitplot.seaborn._utils import _resolve_color")
    assert any("absolute scikitplot import" in x for x in runtime_errs(r))


# -- records ------------------------------------------------------------------


def test_bad_review_check_detected(tmp_path):
    r = clone(tmp_path)
    p = r / "maintenances/seaborn/REVIEW.json"
    d = json.loads(p.read_text())
    d["lanes"][0]["checks"].append("arbitrary_shell")
    p.write_text(json.dumps(d))
    assert any("unknown check" in x for x in maint_errs(r))


def test_executable_metadata_rejected(tmp_path):
    r = clone(tmp_path)
    p = r / "maintenances/seaborn/REVIEW.json"
    d = json.loads(p.read_text())
    d["command"] = "echo nope"
    p.write_text(json.dumps(d))
    assert any("unsupported executable field" in x for x in maint_errs(r))


def test_missing_skill_detected(tmp_path):
    r = clone(tmp_path)
    (r / SKILL / "SKILL.md").unlink()
    assert maint_errs(r)


def test_shallow_skill_detected(tmp_path):
    r = clone(tmp_path)
    (r / SKILL / "SKILL.md").write_text("---\nname: x\n---\nshort\n")
    assert any("substantive" in x for x in maint_errs(r))


def test_evidence_fingerprint_drift_detected(tmp_path):
    r = clone(tmp_path)
    p = r / "maintenances/seaborn/_maintenance/EVIDENCE.json"
    d = json.loads(p.read_text())
    d["runtime_fingerprint"] = "0" * 64
    p.write_text(json.dumps(d))
    assert any("fingerprint drift" in x for x in maint_errs(r))


def test_foreign_cwd_discovery(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert c.discover_repo(TOOL) == REPO


def test_update_refuses_failing_runtime(tmp_path):
    r = clone(tmp_path)
    edit(r, f"{RT}/_decile.py", "p.map_hue(palette=palette, order=hue_order, norm=hue_norm)",
         "p.map_hue()")
    cp = subprocess.run(
        [sys.executable, "-B", str(r / "maintenances/seaborn/_maintenance/check_trackers.py"), "--update"],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    assert cp.returncode != 0
    ev = json.loads((r / "maintenances/seaborn/_maintenance/EVIDENCE.json").read_text())
    live = json.loads((REPO / "maintenances/seaborn/_maintenance/EVIDENCE.json").read_text())
    assert ev["runtime_fingerprint"] == live["runtime_fingerprint"]
