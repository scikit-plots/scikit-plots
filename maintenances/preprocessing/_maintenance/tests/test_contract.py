"""Build-free tests for ``tools/check_contract.py`` (preprocessing).

The live tree must pass; each mutation reintroduces one fixed defect on a
disposable copy and must be reported. Copies hold only what the checker reads.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]
TOOL = HERE.parents[1] / "tools" / "check_contract.py"
spec = importlib.util.spec_from_file_location("preprocessing_contract_tests", TOOL)
c = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(c)

ENC = "scikitplot/preprocessing/_encoders.py"
SKILL = "plugins/scikitplot-dev/skills/scikitplot-preprocessing-dev"


def clone(tmp_path):
    """Copy the runtime, records and dev skill into a disposable repo."""
    dst = tmp_path / "repo"
    ignore = shutil.ignore_patterns(".pytest_cache", "__pycache__")
    for rel in ("scikitplot/preprocessing", "maintenances/preprocessing", SKILL):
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
    # PRE-DCE-001, PRE-DCE-002 and PRE-GD-001 are fixed in the live tree.
    assert runtime_errs(REPO) == []


def test_copy_runtime_passes(tmp_path):
    assert runtime_errs(clone(tmp_path)) == []


# -- PRE-DCE-001: feature identity --------------------------------------------


def test_flattened_category_cache_detected(tmp_path):
    r = clone(tmp_path)
    p = r / ENC
    s = p.read_text(encoding="utf-8")
    a = s.index("        if self._cached_dict is None:\n            layout = []")
    b = s.index("        return self._cached_dict", a)
    s = (
        s[:a]
        + "        if self._cached_dict is None:\n"
        "            categories_flat_ = [\n"
        "                item for arr in self.categories_.values() for item in arr\n"
        "            ]\n"
        "            self._cached_dict = dict(\n"
        "                zip(categories_flat_, range(len(categories_flat_)))\n"
        "            )\n"
        + s[b:]
    )
    p.write_text(s, encoding="utf-8")
    assert any("feature-local identity" in x for x in runtime_errs(r))


def test_cache_without_per_feature_loop_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "for i, cats in enumerate(self.categories_.values()):",
         "for i, cats in zip(range(99), self.categories_.values()):")
    assert any("one category map per input feature" in x for x in runtime_errs(r))


# -- PRE-DCE-002: infrequent grouping and drop have one owner ----------------


def test_layout_ignoring_grouping_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "grouping = self._default_to_infrequent_mappings[i]", "grouping = None")
    assert any("_build_cache ignores _default_to_infrequent_mappings" in x
               for x in runtime_errs(r))


def test_transform_not_using_layout_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "        layout = self._build_cache()\n        n_out",
         "        layout = self._cached_dict\n        n_out")
    assert any("infrequent-category" in x for x in runtime_errs(r))


def test_unknown_not_routed_to_infrequent_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "                self._infrequent_output_column(i)\n",
         "                None\n")
    assert any("infrequent_if_exist" in x for x in runtime_errs(r))


def test_drop_reapplied_in_transform_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "        if not self.sparse_output:\n            return X_int.toarray()",
         "        _ = self._drop_idx_after_grouping\n"
         "        if not self.sparse_output:\n            return X_int.toarray()")
    assert any("re-applies drop" in x for x in runtime_errs(r))


def test_inverse_not_using_transformed_categories_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "            self._compute_transformed_categories(i)\n            for i in range(len(self.categories_))",
         "            self.categories_[i]\n            for i in range(len(self.categories_))")
    assert any("_compute_transformed_categories" in x for x in runtime_errs(r))


# -- PRE-GD-001: parameter validation is wired ------------------------------


def test_constraints_without_fit_context_detected(tmp_path):
    r = clone(tmp_path)
    p = r / ENC
    s = p.read_text(encoding="utf-8")
    i = s.index("class GetDummies(")
    j = s.index("    @_fit_context(prefer_skip_nested_validation=True)\n    def fit(", i)
    s = s[:j] + s[j:].replace("    @_fit_context(prefer_skip_nested_validation=True)\n", "", 1)
    p.write_text(s, encoding="utf-8")
    assert any("never checked" in x for x in runtime_errs(r))


def test_missing_handle_unknown_constraint_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, '        "handle_unknown": [StrOptions({"error", "ignore"})],\n', "")
    assert any("GetDummies" in x and "validation" in x for x in runtime_errs(r))


# -- surface and planes -------------------------------------------------------


def test_missing_required_file_detected(tmp_path):
    r = clone(tmp_path)
    (r / ENC).unlink()
    assert any("missing required runtime file" in x for x in runtime_errs(r))


def test_unlisted_module_detected(tmp_path):
    r = clone(tmp_path)
    (r / "scikitplot/preprocessing/extra.py").write_text("x = 1\n")
    assert any("surface changed" in x for x in runtime_errs(r))


def test_unlisted_test_module_detected(tmp_path):
    r = clone(tmp_path)
    (r / "scikitplot/preprocessing/tests/test_extra.py").write_text("x = 1\n")
    assert any("manifest lists" in x for x in runtime_errs(r))


def test_public_symbol_drift_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "class DummyCodeEncoder(", "class DummyCodeEncoder_REMOVED(")
    assert any("DummyCodeEncoder" in x and "missing" in x for x in runtime_errs(r))


def test_top_level_api_drift_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, "scikitplot/preprocessing/__init__.py", "__all__ += _encoders.__all__", "# removed")
    assert any("API aggregation" in x for x in runtime_errs(r))


def test_runtime_plane_violation_detected(tmp_path):
    r = clone(tmp_path)
    p = r / ENC
    p.write_text("import maintenances.preprocessing\n" + p.read_text(encoding="utf-8"))
    assert any("runtime plane violation" in x for x in runtime_errs(r))


# -- records -----------------------------------------------------------------


def test_bad_review_check_detected(tmp_path):
    r = clone(tmp_path)
    p = r / "maintenances/preprocessing/REVIEW.json"
    d = json.loads(p.read_text())
    d["lanes"][0]["checks"].append("arbitrary_shell")
    p.write_text(json.dumps(d))
    assert any("unknown check" in x for x in maint_errs(r))


def test_executable_metadata_rejected(tmp_path):
    r = clone(tmp_path)
    p = r / "maintenances/preprocessing/REVIEW.json"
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
    p = r / "maintenances/preprocessing/_maintenance/EVIDENCE.json"
    d = json.loads(p.read_text())
    d["runtime_fingerprint"] = "0" * 64
    p.write_text(json.dumps(d))
    assert any("fingerprint drift" in x for x in maint_errs(r))


def test_foreign_cwd_discovery(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert c.discover_repo(TOOL) == REPO


def test_update_refuses_failing_runtime(tmp_path):
    import subprocess
    import sys

    r = clone(tmp_path)
    edit(r, ENC, '        "handle_unknown": [StrOptions({"error", "ignore"})],\n', "")
    cp = subprocess.run(
        [sys.executable, "-B", str(r / "maintenances/preprocessing/_maintenance/check_trackers.py"), "--update"],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    assert cp.returncode != 0
    ev = json.loads((r / "maintenances/preprocessing/_maintenance/EVIDENCE.json").read_text())
    live = json.loads((REPO / "maintenances/preprocessing/_maintenance/EVIDENCE.json").read_text())
    assert ev["runtime_fingerprint"] == live["runtime_fingerprint"]


def test_absolute_scikitplot_import_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "from .. import __version__\n", "from scikitplot import __version__\n")
    assert any("absolute scikitplot import" in x and "_encoders.py" in x for x in runtime_errs(r))


def test_lazy_absolute_scikitplot_import_detected(tmp_path):
    r = clone(tmp_path)
    edit(r, ENC, "    def _build_cache(self):\n", "    def _build_cache(self):\n        import scikitplot.utils  # noqa: F401\n")
    assert any("absolute scikitplot import" in x and "scikitplot.utils" in x for x in runtime_errs(r))
