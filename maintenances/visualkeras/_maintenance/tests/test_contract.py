from __future__ import annotations
import importlib.util, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]
TOOL = HERE.parents[1] / 'tools' / 'check_contract.py'
spec = importlib.util.spec_from_file_location('visualkeras_contract_tests', TOOL)
c = importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(c)

def clone(tmp_path):
    dst = tmp_path / 'repo'
    shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns('.pytest_cache','__pycache__'))
    return dst

def runtime_errs(root): return c.run_checks(root)[4]
def maint_errs(root): return c.run_checks(root)[3]

def test_baseline_maintenance_passes(): assert maint_errs(REPO) == []
def test_baseline_runtime_is_clean():
    # Every VKR finding is fixed (PR 1114); the tests below plant each one back into a copy.
    assert runtime_errs(REPO) == []

def _plant(r, rel, *pairs):
    p = r / 'scikitplot/visualkeras' / rel; s = p.read_text()
    for old, new in pairs:
        assert old in s, (rel, old); s = s.replace(old, new, 1)
    p.write_text(s)

def test_missing_required_file_detected(tmp_path):
    r=clone(tmp_path); (r/'scikitplot/visualkeras/_graph.py').unlink(); assert any('missing required runtime file' in x for x in runtime_errs(r))
def test_inventory_drift_detected(tmp_path):
    r=clone(tmp_path); (r/'scikitplot/visualkeras/extra.py').write_text('x=1\n'); assert any('surface changed' in x for x in runtime_errs(r))
def test_public_symbol_drift_detected(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/visualkeras/_graph.py'; p.write_text(p.read_text().replace('def graph_view(', 'def graph_view_REMOVED(')); assert any('graph_view' in x and 'missing' in x for x in runtime_errs(r))
def test_top_level_api_drift_detected(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/visualkeras/__init__.py'; p.write_text(p.read_text().replace('"graph_view",','')); assert any('visualkeras.__all__ lost' in x for x in runtime_errs(r))
def test_single_output_regression_detected(tmp_path):
    r=clone(tmp_path); _plant(r,'_graph.py',('self_multiply(shapes[i][1:])','self_multiply(model.output_shape[i])')); assert any('single-output' in x for x in runtime_errs(r))
def test_ellipsize_regression_detected(tmp_path):
    r=clone(tmp_path); _plant(r,'_graph.py',('ellipsis_at = n - 2 if units > ellipsize_after else None','ellipsis_at = None'),('c = Ellipses() if i == ellipsis_at else Circle()','c = Circle() if i != ellipsize_after - 2 else Ellipses()')); assert any('ellipsis placement' in x for x in runtime_errs(r))
def test_optional_backend_regression_detected(tmp_path):
    r=clone(tmp_path); _plant(r,'_layer_utils.py',('        if Layer is None:\n','        if False:\n')); assert any('SpacingDummyLayer' in x and 'TypeError' in x for x in runtime_errs(r))
def test_deprecation_regression_detected(tmp_path):
    r=clone(tmp_path); _plant(r,'_layered.py',('    legend_text_spacing_offset=None,','    legend_text_spacing_offset=15,'),('    if legend_text_spacing_offset is not None:','    if legend_text_spacing_offset != 0:')); assert any('deprecation warning' in x for x in runtime_errs(r))
def test_test_matrix_regression_detected(tmp_path):
    r=clone(tmp_path); _plant(r,'tests/conftest.py',('def get_functional_model(lib):','def test_dummy_model():\n    model = tf.keras.Sequential([tf.keras.layers.Dense(1)])\n\n\ndef get_functional_model(lib):')); assert any('test_dummy_model' in x for x in runtime_errs(r))
def test_unskipped_backend_variants_detected(tmp_path):
    r=clone(tmp_path); _plant(r,'tests/conftest.py',('_backend_params(["functional_model_tf", "functional_model_keras"])','["functional_model_tf", "functional_model_keras"]'),('def _backend_params(names):','def _unused_params(names):'))
    p=r/'scikitplot/visualkeras/tests/conftest.py'; p.write_text(p.read_text().replace('_backend_params(','list('))
    assert any('fixture variants' in x for x in runtime_errs(r))
def test_runtime_plane_violation_detected(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/visualkeras/_graph.py'; p.write_text('import maintenances.visualkeras\n'+p.read_text()); assert any('runtime plane violation' in x for x in runtime_errs(r))
def test_bad_review_check_detected(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/visualkeras/REVIEW.json'; d=json.loads(p.read_text()); d['lanes'][0]['checks'].append('arbitrary_shell'); p.write_text(json.dumps(d)); assert any('unknown check' in x for x in maint_errs(r))
def test_executable_metadata_rejected(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/visualkeras/REVIEW.json'; d=json.loads(p.read_text()); d['command']='echo nope'; p.write_text(json.dumps(d)); assert any('unsupported executable field' in x for x in maint_errs(r))
def test_missing_skill_detected(tmp_path):
    r=clone(tmp_path); (r/'plugins/scikitplot-dev/skills/scikitplot-visualkeras-dev/SKILL.md').unlink(); assert maint_errs(r)
def test_shallow_skill_detected(tmp_path):
    r=clone(tmp_path); (r/'plugins/scikitplot-dev/skills/scikitplot-visualkeras-dev/SKILL.md').write_text('---\nname: x\n---\nshort\n'); assert any('substantive' in x for x in maint_errs(r))
def test_evidence_fingerprint_drift_detected(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/visualkeras/_maintenance/EVIDENCE.json'; d=json.loads(p.read_text()); d['runtime_fingerprint']='0'*64; p.write_text(json.dumps(d)); assert any('fingerprint drift' in x for x in maint_errs(r))
def test_foreign_cwd_discovery(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path); assert c.discover_repo(TOOL) == REPO
def test_update_refuses_failing_runtime(tmp_path):
    r=clone(tmp_path); _plant(r,'_graph.py',('self_multiply(shapes[i][1:])','self_multiply(model.output_shape[i])')); assert runtime_errs(r)

def _update(r):
    import subprocess, sys
    return subprocess.run([sys.executable,'-B',str(r/'maintenances/visualkeras/_maintenance/tools/check_contract.py'),'--update','--json'],capture_output=True,text=True)
def test_update_records_drift_but_keeps_a_stale_log_an_error(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/visualkeras/_utils.py'; p.write_text(p.read_text()+'\n# drift\n')
    ev=r/'maintenances/visualkeras/_maintenance/EVIDENCE.json'; d=json.loads(ev.read_text())
    gate=next(g for g,row in d['gates'].items() if row.get('sha256')); d['gates'][gate]['sha256']='0'*64; ev.write_text(json.dumps(d,indent=2)+'\n')
    out=json.loads(_update(r).stdout)
    assert not any('fingerprint drift' in x for x in out['maintenance_errors'])
    assert any(f'log hash mismatch for {gate}' in x for x in out['maintenance_errors'])
def test_update_refuses_a_failing_runtime_without_writing(tmp_path):
    r=clone(tmp_path); _plant(r,'_graph.py',('self_multiply(shapes[i][1:])','self_multiply(model.output_shape[i])'))
    ev=r/'maintenances/visualkeras/_maintenance/EVIDENCE.json'; before=ev.read_bytes()
    assert 'refuses' in _update(r).stdout; assert ev.read_bytes()==before
