from __future__ import annotations
import importlib.util, json, shutil, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve(); REPO=next(p for p in HERE.parents if all((p/n).is_dir() for n in ('scikitplot','maintenances','plugins')))
TOOL=REPO/'maintenances/mlflow/_maintenance/tools/check_contract.py'
spec=importlib.util.spec_from_file_location('mlflow_contract',TOOL); contract=importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(contract)

def make_repo(tmp_path:Path):
    """Copy the live runtime, records and dev skill into a disposable repo."""
    root=tmp_path/'repo'; (root/'scikitplot').mkdir(parents=True); (root/'maintenances').mkdir(); (root/'plugins').mkdir()
    shutil.copytree(REPO/'scikitplot/mlflow',root/'scikitplot/mlflow'); shutil.copytree(REPO/'maintenances/mlflow',root/'maintenances/mlflow'); shutil.copytree(REPO/'plugins/scikitplot-dev/skills/scikitplot-mlflow-dev',root/'plugins/scikitplot-dev/skills/scikitplot-mlflow-dev')
    ev=root/'maintenances/mlflow/_maintenance/EVIDENCE.json'; ev.write_text(json.dumps({'schema_version':2,'subsystem':'scikitplot.mlflow','runtime_fingerprint':'PENDING','gates':{}},indent=2)+'\n')
    return root

def edit(root, rel, old, new):
    """Replace *old* with *new* once in a copied file; fail loudly if absent."""
    p=root/rel; s=p.read_text(); assert old in s, (rel, old); p.write_text(s.replace(old,new,1))

def errs(root): return contract.run_checks(root)[3:]

def test_current_tree_runtime_contract_passes():
    # MLF-SEC-001, MLF-OPT-001 and MLF-TYP-001 are fixed in the live tree.
    _,_,_,_,r=contract.run_checks(REPO); assert r==[]

def test_copied_runtime_contract_passes(tmp_path):
    root=make_repo(tmp_path); m,r=errs(root); assert m==[]; assert r==[]

def test_missing_runtime_file_detected(tmp_path):
    root=make_repo(tmp_path); (root/'scikitplot/mlflow/_server.py').unlink(); _,r=errs(root); assert any('missing required runtime file' in x for x in r)

def test_security_disconnection_detected(tmp_path):
    root=make_repo(tmp_path)
    for name in ('_server.py','_session.py'):
        p=root/'scikitplot/mlflow'/name; s=p.read_text(); s=s.replace('from ._security import _enforce_active_policy\n',''); s=s.replace('_enforce_active_policy','_unwired'); p.write_text(s)
    _,r=errs(root); assert any('SecurityPolicy is not consulted' in x for x in r)

def test_broad_yaml_import_exception_detected(tmp_path):
    root=make_repo(tmp_path)
    edit(root,'scikitplot/mlflow/_workflow.py','            yaml = _import_yaml("YAML customization")\n',
         '            try:\n                import yaml\n            except Exception as e:\n                raise ImportError("PyYAML missing") from e\n')
    _,r=errs(root); assert any('PyYAML import' in x for x in r)

def test_stub_absolute_import_detected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_session.pyi'; p.write_text(p.read_text().replace('from ._facade import ArtifactsFacade, ModelsFacade','from _facade import ArtifactsFacade, ModelsFacade')); _,r=errs(root); assert any('_session.pyi uses absolute' in x for x in r)

def test_shell_true_rejected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_server.py'; p.write_text(p.read_text()+'\n# shell=True\n'); _,r=errs(root); assert any('shell=True' in x for x in r)

def test_current_interpreter_server_command_marker_detected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_server.py'; p.write_text(p.read_text().replace('[sys.executable, "-m", "mlflow", "server", *args]','["mlflow", "server", *args]')); _,r=errs(root); assert any('sys.executable' in x for x in r)

def test_readiness_timeout_marker_detected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_readiness.py'; p.write_text(p.read_text().replace('timeout=request_timeout_s','timeout=None')); _,r=errs(root); assert any('readiness bounding marker' in x for x in r)

def test_pytyped_required(tmp_path):
    root=make_repo(tmp_path); (root/'scikitplot/mlflow/py.typed').unlink(); _,r=errs(root); assert any('py.typed' in x for x in r)

def test_runtime_to_maintenance_plane_rejected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_env.py'; p.write_text('import maintenances.mlflow\n'+p.read_text()); _,r=errs(root); assert any('runtime plane violation' in x for x in r)

def test_maintenance_to_runtime_plane_rejected(tmp_path):
    root=make_repo(tmp_path); p=root/'maintenances/mlflow/_maintenance/review_subsystem.py'; p.write_text('import scikitplot.mlflow\n'+p.read_text()); m,_=errs(root); assert any('maintenance plane imports runtime' in x for x in m)

def test_skill_must_be_substantive(tmp_path):
    root=make_repo(tmp_path); (root/'plugins/scikitplot-dev/skills/scikitplot-mlflow-dev/SKILL.md').write_text('---\nname: x\n---\n'); m,_=errs(root); assert any('substantive SKILL.md' in x for x in m)

def test_executable_metadata_rejected(tmp_path):
    root=make_repo(tmp_path); p=root/'maintenances/mlflow/MAINTENANCE.json'; d=json.loads(p.read_text()); d['shell']='rm -rf /'; p.write_text(json.dumps(d)); m,_=errs(root); assert any('unsupported executable field' in x for x in m)

def test_unknown_review_check_rejected(tmp_path):
    root=make_repo(tmp_path); p=root/'maintenances/mlflow/REVIEW.json'; d=json.loads(p.read_text()); d['lanes'][0]['checks'].append('magic'); p.write_text(json.dumps(d)); m,_=errs(root); assert any("unknown check 'magic'" in x for x in m)

def test_known_findings_cannot_disappear(tmp_path):
    root=make_repo(tmp_path); p=root/'maintenances/mlflow/REVIEW.json'; d=json.loads(p.read_text()); d['known_findings']=[]; p.write_text(json.dumps(d)); m,_=errs(root); assert any('lost known finding' in x for x in m)

def test_evidence_fingerprint_drift_rejected(tmp_path):
    root=make_repo(tmp_path); p=root/'maintenances/mlflow/_maintenance/EVIDENCE.json'; d=json.loads(p.read_text()); d['runtime_fingerprint']='0'*64; p.write_text(json.dumps(d)); m,_=errs(root); assert any('fingerprint drift' in x for x in m)

def test_update_refuses_to_bless_failing_runtime(tmp_path):
    root=make_repo(tmp_path); edit(root,'scikitplot/mlflow/_session.pyi','from ._facade import','from _facade import')
    cp=subprocess.run([sys.executable,'-B',str(root/'maintenances/mlflow/_maintenance/check_trackers.py'),'--update'],cwd=str(tmp_path),text=True,capture_output=True); assert cp.returncode!=0; assert 'refuses to bless' in cp.stdout+cp.stderr

def test_wrapper_discovers_repo_from_foreign_cwd():
    cp=subprocess.run([sys.executable,'-B',str(REPO/'maintenances/mlflow/_maintenance/check_trackers.py'),'--json'],cwd='/tmp',text=True,capture_output=True); assert cp.returncode==0, cp.stdout+cp.stderr; d=json.loads(cp.stdout); assert d['maintenance_status']=='PASS'; assert d['runtime_status']=='PASS'; assert d['subsystem']=='scikitplot.mlflow'

def test_policy_imported_but_not_called_detected(tmp_path):
    # An unused import must not satisfy the enforcement contract.
    root=make_repo(tmp_path)
    edit(root,'scikitplot/mlflow/_server.py','    _enforce_active_policy(server_config=cfg, spawn=True)\n','')
    _,r=errs(root); assert any('_server.py never call _enforce_active_policy' in x for x in r)

def test_stub_without_all_detected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_config.pyi'; s=p.read_text(); i=s.index('__all__'); j=s.index(']\n',i)+2; p.write_text(s[:i]+s[j:])
    _,r=errs(root); assert any('_config.pyi has no literal __all__' in x for x in r)

def test_stub_all_drift_detected(tmp_path):
    root=make_repo(tmp_path); edit(root,'scikitplot/mlflow/_session.pyi','    "session_from_toml",\n','')
    _,r=errs(root); assert any("_session.pyi __all__ differs from runtime" in x and 'session_from_toml' in x for x in r)

def test_stub_function_in_wrong_module_detected(tmp_path):
    root=make_repo(tmp_path); p=root/'scikitplot/mlflow/_project.pyi'; p.write_text(p.read_text()+'def session_from_file(config_path: str) -> None: ...\n')
    _,r=errs(root); assert any('_project.pyi declares session_from_file which the runtime module does not define' in x for x in r)

def test_contextmanager_typed_as_iterator_detected(tmp_path):
    root=make_repo(tmp_path); edit(root,'scikitplot/mlflow/_session.pyi',') -> ContextManager[MlflowHandle]: ...\ndef session_from_toml(',') -> Iterator[MlflowHandle]: ...\ndef session_from_toml(')
    _,r=errs(root); assert any('_session.pyi: session is a runtime @contextmanager' in x for x in r)

def test_method_contextmanager_typed_as_iterator_detected(tmp_path):
    root=make_repo(tmp_path); edit(root,'scikitplot/mlflow/_session.pyi','-> ContextManager[Any]: ...','-> Iterator[Any]: ...')
    _,r=errs(root); assert any('MlflowHandle.start_run is a runtime @contextmanager' in x for x in r)
