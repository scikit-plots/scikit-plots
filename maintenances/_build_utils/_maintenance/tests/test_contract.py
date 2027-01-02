from __future__ import annotations
import importlib.util, json, shutil, subprocess, sys
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent
CHECK=HERE.parent/'tools/check_contract.py'
spec=importlib.util.spec_from_file_location('buildutils_contract',CHECK); C=importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
SOURCE=C.discover_repo(HERE)

# What check() reads, and so what each clone copies: all of scikitplot/ (the
# build-only boundary scans every module), this area's records and its skill.
# Traced over the whole suite, mutated trees included: nothing else is read.
# The whole checkout (.git included) was copied before. test_narrow_clone_*
# proves a narrow clone and a full copy give the same result.
CLONE_PARTS=('scikitplot','maintenances/_build_utils','plugins/scikitplot-dev/skills/scikitplot-build-utils-dev')

def clone(tmp_path,parts=CLONE_PARTS,name='repo'):
    dst=tmp_path/name
    for part in parts: shutil.copytree(SOURCE/part,dst/part,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
    return dst

def test_narrow_clone_checks_like_the_full_checkout(tmp_path):
    full=tmp_path/'full'; shutil.copytree(SOURCE,full,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','.git'))
    assert C.check(clone(tmp_path))==C.check(full)

def test_module_imports_cache_follows_the_text(tmp_path):
    p=tmp_path/'m.py'; p.write_text('import os\nfrom . import x\n',encoding='utf-8')
    assert C.module_imports(p)==[(1,'os'),(2,'.')]
    p.write_text('import sys, json\n',encoding='utf-8')
    assert C.module_imports(p)==[(1,'sys'),(1,'json')]
    q=tmp_path/'bad.py'; q.write_text('def (:\n',encoding='utf-8')
    with pytest.raises(C.ContractError,match='bad.py'): C.module_imports(q)
    assert 'def (:\n' not in C._IMPORTS
    r=C.module_imports(p); r.append((9,'mutated')); assert C.module_imports(p)==[(1,'sys'),(1,'json')]

def test_module_imports_cache_is_bounded(tmp_path,monkeypatch):
    monkeypatch.setattr(C,'_IMPORTS_MAX',3); monkeypatch.setattr(C,'_IMPORTS',{})
    for i in range(7):
        p=tmp_path/f'm{i}.py'; p.write_text(f'import m{i}\n',encoding='utf-8'); C.module_imports(p)
        assert len(C._IMPORTS)<=3

def write_json(p,obj): p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')

def test_baseline_reports_every_status_pass():
    """The seven owned findings are repaired and the inventory is blessed."""
    out=C.check(SOURCE); assert out['maintenance_status']=='PASS'; assert out['runtime_status']=='PASS', out['runtime_errors']; assert out['release_status']=='PASS'


# Each owned defect, put back into a clone, is reported again by its check.
REGRESSIONS = [
    ('cython_generate.py', '            if actual != expected:', '            elif "{{" in content or "}}" in content:\n                pass\n            if actual != expected:', 'cython_validation', 'doubled-brace'),
    ('cython_generate.py', 'os.replace(tmp_name, str(output_path))', 'output_path.write_text(content)', 'cython_validation', 'atomic'),
    ('gitversion.py', '    except OSError as exc:\n        return (127, "", f"cannot run {command[0]!r}: {exc}")', '    except OSError as exc:\n        print(exc)\n        return (0, "", str(exc))', 'git_error_contract', 'UnboundLocalError'),
    ('gitversion.py', '    except OSError as exc:\n        return (127, "", f"cannot run {command[0]!r}: {exc}")', '    except OSError as exc:\n        pass\n    return (1, "", str(exc))', 'git_error_contract', 'UnboundLocalError'),
    ('gitversion.py', '        toplevel = _dubious_repository(stderr_str) if returncode == 128 else None', '        toplevel = None\n        if returncode == 128:\n            add_safe_directory(repo_path=git_dir)', 'git_safe_directory', '--global'),
    ('install_meson_features.py', 'not filecmp.cmp(source[rel], installed[rel], shallow=False)', 'os.path.getmtime(source[rel]) > os.path.getmtime(installed[rel])', 'meson_freshness', 'mtimes'),
    ('copyfiles.py', '        parent = os.path.dirname(dest)\n        if parent:\n            os.makedirs(parent, exist_ok=True)', '        os.makedirs(os.path.dirname(dest), exist_ok=True)', 'copy_semantics', 'bare destination'),
]


@pytest.mark.parametrize(('rel','old','new','check','needle'), REGRESSIONS, ids=[f'{r[3]}-{i}' for i, r in enumerate(REGRESSIONS)])
def test_a_reintroduced_defect_is_reported(tmp_path, rel, old, new, check, needle):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils'/rel; s=p.read_text(encoding='utf-8')
    assert s.count(old)==1, f'the repaired form changed in {rel}; update this regression'
    p.write_text(s.replace(old,new),encoding='utf-8')
    if needle=='mtimes':  # the defect also dropped content comparison
        p.write_text(p.read_text(encoding='utf-8').replace('import filecmp\n','',1),encoding='utf-8')
    errs=getattr(C,check)(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text()))
    assert any(needle in e for e in errs), errs

def test_checker_runs_from_foreign_cwd(tmp_path):
    r=subprocess.run([sys.executable,str(CHECK),'--json'],cwd=tmp_path,text=True,capture_output=True); assert r.returncode==0; o=json.loads(r.stdout); assert o['maintenance_status']=='PASS'

def test_bad_manifest_subsystem_fails_maintenance(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/_build_utils/MAINTENANCE.json'; o=json.loads(p.read_text()); o['subsystem']='wrong'; write_json(p,o); assert C.check(r)['maintenance_status']=='FAIL'

def test_unsafe_manifest_path_fails_maintenance(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/_build_utils/MAINTENANCE.json'; o=json.loads(p.read_text()); o['skill']='../escape'; write_json(p,o); assert C.check(r)['maintenance_status']=='FAIL'

def test_duplicate_json_key_fails_maintenance(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/_build_utils/REVIEW.json'; p.write_text('{"subsystem":"scikitplot._build_utils","subsystem":"x"}',encoding='utf-8'); assert C.check(r)['maintenance_status']=='FAIL'

def test_executable_metadata_rejected(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/_build_utils/_maintenance/STATE.json'; o=json.loads(p.read_text()); o['command']='rm -rf /'; write_json(p,o); assert C.check(r)['maintenance_status']=='FAIL'

def test_unknown_review_check_rejected(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/_build_utils/REVIEW.json'; o=json.loads(p.read_text()); o['checks'].append('magic'); write_json(p,o); assert C.check(r)['maintenance_status']=='FAIL'

def test_missing_skill_fails_maintenance(tmp_path):
    r=clone(tmp_path); (r/'plugins/scikitplot-dev/skills/scikitplot-build-utils-dev/SKILL.md').unlink(); assert C.check(r)['maintenance_status']=='FAIL'

def test_shallow_skill_fails_maintenance(tmp_path):
    r=clone(tmp_path); (r/'plugins/scikitplot-dev/skills/scikitplot-build-utils-dev/SKILL.md').write_text('tiny'); assert C.check(r)['maintenance_status']=='FAIL'

def test_missing_runtime_file_is_runtime_failure(tmp_path):
    r=clone(tmp_path); (r/'scikitplot/_build_utils/tempita.py').unlink(); out=C.check(r); assert out['maintenance_status']=='PASS'; assert any('missing required runtime file' in x for x in out['runtime_errors'])

def test_runtime_failure_fails_the_command(tmp_path):
    # The areas job reads only the exit status: runtime drift must not exit 0.
    r=clone(tmp_path); (r/'scikitplot/_build_utils/new_tool.py').write_text('x=1\n')
    done=subprocess.run([sys.executable,str(CHECK),'--repo',str(r)],text=True,capture_output=True)
    assert done.returncode==2 and 'runtime=FAIL' in done.stdout

def test_inventory_drift_is_runtime_failure(tmp_path):
    r=clone(tmp_path); (r/'scikitplot/_build_utils/new_tool.py').write_text('x=1\n'); assert any('inventory changed' in x or 'tracked_files changed' in x for x in C.check(r)['runtime_errors'])

def test_api_loss_is_runtime_failure(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/tempita.py'; s=p.read_text(); p.write_text(s.replace('def process_tempita(', 'def process_tempita_removed(')); assert any('process_tempita' in x for x in C.check(r)['runtime_errors'])

def test_runtime_to_maintenance_plane_violation(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/system_info.py'; p.write_text(p.read_text()+'\nimport maintenances\n'); assert any('runtime plane violation' in x for x in C.check(r)['runtime_errors'])

def test_maintenance_to_runtime_plane_violation(tmp_path):
    r=clone(tmp_path); p=r/'maintenances/_build_utils/_maintenance/tests/injected.py'; p.write_text('import scikitplot._build_utils\n'); assert C.check(r)['maintenance_status']=='FAIL'

def test_build_only_boundary_violation(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/utils/injected_build_import.py'; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('import scikitplot._build_utils\n'); assert any('build-only boundary violation' in x for x in C.check(r)['runtime_errors'])

@pytest.mark.parametrize('line',['import scikitplot._build_utils','from .._build_utils import gitversion','import os, scikitplot._build_utils.gitversion as g','from scikitplot . _build_utils import gitversion','import scikitplot._build_ut\uff49ls','x="\u00e9"\nimport scikitplot._build_utils'])
def test_every_way_to_write_the_import_is_seen(tmp_path,line):
    """The quick look at the text lets no module through that parsing would refuse."""
    (tmp_path/'scikitplot/utils').mkdir(parents=True)
    for name,text in (('a.py',line),('b.py','import os\n'),('c.py','def (:\n')): (tmp_path/'scikitplot/utils'/name).write_text(text+'\n',encoding='utf-8')
    found=C.build_only_boundary(tmp_path,{'runtime_root':'scikitplot/_build_utils'})
    assert len(found)==1 and 'scikitplot/utils/a.py' in found[0], found

def test_only_modules_that_name_it_are_parsed(monkeypatch):
    parsed=[]; real=C.module_imports
    monkeypatch.setattr(C,'module_imports',lambda path: parsed.append(path) or real(path))
    assert C.build_only_boundary(SOURCE,{'runtime_root':'scikitplot/_build_utils'})==[]
    assert all('_build_utils' in path.read_text(encoding='utf-8') for path in parsed) and len(parsed)<50, len(parsed)

def test_cython_validator_finding_is_guarded(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/cython_generate.py'; s=p.read_text(); s=s.replace('elif "{{" in content or "}}" in content:', 'elif False:  # repaired: grammar-aware validator'); s=s.replace('* Output is written atomically to the same directory as the template.','* Output is written to the same directory as the template.'); p.write_text(s); errs=C.cython_validation(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text())); assert not errs

def test_git_error_finding_is_guarded(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/gitversion.py'; s=p.read_text().replace('return (0, "", str(e))','return (1, "", str(ve))'); p.write_text(s); errs=C.git_error_contract(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text())); assert not errs

def test_git_safe_directory_finding_is_guarded(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/gitversion.py'; s=p.read_text().replace('"--global",','"--local",').replace('add_safe_directory(repo_path=git_dir)','add_safe_directory(repo_path=os.path.dirname(os.path.dirname(git_dir)))').replace('if returncode == 128:','if returncode == 128 and "dubious ownership" in stderr_str.lower():'); p.write_text(s); errs=C.git_safe_directory(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text())); assert not errs

def test_meson_freshness_finding_is_guarded(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/install_meson_features.py'; s=p.read_text().replace('import os\n','import os\nimport filecmp\n',1); s=s.replace('if os.path.getmtime(src_file) > os.path.getmtime(dst_file):','if not filecmp.cmp(src_file, dst_file, shallow=False):'); s=s.replace('    return False\n\n\ndef main', '    if set(os.listdir(dst_dir)) - set(os.listdir(src_dir)):\n        return True\n    return False\n\n\ndef main'); p.write_text(s); errs=C.meson_freshness(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text())); assert not errs

def test_copy_semantics_finding_is_guarded(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/copyfiles.py'; s=p.read_text().replace('        os.makedirs(os.path.dirname(dest), exist_ok=True)','        parent = os.path.dirname(dest)\n        if parent:\n            os.makedirs(parent, exist_ok=True)'); p.write_text(s); errs=C.copy_semantics(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text())); assert not errs

def test_git_test_fidelity_finding_is_guarded(tmp_path):
    r=clone(tmp_path); p=r/'scikitplot/_build_utils/tests/test_gitversion.py'; p.write_text(p.read_text()+'\n\ndef test_real_api_smoke():\n    info = GitVersionInfo("1.0.0")\n    assert info.full_version == "1.0.0"\n'); errs=C.test_fidelity(r,json.loads((r/'maintenances/_build_utils/MAINTENANCE.json').read_text())); assert not errs

def test_synthetic_repaired_runtime_can_pass(tmp_path):
    r=clone(tmp_path)
    # repair cython validation + atomic claim
    p=r/'scikitplot/_build_utils/cython_generate.py'; s=p.read_text().replace('elif "{{" in content or "}}" in content:', 'elif False:').replace('* Output is written atomically to the same directory as the template.','* Output is written to the same directory as the template.'); p.write_text(s)
    # repair git shape
    p=r/'scikitplot/_build_utils/gitversion.py'; s=p.read_text().replace('return (0, "", str(e))','return (1, "", str(ve))').replace('"--global",','"--local",').replace('add_safe_directory(repo_path=git_dir)','add_safe_directory(repo_path=os.path.dirname(os.path.dirname(git_dir)))').replace('if returncode == 128:','if returncode == 128 and "dubious ownership" in stderr_str.lower():'); p.write_text(s)
    # repair meson freshness shape
    p=r/'scikitplot/_build_utils/install_meson_features.py'; s=p.read_text().replace('import os\n','import os\nimport filecmp\n',1).replace('if os.path.getmtime(src_file) > os.path.getmtime(dst_file):','if not filecmp.cmp(src_file, dst_file, shallow=False):').replace('    return False\n\n\ndef main', '    if set(os.listdir(dst_dir)) - set(os.listdir(src_dir)):\n        return True\n    return False\n\n\ndef main'); p.write_text(s)
    # repair copy
    p=r/'scikitplot/_build_utils/copyfiles.py'; p.write_text(p.read_text().replace('        os.makedirs(os.path.dirname(dest), exist_ok=True)','        parent = os.path.dirname(dest)\n        if parent:\n            os.makedirs(parent, exist_ok=True)'))
    # repair test fidelity
    p=r/'scikitplot/_build_utils/tests/test_gitversion.py'; p.write_text(p.read_text()+'\n\ndef test_real_api_smoke():\n    info = GitVersionInfo("1.0.0")\n    assert info.full_version == "1.0.0"\n')
    # Bless synthetic inventory only for the inventory contract itself.
    mp=r/'maintenances/_build_utils/MAINTENANCE.json'; m=json.loads(mp.read_text()); inv=C.inventory(r,m['runtime_root']); m['runtime_contract']['inventory'].update({k:inv[k] for k in ('tracked_files','production_python_files','test_python_files','test_support_python_files','paths','baseline_sha256')}); write_json(mp,m)
    out=C.check(r); assert out['maintenance_status']=='PASS'; assert out['runtime_status']=='PASS', out['runtime_errors']; assert out['release_status']=='PASS'
