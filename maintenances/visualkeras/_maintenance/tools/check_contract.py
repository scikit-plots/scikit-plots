#!/usr/bin/env python3
from __future__ import annotations
import argparse, ast, hashlib, json, re
from pathlib import Path, PurePosixPath

class ContractError(RuntimeError):
    pass

FORBIDDEN_META_KEYS = {'command','commands','cmd','shell','exec','executable'}
TRACKED_SUFFIXES = {'.py','.pyi','.json','.md','.toml','.yaml','.typed'}
ALLOWED_REVIEW_CHECKS = {
    'runtime_presence','api_surface','single_output_shapes','ellipsize_semantics',
    'optional_backend','deprecation_semantics','test_matrix','planes','handoff',
    'inventory','evidence','keras_harness','negative_probes','rendering_dependencies',
    'integration','release','facade_surface','vendor_lock','patches','model_matrix'
}

def load_json(path: Path):
    def hook(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ContractError(f'duplicate JSON key {k!r} in {path}')
            out[k] = v
        return out
    try:
        return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=hook)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f'cannot load {path}: {exc}') from exc

def reject_command_surface(obj, where='metadata'):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_META_KEYS:
                raise ContractError(f'{where} contains unsupported executable field {k!r}')
            reject_command_surface(v, where)
    elif isinstance(obj, list):
        for v in obj:
            reject_command_surface(v, where)

def discover_repo(start: Path) -> Path:
    r = start.resolve()
    for c in [r, *r.parents]:
        if all((c / n).is_dir() for n in ('scikitplot','maintenances','plugins')):
            return c
    raise ContractError('could not locate wide repository root containing scikitplot/, maintenances/, and plugins/')

def safe_rel(value: str) -> str:
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        raise ContractError(f'unsafe repository path {value!r}')
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or '.' in p.parts or '//' in value:
        raise ContractError(f'unsafe repository path {value!r}')
    return value

def parse_python(path: Path):
    try:
        return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise ContractError(f'cannot parse {path}: {exc}') from exc

def top_symbols(path: Path):
    out = set()
    for n in parse_python(path).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    out.add(t.id)
    return out

def imports(path: Path):
    out = []
    for n in parse_python(path).body:
        if isinstance(n, ast.Import):
            out += [(n.lineno, a.name) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            out.append((n.lineno, '.' * n.level + (n.module or '')))
    return out

def tracked(root: Path, rr: str):
    base = root / rr
    return [p for p in sorted(base.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and (p.suffix in TRACKED_SUFFIXES or p.name == 'py.typed')]

def fingerprint(root: Path, rr: str, extra=()):
    """SHA-256 over the tracked files of ``rr`` and of each ``extra`` root (paths relative to the repository)."""
    h = hashlib.sha256(); entries = []
    for base_rel in (rr, *extra):
        base = root / base_rel
        if not base.is_dir(): continue
        for p in sorted(x for x in base.rglob('*') if x.is_file() and '__pycache__' not in x.parts and '.pytest_cache' not in x.parts):
            rel = p.relative_to(root).as_posix()
            if base_rel == rr and not (p.suffix in TRACKED_SUFFIXES or p.name == 'py.typed'): continue
            h.update(rel.encode() + b'\0' + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b'\n')
            if base_rel == rr: entries.append(p.relative_to(base).as_posix())
    return h.hexdigest(), entries

def inventory(entries):
    def is_test(x): return 'tests' in PurePosixPath(x).parts
    return {
        'tracked_files': len(entries),
        'production_python_files': sum(x.endswith('.py') and not is_test(x) for x in entries),
        'test_python_files': sum(x.endswith('.py') and is_test(x) and PurePosixPath(x).name.startswith('test') for x in entries),
        'test_support_python_files': sum(x.endswith('.py') and is_test(x) and not PurePosixPath(x).name.startswith('test') for x in entries),
    }

def validate_manifest(root, m):
    e = []
    try:
        reject_command_surface(m, 'MAINTENANCE.json')
    except ContractError as x:
        e.append(str(x))
    if m.get('schema_version') != 4: e.append('MAINTENANCE.json schema_version must be integer 4')
    if m.get('subsystem') != 'scikitplot.visualkeras': e.append('MAINTENANCE.json subsystem must be scikitplot.visualkeras')
    for k in ('runtime_root','maintenance_root','skill'):
        try:
            p = root / safe_rel(m[k])
            if not p.exists(): e.append(f'required repository path does not exist: {m[k]}')
        except (KeyError, ContractError) as x:
            e.append(str(x))
    return e

def runtime_presence(root, m, inv):
    e = []; rc = m['runtime_contract']
    for rel in rc['required_files']:
        if not (root / safe_rel(rel)).is_file(): e.append(f'missing required runtime file {rel}')
    for k, want in rc['inventory'].items():
        if inv.get(k) != want: e.append(f'visualkeras facade/test {k} changed: expected {want}, got {inv.get(k)}; review ownership before blessing')
    return e

def facade_surface(root, m):
    """The facade only re-exports the vendored copy; its __all__ is the recorded public surface."""
    e = []; rc = m['runtime_contract']; p = root / safe_rel(rc['facade'])
    if not p.is_file(): return e
    tree = parse_python(p); want = list(rc['public_names'])
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            e.append(f'facade defines {n.name}: drawing logic belongs to the vendored copy or a patch, not the facade')
        elif isinstance(n, ast.ImportFrom):
            mod = '.' * n.level + (n.module or '')
            if mod not in ('..externals._visualkeras', '.._testing._pytesttester', '__future__'):
                e.append(f'facade imports {mod}: it may import only ..externals._visualkeras')
    exported = next((n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in n.targets)), None)
    names = [x.value for x in getattr(exported, 'elts', []) if isinstance(x, ast.Constant)]
    if sorted(names) != sorted(want):
        e.append(f'facade __all__ drifted: missing {sorted(set(want) - set(names))}, extra {sorted(set(names) - set(want))}')
    imported = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == 'externals._visualkeras' for a in n.names}
    for name in want:
        if name not in imported: e.append(f'facade exports {name} without importing it from the vendored copy')
    return e

def _vendor_check(root):
    import importlib.util
    path = root / 'tools/maint_tools/vendor_check.py'
    spec = importlib.util.spec_from_file_location('_vk_vendor_check', path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def vendor_lock(root, m):
    """The lock names the Makefile's pinned commit, and the tree still has the locked hash."""
    e = []; rc = m['runtime_contract']; vroot = root / safe_rel(rc['vendored_root'])
    try:
        lock = load_json(vroot / 'vendor.lock.json')
    except ContractError as x:
        return [str(x)]
    make = (root / safe_rel(rc['makefile'])).read_text(encoding='utf-8')
    target = re.search(r'^' + re.escape(rc['makefile_target']) + r':\n(.*?)(?:\n\S|\Z)', make, re.S | re.M)
    ref = re.search(r'--repo-ref "([^"]+)"', target.group(1)) if target else None
    if not ref: e.append(f"tools/Makefile has no '{rc['makefile_target']}' target with --repo-ref")
    elif ref.group(1) != lock.get('commit_hash'):
        e.append(f"vendored copy is commit {lock.get('commit_hash')}, but tools/Makefile pins {ref.group(1)}")
    if lock.get('tree_mode') == 'sha256-tree-v1':
        actual = _vendor_check(root).tree_hash(vroot)
        if actual != lock.get('tree_hash'):
            e.append('vendored tree hash differs from vendor.lock.json: an edit outside the patches (run make visualkeras, or add a patch)')
    return e

def patches(root, m):
    """Every patch under the patch root is in the vendored tree (reversed last first, on a copy)."""
    import shutil, tempfile
    e = []; rc = m['runtime_contract']; proot = root / safe_rel(rc['patch_root'])
    have = sorted(p.relative_to(proot).as_posix() for p in proot.rglob('*.patch')) if proot.is_dir() else []
    for need in rc['required_patches']:
        if need not in have: e.append(f'required patch missing: {need}')
    if not have: return e
    vc = _vendor_check(root)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / 'tree'; shutil.copytree(root / safe_rel(rc['vendored_root']), copy, ignore=shutil.ignore_patterns('__pycache__'))
        try:
            vc.reverse_patches(copy, proot)
        except RuntimeError as x:
            e.append(f'a patch is not in the vendored tree: {x}'.splitlines()[0])
    return e

def test_matrix(root, m):
    p = root / m['runtime_root'] / 'tests/conftest.py'
    if not p.is_file(): return []
    src = p.read_text(encoding='utf-8'); e = []
    # pytest never collects a test from conftest.py, so one there is dead.
    if re.search(r'^def test_', src, re.M):
        e.append('visualkeras conftest.py defines a test_ function (test_dummy_model), which pytest never collects')
    # Backend ids must go through _backend_params, which skips a missing library.
    if '"functional_model_tf"' in src and '_backend_params(' not in src:
        e.append('visualkeras tests schedule TensorFlow fixture variants even when HAS_TF is false; Keras-only environments error instead of skipping unavailable lanes')
    return e

def plane_checks(root, m):
    me = []; re = []; rr = root / m['runtime_root']
    for p in sorted(rr.rglob('*.py')):
        if '__pycache__' in p.parts: continue
        for line, name in imports(p):
            normalized = name.lstrip('.')
            if normalized.startswith('maintenances') or normalized.startswith('skills'):
                re.append(f'runtime plane violation: {p.relative_to(root)}:{line} imports {name}')
    mr = root / m['maintenance_root']
    for p in sorted(mr.rglob('*.py')):
        if '__pycache__' in p.parts: continue
        for line, name in imports(p):
            normalized = name.lstrip('.')
            if normalized == 'scikitplot.visualkeras' or normalized.startswith('scikitplot.visualkeras.'):
                me.append(f'maintenance plane violation: {p.relative_to(root)}:{line} imports runtime package instead of inspecting source')
    return me, re

def handoff(root, m):
    e = []
    for rel in m.get('read_order', []):
        try:
            p = root / safe_rel(rel)
            if not p.is_file(): e.append(f'read-order file is missing: {rel}')
        except ContractError as x:
            e.append(str(x))
    sp = root / m['skill']
    if not sp.is_file(): e.append('visualkeras maintainer skill is missing')
    elif len(sp.read_text(encoding='utf-8').split()) < 300: e.append('visualkeras maintainer skill is not substantive enough to hand off ownership safely')
    return e

def review_metadata(root, m):
    e = []; p = root / m['maintenance_root'] / 'REVIEW.json'
    try:
        d = load_json(p); reject_command_surface(d, 'REVIEW.json')
    except ContractError as x:
        return [str(x)]
    if d.get('schema_version') != 2: e.append('REVIEW.json schema_version must be 2')
    if d.get('subsystem') != m['subsystem']: e.append('REVIEW.json subsystem mismatch')
    for lane in d.get('lanes', []):
        for check in lane.get('checks', []):
            if check not in ALLOWED_REVIEW_CHECKS: e.append(f'REVIEW.json contains unknown check {check!r}')
    ids = {x.get('id') for x in d.get('known_findings', [])}
    for need in ('VKR-GRAPH-001','VKR-GRAPH-002','VKR-OPT-001','VKR-LAY-001','VKR-TEST-001'):
        if need not in ids: e.append(f'REVIEW.json lost known finding {need}')
    return e

def evidence(root, m, fp):
    e = []; p = root / m['maintenance_root'] / '_maintenance/EVIDENCE.json'
    try:
        ev = load_json(p); reject_command_surface(ev, 'EVIDENCE.json')
    except ContractError as x:
        return [str(x)]
    if ev.get('runtime_fingerprint') not in (fp, 'PENDING'):
        e.append(f'evidence runtime fingerprint drift: recorded {ev.get("runtime_fingerprint")}, actual {fp}')
    for gate, row in ev.get('gates', {}).items():
        if row.get('status') not in {'GREEN','RED','UNAVAILABLE','BLOCKED'}:
            e.append(f'evidence gate {gate!r} has invalid status')
        log = row.get('log')
        if log:
            lp = root / safe_rel(log)
            if not lp.is_file(): e.append(f'evidence log missing for {gate}: {log}')
            elif row.get('sha256') and hashlib.sha256(lp.read_bytes()).hexdigest() != row['sha256']:
                e.append(f'evidence log hash mismatch for {gate}')
    return e

def run_checks(root: Path):
    m = load_json(root/'maintenances/visualkeras/MAINTENANCE.json')
    rc = m['runtime_contract']
    fp, entries = fingerprint(root, m['runtime_root'], (rc['vendored_root'], rc['patch_root'])); inv = inventory(entries)
    maint = []; runtime = []
    maint += validate_manifest(root,m); maint += handoff(root,m); maint += review_metadata(root,m)
    mp, rp = plane_checks(root,m); maint += mp; runtime += rp
    runtime += runtime_presence(root,m,inv); runtime += facade_surface(root,m); runtime += vendor_lock(root,m); runtime += patches(root,m); runtime += test_matrix(root,m)
    maint += evidence(root,m,fp)
    return m, fp, inv, maint, runtime

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--json', action='store_true'); ap.add_argument('--update', action='store_true'); a = ap.parse_args(argv)
    try:
        root = discover_repo(Path(__file__)); m, fp, inv, me, re = run_checks(root)
        if a.update:
            # --update writes only the fingerprint, so drift does not block it.
            # A stale gate-log hash does not either: --update leaves it an
            # error, which area_evidence.py refresh clears by re-hashing the
            # logs it is given (its step 3 runs after this). Any other
            # maintenance or runtime error blocks --update.
            tolerated = ('evidence runtime fingerprint drift', 'evidence log hash mismatch')
            if [x for x in me if not x.startswith(tolerated)] or re:
                raise ContractError('--update refuses to bless a failing maintenance/runtime contract')
            p = root / m['maintenance_root'] / '_maintenance/EVIDENCE.json'; ev = load_json(p); ev['runtime_fingerprint'] = fp; p.write_text(json.dumps(ev,indent=2)+'\n',encoding='utf-8')
            m, fp, inv, me, re = run_checks(root)  # report the state just written
        payload = {'subsystem':m['subsystem'],'maintenance_status':'PASS' if not me else 'FAIL','runtime_status':'PASS' if not re else 'FAIL','maintenance_errors':me,'runtime_findings':re,'inventory':inv,'runtime_fingerprint':fp}
        print(json.dumps(payload,indent=2) if a.json else '\n'.join([f"maintenance: {payload['maintenance_status']}",f"runtime: {payload['runtime_status']}",*['- '+x for x in me+re]]))
        return 0 if not me else 2
    except ContractError as exc:
        payload={'maintenance_status':'FAIL','error':str(exc)}; print(json.dumps(payload,indent=2) if a.json else str(exc)); return 2

if __name__ == '__main__':
    raise SystemExit(main())
