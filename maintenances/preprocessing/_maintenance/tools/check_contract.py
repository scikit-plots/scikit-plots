#!/usr/bin/env python3
from __future__ import annotations
import argparse, ast, hashlib, json
from pathlib import Path, PurePosixPath
class ContractError(RuntimeError): pass
FORBIDDEN_META_KEYS={'command','commands','cmd','shell','exec','executable'}
TRACKED_SUFFIXES={'.py','.pyi','.json','.md','.toml','.yaml','.typed'}
ALLOWED_REVIEW_CHECKS={'runtime_presence','api_surface','feature_identity','infrequent_semantics','parameter_validation','planes','handoff','inventory','evidence','tests','negative_probes','integration','release'}

def load_json(path:Path):
    def hook(pairs):
        out={}
        for k,v in pairs:
            if k in out: raise ContractError(f'duplicate JSON key {k!r} in {path}')
            out[k]=v
        return out
    try: return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=hook)
    except (OSError,json.JSONDecodeError) as exc: raise ContractError(f'cannot load {path}: {exc}') from exc

def reject_command_surface(obj,where='metadata'):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if str(k).lower() in FORBIDDEN_META_KEYS: raise ContractError(f'{where} contains unsupported executable field {k!r}')
            reject_command_surface(v,where)
    elif isinstance(obj,list):
        for v in obj: reject_command_surface(v,where)

def discover_repo(start:Path)->Path:
    r=start.resolve()
    for c in [r,*r.parents]:
        if all((c/n).is_dir() for n in ('scikitplot','maintenances','plugins')): return c
    raise ContractError('could not locate wide repository root containing scikitplot/, maintenances/, and plugins/')

def safe_rel(value:str)->str:
    if not isinstance(value,str) or not value or '\\' in value or '\x00' in value: raise ContractError(f'unsafe repository path {value!r}')
    p=PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or '.' in p.parts or '//' in value: raise ContractError(f'unsafe repository path {value!r}')
    return value

def parse_python(path:Path):
    try: return ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    except (OSError,SyntaxError) as exc: raise ContractError(f'cannot parse {path}: {exc}') from exc

def top_symbols(path:Path):
    out=set()
    for n in parse_python(path).body:
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)): out.add(n.name)
        elif isinstance(n,(ast.Assign,ast.AnnAssign)):
            ts=n.targets if isinstance(n,ast.Assign) else [n.target]
            for t in ts:
                if isinstance(t,ast.Name): out.add(t.id)
    return out

def imports(path:Path):
    out=[]
    for n in parse_python(path).body:
        if isinstance(n,ast.Import): out += [(n.lineno,a.name) for a in n.names]
        elif isinstance(n,ast.ImportFrom): out.append((n.lineno,'.'*n.level+(n.module or '')))
    return out

def tracked(root:Path,rr:str):
    base=root/rr
    return [p for p in sorted(base.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and (p.suffix in TRACKED_SUFFIXES or p.name=='py.typed')]

def fingerprint(root:Path,rr:str):
    base=root/rr; h=hashlib.sha256(); entries=[]
    for p in tracked(root,rr):
        rel=p.relative_to(base).as_posix(); d=hashlib.sha256(p.read_bytes()).hexdigest(); h.update(rel.encode()+b'\0'+d.encode()+b'\n'); entries.append(rel)
    return h.hexdigest(),entries

def inventory(entries):
    def is_test(x): return 'tests' in PurePosixPath(x).parts
    return {'tracked_files':len(entries),'production_python_files':sum(x.endswith('.py') and not is_test(x) for x in entries),'test_python_files':sum(x.endswith('.py') and is_test(x) and PurePosixPath(x).name.startswith('test') for x in entries),'test_support_python_files':sum(x.endswith('.py') and is_test(x) and not PurePosixPath(x).name.startswith('test') for x in entries)}

def validate_manifest(root,m):
    e=[]
    try: reject_command_surface(m,'MAINTENANCE.json')
    except ContractError as x: e.append(str(x))
    if m.get('schema_version')!=4: e.append('MAINTENANCE.json schema_version must be integer 4')
    if m.get('subsystem')!='scikitplot.preprocessing': e.append('MAINTENANCE.json subsystem must be scikitplot.preprocessing')
    for k in ('runtime_root','maintenance_root','skill'):
        try:
            p=root/safe_rel(m[k])
            if not p.exists(): e.append(f'required repository path does not exist: {m[k]}')
        except (KeyError,ContractError) as x: e.append(str(x))
    return e

def runtime_presence(root,m,inv):
    e=[]
    for rel in m['runtime_contract']['required_files']:
        if not (root/safe_rel(rel)).is_file(): e.append(f'missing required runtime file {rel}')
    # Expected sizes come from the manifest, so a new module is a reviewed
    # one-line MAINTENANCE.json change rather than an edit to this checker.
    rc=m['runtime_contract']; n_req=len(rc['required_files']); n_test=len(rc['test_files'])
    if inv['tracked_files']!=n_req: e.append(f'preprocessing tracked runtime/test surface changed ({inv["tracked_files"]} files, manifest lists {n_req}); review ownership before blessing inventory')
    if inv['production_python_files']!=2: e.append('preprocessing production Python surface changed; expected __init__.py + _encoders.py')
    if inv['test_python_files']!=n_test: e.append(f'preprocessing focused test surface changed ({inv["test_python_files"]} test modules, manifest lists {n_test})')
    if inv['test_support_python_files']!=2: e.append('preprocessing test support surface changed; expected tests/__init__.py + _helpers.py')
    return e

def api_surface(root,m):
    e=[]
    for rel,syms in m['runtime_contract']['required_symbols'].items():
        if not (root/rel).is_file():
            continue
        have=top_symbols(root/rel)
        for s in syms:
            if s not in have: e.append(f'{rel} is missing required top-level symbol {s}')
    init_path=root/m['runtime_root']/'__init__.py'
    if not init_path.is_file(): return e
    init=init_path.read_text(encoding='utf-8')
    for marker in ('from . import _encoders','from ._encoders import *','__all__ += _encoders.__all__'):
        if marker not in init: e.append(f'top-level preprocessing API aggregation marker {marker!r} disappeared')
    enc_path=root/m['runtime_root']/'_encoders.py'
    if not enc_path.is_file(): return e
    src=enc_path.read_text(encoding='utf-8')
    for marker in ('"DummyCodeEncoder"','"GetDummies"'):
        if marker not in src: e.append(f'_encoders.__all__ lost {marker}')
    return e

def _class(tree,name):
    for n in tree.body:
        if isinstance(n,ast.ClassDef) and n.name==name: return n
    return None

def _method(cls,name):
    if cls is None: return None
    for n in cls.body:
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name: return n
    return None

def _self_attrs(node):
    return {n.attr for n in ast.walk(node) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='self'}

def _self_calls(node):
    return {n.func.attr for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='self'}

def feature_identity_contract(root,m):
    """PRE-DCE-001: the output layout is keyed per input feature."""
    p=root/m['runtime_root']/'_encoders.py'; e=[]
    if not p.is_file(): return e
    tree=parse_python(p); cls=_class(tree,'DummyCodeEncoder'); fn=_method(cls,'_build_cache')
    if fn is None: return ['DummyCodeEncoder._build_cache is missing']
    # Anti-pattern: one dict over a flattened category list loses feature identity.
    flattened={t.id for n in ast.walk(fn) if isinstance(n,ast.Assign) and isinstance(n.value,ast.ListComp) and len(n.value.generators)>1 for t in n.targets if isinstance(t,ast.Name)}
    for n in ast.walk(fn):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='zip' and n.args and isinstance(n.args[0],ast.Name) and (n.args[0].id in flattened or n.args[0].id=='categories_flat_'):
            e.append('DummyCodeEncoder _build_cache keys the global encoding map by raw category only; feature-local identity can collapse across columns')
    loops_per_feature=any(isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='enumerate' and 'categories_' in _self_attrs(n.iter) for n in ast.walk(fn))
    if not loops_per_feature and not e:
        e.append('DummyCodeEncoder _build_cache does not build one category map per input feature (enumerate(self.categories_...)); feature-local identity is not guaranteed')
    return e

def infrequent_semantics(root,m):
    """PRE-DCE-002: grouping and drop are applied once, by the layout owner."""
    p=root/m['runtime_root']/'_encoders.py'; e=[]
    if not p.is_file(): return e
    tree=parse_python(p); cls=_class(tree,'DummyCodeEncoder')
    cache=_method(cls,'_build_cache'); tr=_method(cls,'_transform'); pub=_method(cls,'transform'); dec=_method(cls,'_decode_rows')
    if tr is None: return ['DummyCodeEncoder._transform is missing']
    missing=[a for a in ('_default_to_infrequent_mappings','_drop_idx_after_grouping') if cache is None or a not in _self_attrs(cache)]
    if missing or '_build_cache' not in _self_calls(tr):
        e.append('DummyCodeEncoder _transform has no live infrequent-category mapping/application call; fitted grouping metadata can diverge from the returned matrix'+(f' (_build_cache ignores {", ".join(missing)})' if missing else ''))
    if '_infrequent_output_column' not in _self_calls(tr):
        e.append("DummyCodeEncoder _transform does not route unknown labels to the infrequent column; handle_unknown='infrequent_if_exist' would behave like 'ignore'")
    if pub is not None and '_drop_idx_after_grouping' in _self_attrs(pub):
        e.append('DummyCodeEncoder.transform re-applies drop after _transform; drop must have a single owner (the layout) or column offsets diverge under infrequent grouping')
    if dec is None or '_compute_transformed_categories' not in _self_calls(dec):
        e.append('DummyCodeEncoder inverse decoding does not use _compute_transformed_categories; decoded labels can disagree with get_feature_names_out under drop or grouping')
    return e

def _references_self_attr(node,attr):
    return any(isinstance(n,ast.Attribute) and n.attr==attr and isinstance(n.value,ast.Name) and n.value.id=='self' for n in ast.walk(node))

def _decorated_fit_context(fn):
    for d in fn.decorator_list:
        target=d.func if isinstance(d,ast.Call) else d
        if (isinstance(target,ast.Name) and target.id=='_fit_context') or (isinstance(target,ast.Attribute) and target.attr=='_fit_context'): return True
    return False

def parameter_validation(root,m):
    """PRE-GD-001: GetDummies parameters are validated when fit runs."""
    p=root/m['runtime_root']/'_encoders.py'; e=[]
    if not p.is_file(): return e
    tree=parse_python(p); cls=_class(tree,'GetDummies')
    if cls is None: return ['GetDummies class is missing']
    constraints=None
    for n in cls.body:
        targets=n.targets if isinstance(n,ast.Assign) else [n.target] if isinstance(n,ast.AnnAssign) else []
        if any(isinstance(t,ast.Name) and t.id=='_parameter_constraints' for t in targets) and isinstance(n.value,ast.Dict): constraints=n.value
    keys={k.value for k in constraints.keys if isinstance(k,ast.Constant)} if constraints is not None else set()
    fit=_method(cls,'fit'); explicit=False
    if fit is not None and _references_self_attr(fit,'handle_unknown'):
        explicit=any(isinstance(n,ast.Raise) for n in ast.walk(fit))
    wired='handle_unknown' in keys and fit is not None and _decorated_fit_context(fit)
    if not wired and not explicit:
        e.append('GetDummies has no fit-time/sklearn-style validation for documented handle_unknown values; unsupported modes can silently behave like ignore'+(' (_parameter_constraints exists but fit is not decorated with _fit_context, so it is never checked)' if 'handle_unknown' in keys else ''))
    return e

def plane_checks(root,m):
    maint=[]; runtime=[]; rr=root/m['runtime_root']
    for p in sorted(rr.rglob('*.py')):
        if '__pycache__' in p.parts: continue
        for line,name in imports(p):
            plain=name.lstrip('.')
            if plain=='maintenances' or plain.startswith('maintenances.') or plain=='skills' or plain.startswith('skills.'):
                runtime.append(f'runtime plane violation {p.relative_to(rr)}:{line}: {name}')
        # Project rule: inside the package, other scikitplot modules are
        # imported relatively (also inside functions), so the package works
        # under any import name and in stand-ins.
        for n in ast.walk(parse_python(p)):
            names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module or ''] if isinstance(n,ast.ImportFrom) and n.level==0 else []
            for name in names:
                if name=='scikitplot' or name.startswith('scikitplot.'):
                    runtime.append(f'absolute scikitplot import {p.relative_to(rr)}:{n.lineno}: {name} (use a relative import)')
    live=root/m['maintenance_root']/'_maintenance'
    for p in sorted(live.rglob('*.py')):
        for line,name in imports(p):
            plain=name.lstrip('.')
            if plain=='scikitplot.preprocessing' or plain.startswith('scikitplot.preprocessing.'):
                maint.append(f'maintenance plane imports runtime {p.relative_to(root)}:{line}: {name}')
    return maint,runtime

def handoff(root,m):
    e=[]
    for rel in m.get('read_order',[]):
        if not (root/safe_rel(rel)).is_file(): e.append(f'read-order file is missing: {rel}')
    skill=root/safe_rel(m['skill']); text=skill.read_text(encoding='utf-8') if skill.is_file() else ''
    if not text.startswith('---\n') or len(text.splitlines())<80: e.append('skill must be a substantive SKILL.md with YAML frontmatter')
    for marker in ('Feature identity','Infrequent categories','Validate documented parameter domains','Sklearn integration','Test isolation claims','Release remains blocked'):
        if marker not in text: e.append(f'skill is missing maintainer marker {marker!r}')
    return e

def review_metadata(root,m):
    e=[]; p=root/m['maintenance_root']/'REVIEW.json'
    try: r=load_json(p); reject_command_surface(r,'REVIEW.json')
    except ContractError as x: return [str(x)]
    if r.get('subsystem')!='scikitplot.preprocessing': e.append('REVIEW.json subsystem mismatch')
    for lane in r.get('lanes',[]):
        for c in lane.get('checks',[]):
            if c not in ALLOWED_REVIEW_CHECKS: e.append(f'REVIEW.json uses unknown check {c!r}')
    ids={x.get('id') for x in r.get('known_findings',[])}
    for need in ('PRE-DCE-001','PRE-DCE-002','PRE-GD-001','PRE-TEST-001'):
        if need not in ids: e.append(f'REVIEW.json lost known finding {need}')
    return e

def evidence(root,m,fp):
    e=[]; p=root/m['maintenance_root']/'_maintenance/EVIDENCE.json'
    try: ev=load_json(p); reject_command_surface(ev,'EVIDENCE.json')
    except ContractError as x: return [str(x)]
    if ev.get('runtime_fingerprint') not in (fp,'PENDING'): e.append(f'evidence runtime fingerprint drift: recorded {ev.get("runtime_fingerprint")}, actual {fp}')
    for gate,row in ev.get('gates',{}).items():
        if row.get('status') not in {'GREEN','RED','UNAVAILABLE','BLOCKED'}: e.append(f'evidence gate {gate!r} has invalid status')
        log=row.get('log')
        if log:
            lp=root/safe_rel(log)
            if not lp.is_file(): e.append(f'evidence log missing for {gate}: {log}')
            elif row.get('sha256') and hashlib.sha256(lp.read_bytes()).hexdigest()!=row['sha256']: e.append(f'evidence log hash mismatch for {gate}')
    return e

def run_checks(root:Path):
    m=load_json(root/'maintenances/preprocessing/MAINTENANCE.json'); fp,entries=fingerprint(root,m['runtime_root']); inv=inventory(entries)
    maint=[]; runtime=[]
    maint += validate_manifest(root,m); maint += handoff(root,m); maint += review_metadata(root,m)
    mp,rp=plane_checks(root,m); maint += mp; runtime += rp
    runtime += runtime_presence(root,m,inv); runtime += api_surface(root,m); runtime += feature_identity_contract(root,m); runtime += infrequent_semantics(root,m); runtime += parameter_validation(root,m)
    maint += evidence(root,m,fp)
    return m,fp,inv,maint,runtime

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--json',action='store_true'); ap.add_argument('--update',action='store_true'); a=ap.parse_args(argv)
    try:
        root=discover_repo(Path(__file__)); m,fp,inv,me,re=run_checks(root)
        if a.update:
            # The fingerprint drift is what --update repairs, so it alone does
            # not block it; any other maintenance or runtime error does.
            if [x for x in me if not x.startswith('evidence runtime fingerprint drift')] or re:
                raise ContractError('--update refuses to bless a failing maintenance/runtime contract')
            p=root/m['maintenance_root']/'_maintenance/EVIDENCE.json'; ev=load_json(p); ev['runtime_fingerprint']=fp; p.write_text(json.dumps(ev,indent=2)+'\n',encoding='utf-8')
        payload={'subsystem':m['subsystem'],'maintenance_status':'PASS' if not me else 'FAIL','runtime_status':'PASS' if not re else 'FAIL','maintenance_errors':me,'runtime_findings':re,'inventory':inv,'runtime_fingerprint':fp}
        print(json.dumps(payload,indent=2) if a.json else '\n'.join([f"maintenance: {payload['maintenance_status']}",f"runtime: {payload['runtime_status']}",*['- '+x for x in me+re]]))
        return 0 if not me else 2
    except ContractError as exc:
        payload={'maintenance_status':'FAIL','error':str(exc)}; print(json.dumps(payload,indent=2) if a.json else str(exc)); return 2
if __name__=='__main__': raise SystemExit(main())
