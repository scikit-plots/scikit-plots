---
title: "_sphinx_ai_assistant: the proxy's release gates ship in the wheel and sit beside the Space it deploys"
status: open
kind: "packaging"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Handoff item 'ask whether the release-gate code should ship in the wheel'; review of PR 1233 (2026-12-20)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "other"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the proxy's release gates ship in the wheel and sit beside the Space it deploys

## Summary

`_hf_spaces_proxy/security/` (29 modules, 22 policy files, about 1.5 MB),
`_hf_spaces_proxy/ci/` (6 files), `_hf_spaces_proxy/gate.py` and
`docker-compose.hardened.reference.yml` are tools a maintainer runs to
verify and publish a Space release. They live inside the package that the
library wheel installs and that the operator uploads, next to the files the
Space runs (`app.py`, `_space/`, `_dataset/`, `Dockerfile`).

## Why it matters

- The wheel installs 1.5 MB of release tooling that no library code imports.
  The root install rule excludes only `js`, so moving the tooling under
  `tests/` would not keep it out.
- An operator looking at the proxy folder sees deploy files and maintainer
  tooling mixed together. What they must upload is not visible at a glance.
- The gates' guides already live in the maintenance plane
  (`maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/`,
  since PR 1214), apart from the code they describe.

## Current evidence

- `grep` over `_space/`, `app.py`, the extension `__init__.py` and `_static/`:
  nothing imports `security` or `ci`.
- `meson.build`: `install_subdir('scikitplot', ..., exclude_directories: ['js'])`.
- The image already leaves them out: the Dockerfile copies only
  `requirements.lock`, `_space`, `_dataset` and `app.py`, and
  `tests/_hf_spaces_proxy/test___init__.py` asserts it.
- Coupling to the runtime folder:
  - 26 of the 35 gate files locate things relative to their own file
    (`HERE.parent`, `HERE.parents[1]`, `parents[6]`, and
    `source_tree.EXTENSION_ROOT` used 13 times);
  - three import Space code relatively: `security/release_subjects.py`
    and `security/probe_redis_authority.py` (`.._space._utils`), and
    `ci/redis_chaos_attestation.py`;
  - `gate.py` registers the proxy folder as the package `_hf_spaces_proxy`.
- Scale of a move: 32 gate test files, 7 other test files that import a gate,
  11 mutation specs and 10 guides that show `python -I gate.py security.<gate>`.

## Root cause / current understanding

The gates were written inside the proxy folder when it was a flat collection
of scripts. Each one found the runtime files (`Dockerfile`, `_space/`, the
extension tree) by walking up from its own path. Nothing separates what a
maintainer runs from what the Space runs, so the tooling travels with every
copy of the proxy.

## Expected behavior

- The proxy folder holds only the deploy unit: `README.md`, `Dockerfile`,
  `.dockerignore`, `requirements.txt`, `requirements.lock`, `app.py`,
  `_space/` and `_dataset/`.
- The release tooling, its policies, its tests and its guides live together
  in the maintenance plane, which is not installed.
- Every gate keeps its behaviour, its exit codes and its JSON output (PR 1226).

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/{security,ci}/`, `gate.py`, `docker-compose.hardened.reference.yml`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/_hf_spaces_proxy/{security,ci}/` and the 7 other tests that import a gate
- `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/`
- `tools/maint_tools/mutations/*.json` (11 specs), `tools/maint_tools/import_resolution_policy.json`, `tools/maint_tools/submodule_layout_policy.json`
- Both areas' records (`area_evidence.py refresh`)

## Constraints and non-goals

- The Docker files and `requirements*` stay at the Space root: Hugging Face
  builds from the root `Dockerfile`, and Docker reads `.dockerignore` from the
  build-context root.
- Gates must still run under `python -I` with no `sys.path` edits
  (Rule 143), and must still import the Space code they check as the same
  modules the Space runs, not as copies.
- No change to any gate's verification logic.

## Edge cases to cover

- A gate run from a source checkout, and from a checkout without the
  maintenance plane: the gate is unavailable and says so.
- Release evidence computed before and after the move: the runtime-source
  digest must not change, because the deployed files are unchanged.
- Windows paths, and `python -I` with a clean environment.

## Proposed direction

1. **Bootstrap with one package and two folders.** `gate.py` moves to the
   maintenance plane. It registers `_hf_spaces_proxy` as a package whose
   `__path__` lists two folders: the maintenance folder, which holds
   `security/` and `ci/`, and the runtime proxy folder, which holds `_space/`.
   The gates' relative imports (`.._space…`, siblings) then keep working
   unchanged, and `_space` is loaded from the runtime folder, so it stays one
   copy.
2. **One root for runtime paths.** Replace each `HERE`-relative runtime path
   with one function, `runtime_root()`, which reads the location of the
   registered package's runtime folder. Policy files stay next to their gate.
3. **Move in steps, one pull request each:**
   - the bootstrap and `runtime_root()`, with the gates still in place;
   - `ci/` and the compose reference;
   - `security/`, its policies and its tests, into
     `maintenances/.../_hf_spaces_proxy/` beside the guides, with the guides'
     commands updated;
   - remove what is left in the proxy and update the layout and install
     tests.
4. The gate tests move with the gates and run in CI as maintenance-plane
   tests (`maintenances/**/_maintenance/tests`, which CI finds at run time).

## Progress

- Step 1, one root for runtime paths: done in PR 1236
  (`security/_runtime.py`: `proxy_root`, `extension_root`, `import_root`).
- Step 2, the bootstrap: done in PR 1239. `gate.py` lives in
  `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/`
  and registers `_hf_spaces_proxy` with `__path__ == [runtime, maintenance]`,
  refusing a module name present in both folders. Its tests are in
  `maintenances/.../_sphinx_ai_assistant/_maintenance/tests/test_gate.py`
  (standard library only); "every real gate starts through it" is checked in
  `tests/_hf_spaces_proxy/test___init__.py`.
- Next: move `ci/` and the compose reference into the maintenance folder,
  then `security/`.

## Verification / acceptance criteria

- `{p.name for p in _hf_spaces_proxy.iterdir()}` is exactly the deploy unit
  listed under *Expected behavior*, as asserted by
  `tests/_hf_spaces_proxy/test___init__.py`.
- A wheel built from the branch contains no `security/`, `ci/` or `gate.py`.
- Every gate test passes from its new place, and the 11 mutation specs are
  re-anchored and still kill every mutant.
- The runtime-source digest of an unchanged tree is the same before and after
  the move.
- `sweep_static.py --fail-on import-*` passes. The sweep reads only
  `scikitplot/`, so the moved bootstrap needs no `entry-point` entry; its
  path-based load is held by its own tests
  (`maintenances/.../_maintenance/tests/test_gate.py`) and a mutation spec.

## Documentation impact

The 10 guides that show `python -I gate.py security.<gate>` change to the new
location; the proxy README's file table loses the tooling rows.

## Release-note promotion

Required: `scikitplot._externals._sphinx_ext._sphinx_ai_assistant` /
`other`, one bullet: the release tooling no longer ships in the wheel or the
proxy folder.
