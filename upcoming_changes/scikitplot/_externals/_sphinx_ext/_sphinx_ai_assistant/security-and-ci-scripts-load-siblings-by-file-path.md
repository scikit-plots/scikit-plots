---
title: "_sphinx_ai_assistant: security/ and ci/ scripts load their siblings by file path (34 import sites)"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: security/ and ci/ scripts load their siblings by file path (34 import sites)

## Summary

The release-gate scripts under `_hf_spaces_proxy/security/` and the Redis chaos runner under `_hf_spaces_proxy/ci/` are run as files, so they have no package. To reach a sibling module each one first tries a relative import and, on failure, loads the sibling with `importlib.util.spec_from_file_location` or puts its folder on `sys.path`. `tools/maint_tools/import_resolution_policy.json` lists 34 such sites in 20 files: 13 `import-fallback-by-exception`, 13 `import-by-file-path`, 8 `import-sys-path-edit`.

## Why it matters

A sibling loaded from a file path gets a name the caller picks, so the same module can run twice in one process under two names, each with its own state. The fallback is chosen by catching `ImportError`/`ValueError`, so an error raised inside the sibling is replaced by the fallback's. These scripts produce release evidence, where a second identity or a hidden import error is costly.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list import-by-file-path` lists the `security/` sites; `--list import-fallback-by-exception` lists 13 under `security/`.
- `security/` and `ci/` have no `__init__.py`; the scripts are run as `python security/<name>.py`, some under `python -I`, which drops the working directory and `PYTHONPATH` from `sys.path`.
- `todo/lessons.md` (2026-10-02) records a relative import in a script-run module as a real failure.
- Related code exists: `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/anchor_archive_health.py`, `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/archive_native_status_evidence.py`, `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/audit_archive_retention.py`, `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/continue_archive_merkle_authority.py`.

## Root cause / current understanding

The scripts were written to run from a copied folder, before the package had a way to start them by name under `-I`.

## Expected behavior

Each script runs inside its package and imports its siblings relatively; no `spec_from_file_location` or `sys.path` edit remains in `security/` or `ci/`, or each one left is an `entry-point` entry in the import policy with its reason.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/ci/`
- the release-gate commands in `security/*_GUIDE.md`, `ci/README.md` and the reference CI files

## Constraints and non-goals

Needs the maintainer's approval before starting: it changes the release-gate commands. Release gates run under `python -I` (hermetic); a fix must keep that property. Keep replaced code as commented legacy with the reason and the condition to restore it.

## Edge cases to cover

- `python -I` (no working directory or PYTHONPATH on sys.path)
- A script imported by a test and also run as a file
- A sibling that raises at import (its error must surface, not the fallback's)
- The installed wheel (no `maintenances/`)

## Proposed direction

Make `security/` and `ci/` packages and start each script by module name. For the `-I` gates, choose one of: a single reviewed bootstrap that puts only the checkout root on `sys.path` before `runpy.run_module`, or running the gates from an installed copy. Then lower the policy counts with `sweep_static.py --write-import-policy`.

## Verification / acceptance criteria

- `sweep_static.py --fail-on import-*` passes with no `ratchet` entry left under `security/` or `ci/`
- Each release gate passes in a fresh process under `python -I`
- A sibling that raises at import makes the script fail with that error

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
