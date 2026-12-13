---
title: "_sphinx_ai_assistant: tests reach the proxy by editing sys.path or loading files by path (42 sites)"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: tests reach the proxy by editing sys.path or loading files by path (42 sites)

## Summary

Tests that exercise the HF Spaces proxy as it runs in Docker put the proxy folder on `sys.path` (26 sites) or load modules from file paths (16 sites), across 41 test files. In those processes the proxy's modules can be imported both as `_utils.x` (flat, as in Docker) and as `scikitplot._externals...._hf_spaces_proxy._utils.x` (package), giving two copies of their state.

## Why it matters

A test can pass against one copy while the code path it means to cover uses the other; module-level state (rate limiters, registries, caches) is then not the state under test.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list import-sys-path-edit` lists 26 test sites such as `tests/_hf_spaces_proxy/_utils/test__rate_limit.py`: `sys.path.insert(0, str(PROXY))`.
- `tests/_hf_spaces_proxy/_utils/test__zip_workspace.py` imports `from _utils import _zip_workspace` after editing `sys.path`; its logger is `_utils._zip_workspace`, not the package name.
- Checked by hand: 26 `import-sys-path-edit` and 16 `import-by-file-path` sites under `tests/` in `tools/maint_tools/import_resolution_policy.json`.

## Root cause / current understanding

The Docker image copies the proxy flat (`_utils`, `_providers`, `app.py` at the top), so tests copied that layout to test what runs in production.

## Expected behavior

Tests import the proxy by package name with relative imports; a test that must check the flat Docker layout does so in a fresh process and is an `isolation` entry in the import policy with its reason.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/_hf_spaces_proxy/`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/_integration/`

## Constraints and non-goals

Depends on `imports-not-resolved-by-package-name.md` (the proxy as a package in Docker); do that first, or the flat-layout tests lose what they protect.

## Edge cases to cover

- A module imported under both names in one process
- Tests that run the proxy app in a subprocess
- The installed wheel

## Proposed direction

After the Docker package layout lands, replace each `sys.path.insert` + flat import with a relative import, move any test that must check the flat layout to a fresh-process test, and lower the policy counts.

## Verification / acceptance criteria

- `sweep_static.py --fail-on import-*` passes with no `ratchet` entry left under `tests/`
- The area suite passes in one process and in random order

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
