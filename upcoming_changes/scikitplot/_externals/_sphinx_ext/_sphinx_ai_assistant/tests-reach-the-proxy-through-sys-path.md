---
title: "_sphinx_ai_assistant: 2 tests still load dev_proxy.py from its file path"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: 2 tests still load dev_proxy.py from its file path

## Summary

Since the proxy became one package (`_hf_spaces_proxy/_space/`), no test edits `sys.path` and no test loads a proxy module from its file. Of the twelve `import-by-file-path` sites this note listed, PR 1232 replaced eight with package imports (the extension `__init__.py` in four tests, a release gate, the model Space contract, and the unused bootstrap in `tests/conftest.py`, two sites) and recorded two as `isolation` (mutated proxy source; a copy of `tests/_paths.py` in a temporary checkout layout). Two remain, both loading a `dev_proxy.py` script: `tests/test_dev_proxy.py` and `tests/_integration/test_bounded_remote_response.py`.

## Why it matters

A module loaded from its file under a made-up name is a second copy: its module-level state and logger names are not the ones the code under test uses.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list import-by-file-path` lists the two `dev_proxy.py` loads under `tests/` as `ratchet` entries in `tools/maint_tools/import_resolution_policy.json`; `--list import-sys-path-edit` lists none under `tests/`.

## Root cause / current understanding

The tests were written when the extension, the proxy and the maintenance scripts had no shared package entry; each loaded what it needed by path.

## Expected behavior

Tests import by package name with relative imports. A site that must load a copy (mutated source, a script with no package) is an `isolation` entry in the import policy with its reason.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/`

## Constraints and non-goals

The `dev_proxy.py` loads wait for the dev proxies to be importable by package (`imports-not-resolved-by-package-name.md`).

## Edge cases to cover

- A module imported under both names in one process
- The installed wheel

## Proposed direction

When the dev proxies import by package name (`imports-not-resolved-by-package-name.md`), import `dev_proxy` by package in both tests. A dev proxy reads `HF_TOKEN` when it is imported, so a test that needs a fresh read reloads the package module (`importlib.reload`) rather than loading a second copy from the file.

## Verification / acceptance criteria

- `sweep_static.py --fail-on import-*` passes with no `ratchet` entry left under `tests/`
- The area suite passes in one process and in random order

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
