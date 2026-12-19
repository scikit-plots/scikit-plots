---
title: "_sphinx_ai_assistant: 12 tests still load a module from its file path"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: 12 tests still load a module from its file path

## Summary

Since the proxy became one package (`_hf_spaces_proxy/_space/`), no test edits `sys.path` and no test loads a proxy module from its file. Twelve `import-by-file-path` sites remain in 11 test files; they load other modules: the extension `__init__.py` (4), the two `dev_proxy.py` scripts (2), `tests/_paths.py` (1), a release script (1), the model Space contract (1), the `_static` package and the extension itself in `tests/conftest.py` (2) and mutated proxy source (1).

## Why it matters

A module loaded from its file under a made-up name is a second copy: its module-level state and logger names are not the ones the code under test uses.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list import-by-file-path` lists the 12 sites under `tests/`; `--list import-sys-path-edit` lists none.
- `tests/_architecture/test_logging_privacy_mutations.py` loads deliberately mutated proxy source; that one is an isolation by design.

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

Replace each extension `__init__.py` load with a package import; record the mutated-source and script loads as `isolation`; lower the policy counts.

## Verification / acceptance criteria

- `sweep_static.py --fail-on import-*` passes with no `ratchet` entry left under `tests/`
- The area suite passes in one process and in random order

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
