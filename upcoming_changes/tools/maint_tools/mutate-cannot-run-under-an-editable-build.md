---
title: "maint_tools: submodule_check.py package mode cannot run _externals tests"
status: open
kind: "other"
area: "tools/maint_tools"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# maint_tools: submodule_check.py package mode cannot run _externals tests

## Summary

In `package` mode the runner always adds `scikitplot/<package>/tests`, which does not exist for `_externals`, so the run collects nothing.

Narrowed: the editable-install half (the copy's `scikitplot` shadowed by the editable import hook) is fixed; `mutate`, `standin --run` and `lanes --run` now refuse such an interpreter up front, naming `--python` or `--run`.

## Why it matters

An `_externals` area cannot use a stand-in (package mode, with its `with` list and minimal parent); its specs must use `tests` mode on a full checkout copy, with `--noconftest`, which hides conftest-provided fixtures.

## Current evidence

- PRs 1176-1179: specs ran only with `--python <venv with the wheel installed>` and `--noconftest`.
- Related code exists: `tools/maint_tools/submodule_check.py`.

## Root cause / current understanding

Package mode assumes a `tests` folder per package.

## Expected behavior

Package mode accepts the test paths a spec names.

## Affected paths and ownership

- `tools/maint_tools/submodule_check.py`

## Constraints and non-goals

No new dependency; keep the copy isolated from the checkout.

## Edge cases to cover

- A test path that does not exist under `scikitplot/<package>` (refuse, do not collect nothing)
- A test path that escapes the package (`..`, absolute)

## Proposed direction

Let package mode take its test paths from the spec (relative to `scikitplot/<package>`, default `tests`) instead of always adding `scikitplot/<package>/tests`.

## Verification / acceptance criteria

- A test for each mode on a stand-in tree

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
