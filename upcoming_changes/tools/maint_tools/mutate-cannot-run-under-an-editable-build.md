---
title: "maint_tools: submodule_check.py mutate cannot run tests under an editable build, nor package mode for _externals"
status: open
kind: "other"
area: "tools/maint_tools"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# maint_tools: submodule_check.py mutate cannot run tests under an editable build, nor package mode for _externals

## Summary

`submodule_check.py mutate` in `tests` mode copies the checkout and runs pytest there. Under a meson-python editable install the editable import hook claims `scikitplot` before the copy, so pytest fails with an import-path mismatch and no mutation can run. In `package` mode the runner always adds `scikitplot/<package>/tests`, which does not exist for `_externals`, so the run collects nothing.

## Why it matters

The required mutation step needs a second, non-editable interpreter, and the area's test-system specs must use `--noconftest`, which hides conftest-provided fixtures.

## Current evidence

- PRs 1176-1179: specs ran only with `--python <venv with the wheel installed>` and `--noconftest`.
- Under the editable venv: `ImportPathMismatchError` on `scikitplot.conftest` in the copy.
- Related code exists: `tools/maint_tools/submodule_check.py`.

## Root cause / current understanding

The copied tree and the editable install both claim the name `scikitplot`; package mode assumes a `tests` folder per package.

## Expected behavior

`mutate` runs against the copy under any interpreter, or refuses up front with the reason; package mode accepts the test paths a spec names.

## Affected paths and ownership

- `tools/maint_tools/submodule_check.py`

## Constraints and non-goals

No new dependency; keep the copy isolated from the checkout.

## Edge cases to cover

- Editable install
- Regular install of an older version
- No install

## Proposed direction

Detect a meson-python editable finder for `scikitplot` and refuse with a message naming `--python`; let package mode take `tests` from the spec instead of adding `scikitplot/<package>/tests`.

## Verification / acceptance criteria

- A test for each mode on a stand-in tree

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
