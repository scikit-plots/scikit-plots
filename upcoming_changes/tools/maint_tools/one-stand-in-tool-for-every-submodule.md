---
title: "maint_tools: cleanprompt keeps its own stand-in builder beside submodule_check.py"
status: open
kind: "other"
area: "tools/maint_tools"
discovered_during: "Adding tools/maint_tools/submodule_check.py (rank_bm25 helper scripts)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# maint_tools: cleanprompt keeps its own stand-in builder beside submodule_check.py

## Summary

`maintenances/cleanprompt/_maintenance/tools/standin.py` builds a stand-in parent for cleanprompt only (it copies `cleanprompt` and `_testing` and writes a `pytest.ini` turning warnings into errors). `tools/maint_tools/submodule_check.py standin` does the same for any submodule. Two builders of one thing can drift apart.

## Why it matters

Rule 173: extend an existing helper before adding one. A fix to how stand-ins are built (a cache, a marker, an isolation flag) lands in one and not the other.

## Current evidence

- `maintenances/cleanprompt/_maintenance/tools/standin.py` (marker `.cleanprompt-standin`).
- `tools/maint_tools/submodule_check.py` (marker `.scikitplot-standin`).
- `.claude/new-chat-template.md` section 5 names both.

## Root cause / current understanding

The generic tool was added later; folding cleanprompt's in would have touched cleanprompt's records and docs, outside that change.

## Expected behavior

One builder. cleanprompt's command becomes a thin call of `submodule_check.py standin cleanprompt DEST --with _testing` plus its warnings-as-errors setting, or is removed with every reference updated.

## Affected paths and ownership

- `maintenances/cleanprompt/_maintenance/tools/standin.py` and its references
- `tools/maint_tools/submodule_check.py` (a `--filterwarnings-error` option or equivalent)

## Constraints and non-goals

cleanprompt's Python 3.8 run must keep turning warnings into errors.

## Edge cases to cover

- An existing `.cleanprompt-standin` directory: refused or recognised, explicitly.

## Proposed direction

Add the warnings option to `submodule_check.py`, then make cleanprompt's tool call it.

## Verification / acceptance criteria

cleanprompt's suite on Python 3.8 through the shared tool gives the same result as before.

## Documentation impact

`.claude/new-chat-template.md` section 5; `maintenances/cleanprompt/MAINTAINING.md`.

## Release-note promotion

Not required (maintenance tooling).
