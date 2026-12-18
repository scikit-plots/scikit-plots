---
title: "_sphinx_ai_assistant: tests/_paths.py exports SKILL_ROOT for a folder that no longer exists"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: tests/_paths.py exports SKILL_ROOT for a folder that no longer exists

## Summary

`tests/_paths.py` resolves `SKILL_ROOT` to `skills/scikitplot-sphinx-ai-assistant-dev` under the repository root. That folder is gone (the skill lives under `plugins/scikitplot-dev/skills/`), and no test reads `SKILL_ROOT`.

## Why it matters

A future test that uses it gets a path that does not exist and fails for the wrong reason.

## Current evidence

- `grep -rn SKILL_ROOT` in the area finds only `tests/_paths.py`.
- `ls skills/` in a checkout: no such folder.
- Checked by hand on main: no reader of `SKILL_ROOT` outside `tests/_paths.py`.

## Root cause / current understanding

The skill moved; the export was not updated or removed.

## Expected behavior

`_paths.py` exports only paths that exist, or `SKILL_ROOT` points at the skill's current folder.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/_paths.py`

## Constraints and non-goals

Per the maintainer's rule, unused code is kept as commented legacy with the reason and the condition to restore it, not deleted.

## Edge cases to cover

- The installed wheel (no repository plane: the name skips)

## Proposed direction

Comment `SKILL_ROOT` out as legacy (reason: unused, folder moved; restore when a test needs the skill), or repoint it at `plugins/scikitplot-dev/skills/scikitplot-sphinx-ai-assistant-dev`.

## Verification / acceptance criteria

- A test that every exported repository path exists in a checkout

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
