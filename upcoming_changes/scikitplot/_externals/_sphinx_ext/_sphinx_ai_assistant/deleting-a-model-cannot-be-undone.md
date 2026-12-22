---
title: "_sphinx_ai_assistant: one press deletes a model, and one deletes all of them"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: one press deletes a model, and one deletes all of them

## Summary

**Delete** in the model list and **Revert** below it act at once. Nothing asks, nothing is said, nothing brings it back.

## Why it matters

Loses work: a model of the reader has up to eight fields and own metadata. A second press on a phone, where the menu entry stands under the finger, is enough.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

- **Delete** (a flame) on a model the reader added: the row is gone, and so is its entry in `ai-assistant-custom-models`. No message.
- **Revert** with two own models: both are gone. Its tooltip says "discard local model edits", not that models are deleted.
- **Delete** on a model of the site only hides it in this browser. The word is the same, only the tooltip says "Hide". The one way back is **Revert**, which deletes the reader's own models as well.

## Root cause / current understanding

The handlers call `_MODEL_STORE.removeModel`, `hideBuiltin` and `resetToCompiled` without a step in between.

## Expected behavior

Nothing the reader typed is lost by one press (`UI_DESIGN.md`, rule 7), and a button names its result (rule 1).

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildModelSheet` (`removeBtn`), `_appendModelCustomSection` (`revertBtn`)

## Edge cases to cover

- the model in use is deleted
- the storage is full while undoing
- undo after the sheet was closed

## Proposed direction

Two ways:

1. Act at once and say "My model deleted. **Undo**" for ten seconds. Source: `UI_DESIGN.md`, rule 7. Fewer presses.
2. Ask in place, as deleting an endpoint profile does. Source: the case `endpoints.delete-asks`. The same behavior in both sheets.

In both: a site's model has **Hide**, with "Show 2 hidden models" at the end of the list, and **Revert** says how many own models it deletes.

## Verification / acceptance criteria

Remove `known` from `models.delete-can-be-undone` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
