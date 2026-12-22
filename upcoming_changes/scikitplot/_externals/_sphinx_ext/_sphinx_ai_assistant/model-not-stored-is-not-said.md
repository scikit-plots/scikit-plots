---
title: "_sphinx_ai_assistant: a model that could not be stored looks saved"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a model that could not be stored looks saved

## Summary

When the browser refuses to store an own model (storage full or blocked), nothing says so. After a reload the model is gone. For endpoint profiles this is repaired.

## Why it matters

The reader's settings are lost without a warning.

## Current evidence

Commit `ef74a93f`, UI audit: assistant-models, main and learn: let `localStorage.setItem` fail (storage full), press **Add model** in Model Configuration. The model is in the list, nothing is said, after a reload it is gone.

The UI cases cannot make the storage fail, so this note has no case that shows it.

## Root cause / current understanding

`_persistCustom` of the model registry catches every error and keeps quiet; `addModel` returns `{ok: true}`.

## Expected behavior

The model works for this page, and a line in the model sheet says that it is gone after a reload.

## Affected paths and ownership

- `_static/ai-assistant.js`: the model registry, `_persistCustom`, `_persistHiddenBuiltin`; the model sheet

## Edge cases to cover

- private window
- storage becomes full later, while saving
- deleting a model when nothing can be written: it comes back after a reload

## Proposed direction

As in the profile registry: `_persistCustom` keeps whether the last write worked, `isStored()` says it, and the sheet shows one line (`_storeNote`) from its refresh function.

## Verification / acceptance criteria

- A Node test with a storage that throws: adding, saving and deleting report it.
- By hand: the three steps above show the line.
