---
title: "_sphinx_ai_assistant: a second press on \"Add model\", or \"Edit\" at a row, deletes what was typed"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a second press on "Add model", or "Edit" at a row, deletes what was typed

## Summary

The form for a new model and the form for editing one are the same. Opening either empties it.

## Why it matters

Loses work: up to eight fields.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

1. **Add model**, fill ID, label, model string and description.
2. Press **Add model** above the form again: all fields are empty. Or press **Edit** at a row: the fields show that model. **Cancel** does not bring the text back.

## Root cause / current understanding

The handler of **Add model** calls `_exitEditMode()`, which empties every field. `_loadIntoForm` overwrites them.

## Expected behavior

**Add model** with an open draft only moves the focus into the form. **Edit** keeps the draft and gives it back after Save or Cancel.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_appendModelCustomSection` (`_exitEditMode`, `_loadIntoForm`)

## Edge cases to cover

- own metadata rows
- a model is deleted while it is edited
- the sheet is closed and opened

## Proposed direction

Keep the draft of a new model beside the form, as #1327 does for the question (`_parkedDraft`). Source: `UI_DESIGN.md`, rule 7.

## Verification / acceptance criteria

Remove `known` from `models.form-keeps-its-draft` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
