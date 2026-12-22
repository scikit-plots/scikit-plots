---
title: "_sphinx_ai_assistant: the fields of \"Add model\" have no names for a screen reader"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the fields of "Add model" have no names for a screen reader

## Summary

The eight fields of the form have a visible word beside them that is not connected to the field.

## Why it matters

Stops readers with a screen reader: five fields are "edit text", three are "list". A press on the word does not go to the field.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

All eight fields: no `aria-label`, `labels.length` is 0. The field for the search and the fields for effort levels have names.

## Root cause / current understanding

`_frow` makes a `<label>` without `for` and does not put the field into it.

## Expected behavior

Every field has the name that is beside it.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_appendModelCustomSection` (`_frow`)

## Edge cases to cover

- two forms in one page: the ids must differ
- the error text belongs to the field it is about (`aria-describedby`)

## Proposed direction

Give the field an id and the label `for`. Source: [WCAG 2.2, 1.3.1 and 4.1.2](https://www.w3.org/TR/WCAG22/#name-role-value).

## Verification / acceptance criteria

Remove `known` from `models.form-has-names` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
