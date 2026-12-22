---
title: "_sphinx_ai_assistant: the arrow key in the model list chooses a model and closes the list"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the arrow key in the model list chooses a model and closes the list

## Summary

The model list is a group of radio buttons. With the keyboard, the first press of an arrow key moves to the next model, chooses it and closes the sheet.

## Why it matters

Stops readers who use the keyboard or a screen reader: they cannot read the list, only take the neighbour of the current model.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

1. Open **Model Configuration**, focus the chosen model, press the down arrow.
2. The sheet is closed and another model is in use.

## Root cause / current understanding

The browser fires `change` for every arrow key in a radio group. The row's `change` handler selects the model, and selecting closes the sheet.

## Expected behavior

Arrow keys move and choose, the sheet stays open. Enter or a click closes it.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildModelRowV2` (`change` handler) and what closes the sheet after a choice

## Edge cases to cover

- a search is active: only visible rows
- the next page of the list
- a row that is not available

## Proposed direction

Close on a pointer click and on Enter, not on `change`. Source: [ARIA radio group pattern](https://www.w3.org/WAI/ARIA/apg/patterns/radio/), where arrows move through all choices, and [WCAG 2.2, 3.2.2 On Input](https://www.w3.org/TR/WCAG22/#on-input): changing a setting does not change the context by itself.

## Verification / acceptance criteria

Remove `known` from `models.arrow-keys-keep-the-list` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
