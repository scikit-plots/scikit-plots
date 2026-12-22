---
title: "_sphinx_ai_assistant: deleting the model in use selects a test model"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: deleting the model in use selects a test model

## Summary

After the model in use is deleted, the first row of the list is selected. That can be a test model, and it stays selected after **Revert**.

## Why it matters

Misleads: the next question gets a prepared sample text that looks like an answer.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

1. `demo/writer` is in use. **Delete** it: the picker shows "Stub · canned answers", in another run "Stub · echo request". No message.
2. **Revert**: `demo/writer` is back in the list, the test model is still in use.

## Root cause / current understanding

The delete handler takes the first row that is not disabled. `_getActiveModelId` has the rule "Test models never replace a real one by themselves" but is not asked. **Revert** clears the stored choice and not `_activeModelIdMemory`, which `_getActiveModelId` reads first, so its own comment ("including its default selection") is not true.

## Expected behavior

The model that a new reader would get, and the message that exists for a model that is not available (`_announceModelChange`).

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildModelSheet` (`removeBtn`), `_appendModelCustomSection` (`revertBtn`), `_getActiveModelId`

## Edge cases to cover

- only test models are left
- the last model is deleted
- groups: the first row is not the first model

## Proposed direction

One function `_forgetActiveModel()` that clears the memory and the stored value and then calls `_showActiveModel(before)`. Both handlers use it. Source: the rule in `_getActiveModelId`.

## Verification / acceptance criteria

Remove `known` from `models.delete-active-keeps-a-real-model` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
