---
title: "_sphinx_ai_assistant: a model the reader added is not used any more after a reload"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a model the reader added is not used any more after a reload

## Summary

A model that the reader added and chose is replaced by the site's model on the next page, without a word.

## Why it matters

Misleads, and can cost money: the reader believes that their model answers.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

1. **Add model**: ID `mine`, model string `demo/writer`. Choose it: the picker shows "mine".
2. Reload: the picker shows `demo/writer`. `ai-assistant-active-model-id` is still `mine`. The own model is still in the list.

The same with a model string the proxy does not know.

## Root cause / current understanding

`_buildInlineModelPicker` calls `_getActiveModelId(cfg.panelApiModels)`, the models of the site alone. The stored id is not among them, so the function takes the preferred one and **writes it to `_activeModelIdMemory`**, which wins from then on. All other callers add `_MODEL_STORE.listCustom()`.

## Expected behavior

The chosen model stays chosen for the browsing session.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildInlineModelPicker`, `_getActiveModelId`

## Edge cases to cover

- the own model was deleted in another tab
- a site model hidden by the reader
- an edited site model

## Proposed direction

The picker uses `_getActiveModel(cfg)`, which already builds the complete list. Better still, `_getActiveModelId` only reads: the memory is written by `_setActiveModelId` alone, so that no caller can change the choice by asking.

## Verification / acceptance criteria

Remove `known` from `models.own-model-survives-reload` in `docs_stack_ui_data/cases/assistant-models.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
