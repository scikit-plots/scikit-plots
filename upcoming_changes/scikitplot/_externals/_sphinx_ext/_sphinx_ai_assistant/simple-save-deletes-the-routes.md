---
title: "_sphinx_ai_assistant: saving in the simple view deletes the routes of the advanced view"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: saving in the simple view deletes the routes of the advanced view

## Summary

A profile can have an address of its own for single features. The sheet always opens in the simple view. Saving anything there removes all of them without a word.

## Why it matters

The owner of a profile changes the dataset and loses, for example, a separate chat server. Questions then go to another server than intended.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Add profile `Gamma` in the advanced form with its own addresses for chat and share.
2. In the simple view fill in **Dataset** `me/data`, press **Save simple profile**.
3. “Saved”. Chat and share now use the base address; the two addresses are gone from the browser storage.

## Root cause / current understanding

The handler of `_simpleSaveBtn` writes `chat: '', share: '', …` on purpose (“Saving in Simple intentionally removes route overrides”), but nothing on the page says it.

## Expected behavior

Saving changes what the view shows, the base and the dataset, and keeps the rest. A line says “2 features have an address of their own” and leads to the advanced view.

## Affected paths and ownership

- `_static/ai-assistant.js`: handler of `_simpleSaveBtn`

## Edge cases to cover

- a new base while routes are absolute addresses, and while they are relative
- a profile without routes

## Proposed direction

Start from `_epSafe.getProfile(activeKey)` and replace `base` and `datasetRepo` only. Removing the routes becomes a button of its own in the advanced view.

## Verification / acceptance criteria

- UI case `endpoints.simple-save-keeps-routes` passes and loses its `known` entry.
