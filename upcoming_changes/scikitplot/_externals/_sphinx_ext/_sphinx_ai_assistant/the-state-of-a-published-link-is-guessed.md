---
title: "_sphinx_ai_assistant: The sheet says a link is up to date when it is not, and the reverse"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The sheet says a link is up to date when it is not, and the reverse

## Summary

After another question the sheet still shows "Global link ready" without a hint that the new answer is missing. After a reload it says "Conversation or options changed" although nothing changed.

## Why it matters

Confuses: the reader sends a link that lacks what they wanted to show.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. Create a global link, close the sheet, ask a second question, open the sheet: "Anyone with the read URL can view it." No word about the change. The link holds one question.
2. Create a global link and reload: "Conversation or options changed. Update/create a link to publish the latest snapshot." There is no **Update**.

## Root cause / current understanding

`resultState.stale` is a flag that `_markStale` sets when a control is used. Nothing compares the conversation with what was published. While the sheet is restored, `_selectDestination('local')` and `_setPreset` set it.

## Expected behavior

"The link shows 1 of 2 questions. **Update**", worked out from what was published.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_markStale`, `_renderResult`, `_restoreReadOnlyGlobalArtifact`, `sheet._selectExportFormat`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- an answer that was tried again or deleted
- a rating given later, when ratings are shared
- a link without a key: offer a new link instead of **Update**

## Proposed direction

Keep a short hash and the number of questions of the published copy; compare when the sheet opens. Drop the flag. Source: `UI_DESIGN.md`, "true" comes first.

## Verification / acceptance criteria

Remove `known` from `share.says-when-link-is-old` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
