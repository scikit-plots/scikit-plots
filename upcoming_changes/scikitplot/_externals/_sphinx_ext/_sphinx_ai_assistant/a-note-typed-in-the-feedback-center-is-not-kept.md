---
title: "_sphinx_ai_assistant: A note typed in the feedback center is gone after a reload"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A note typed in the feedback center is gone after a reload

## Summary

The field **Why is this feedback useful?** says "Editing it here changes local feedback immediately". The text is kept only in memory. A reload loses it. The same comment typed below the answer is kept.

## Why it matters

Loses what the reader typed.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

1. Rate an answer with a thumb.
2. **Feedback options**, **Open feedback center…**, type a note, leave the field.
3. Reload and open the center again: the rating is there, the field is empty.

## Root cause / current understanding

The `input` listener of `feedbackNoteInput` sets `current.message` and never calls `_saveFeedbackState`. The form below the answer does, since #1448.

## Expected behavior

Both fields keep the text in the same way.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_refreshFeedbackWorkspace`, `_noteComment`, `_saveFeedbackState`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a note that holds a key: it is not stored, as below the answer
- the rating was sent before: the center then has to offer **Send the change**

## Proposed direction

Let both fields call `_noteComment` and save on `change`. Better: only one field, see the suggestions in the audit record. Source: `UI_DESIGN.md`, rule 3.

## Verification / acceptance criteria

Remove `known` from `contribute.center-note-after-reload` in `docs_stack_ui_data/cases/assistant-contribute.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
