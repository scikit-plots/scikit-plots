---
title: "_sphinx_ai_assistant: Withdrawing a rating deletes its comment from the browser"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Withdrawing a rating deletes its comment from the browser

## Summary

**Withdraw feedback** takes the rating back from the review and also deletes the rating and the comment in the browser. One press, no question, no way back.

## Why it matters

Loses what the reader typed. Who withdraws to correct a sentence has to write all of it again.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn. For this one the test proxy got a review repository in memory, because the one of the UI tool has none; routes and ledger were the real ones.

1. Rate an answer with a long comment, **Send feedback**, **Send to the maintainers**.
2. **Withdraw feedback**. The form is empty.

## Root cause / current understanding

`_clearFeedbackAfterWithdrawal` deletes the entry of `_feedbackStore`, and the comment is a part of it.

## Expected behavior

The review is withdrawn. The comment is in the form, not sent.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_clearFeedbackAfterWithdrawal`, `_noteComment`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- withdrawn from the feedback center
- a comment that was changed after it was sent: the newer one stays
- a rating without a comment

## Proposed direction

Keep the text with `_noteComment` before the entry is deleted. Source: `UI_DESIGN.md`, rule 7.

## Verification / acceptance criteria

A unit test: the form holds the comment after a withdrawal. The UI tool cannot let a service answer with success.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
