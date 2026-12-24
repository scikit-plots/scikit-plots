---
title: "_sphinx_ai_assistant: Check review ends the right to withdraw a merged rating"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Check review ends the right to withdraw a merged rating

## Summary

After a maintainer merged a rating, **Check review** throws its receipt away. **Withdraw feedback** is still shown and fails from then on. Without the check it works.

## Why it matters

The reader loses the right to take back what has just become a part of the training data, by looking at its state.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn. For this one the test proxy got a review repository in memory, because the one of the UI tool has none; routes and ledger were the real ones.

1. Send a rating. The review is merged.
2. **Check review**: "REVIEWED · merged".
3. **Withdraw feedback**: "Feedback withdrawal could not be completed." No request is sent.

Without step 2, step 3 removes the record: "Feedback withdrawn".

## Root cause / current understanding

`_feedbackReviewStatus` calls `_forgetActiveFeedbackReview` for every final state, `reviewed` and `merged` included. The route `DELETE /v1/feedback/review/{id}` accepts a merged one. A contribution forgets its receipt too, but its card keeps it until the sheet is closed.

## Expected behavior

A receipt is forgotten only when nothing can be done with it any more: withdrawn, deleted, expired, rejected. A merged one stays, for ratings and for contributions.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_reviewTrackingTerminal`, `_feedbackReviewStatus`, the button **Check status** in `_renderReceipt`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a changed rating after the merge: it needs a new review, and the old receipt must stay
- the state `merged` after a reload
- the list in **Activity**: it says that merged ones are dropped

## Proposed direction

Split "cannot be updated" from "cannot be managed". Only the second one forgets.

## Verification / acceptance criteria

A unit test: the state `reviewed`, then a withdrawal sends one DELETE. The UI tool has no review that can be merged.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
