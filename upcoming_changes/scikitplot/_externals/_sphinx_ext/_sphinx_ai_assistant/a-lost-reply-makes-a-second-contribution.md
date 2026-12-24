---
title: "_sphinx_ai_assistant: After a lost reply the main button makes a second contribution, and closing the sheet loses the first"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: After a lost reply the main button makes a second contribution, and closing the sheet loses the first

## Summary

When the reply to a contribution is lost, the sheet says **Outcome unknown** and offers **Retry same operation safely**. **Submit for review** above it stays active, with the consent still ticked, and makes a second one. After closing the sheet the retry and the only way to withdraw the first are gone.

## Why it matters

Publishes twice. And a contribution that did arrive can no longer be taken back.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn. For this one the test proxy got a review repository in memory, because the one of the UI tool has none; routes and ledger were the real ones.

1. **Submit for review** while the connection breaks after the request has arrived.
2. **Outcome unknown**. Press **Submit for review** again: two reviews with the same content.
3. Instead of 2, close the sheet and open it again: the card is gone, **Activity** is empty, the review is open.

**Retry same operation safely** works: one review.

## Root cause / current understanding

`_sendReviewedContribution` keeps the envelope in `pendingContributionOperation`, which only the retry button reads. The receipt is remembered only for the status `quarantined`, and `_setContext` empties the card.

## Expected behavior

The same content is sent with the same identity, whichever button is pressed. An unknown outcome is kept like a receipt, until its state is known.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_sendReviewedContribution`, `_renderReceipt`, `_setContext` in `_buildDatasetContributionSheet`
- the same way for ratings: `_feedbackReviewRequest` makes a new envelope for each press

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a reload between the lost reply and the retry
- the content was changed before the second press: then it is a new operation, and the first is still open
- 503 with a clear reason: this is no unknown outcome, see `a-refusal-is-told-without-its-reason`

## Proposed direction

Remember the derived receipt with the state `outcome_unknown` at once, and let **Submit** take the pending envelope when the content is the same.

## Verification / acceptance criteria

Remove `known` from `contribute.lost-reply-once` in `docs_stack_ui_data/cases/assistant-contribute.json`. If the button stays active and repeats the same operation instead, change the last step of the case to that.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
