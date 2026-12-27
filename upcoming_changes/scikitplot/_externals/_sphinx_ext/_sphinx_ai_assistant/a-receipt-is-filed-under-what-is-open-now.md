---
title: "_sphinx_ai_assistant: A rating makes a second review or replaces another one, because its receipt is filed under what is open now"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A rating makes a second review or replaces another one, because its receipt is filed under what is open now

## Summary

A rating has no receipt until its answer has arrived, and the receipt is then kept under the chat and the number of the answer that are open at that moment. After a lost answer the next press opens a second review. A rating of another chat, or of another version of the answer, replaces the content of the first one. Contributions had the same faults and are repaired; ratings are what is left.

A withdrawal has the same cause: when its answer arrives, it takes away the rating and the receipt of the chat that is open then.

## Why it matters

Loses data: what the reader gave first is overwritten with another answer, and its receipt now belongs to that. Reviewers see a review whose content changes the subject, or the same rating twice. A rating that did arrive can no longer be taken back. After a late withdrawal the reader has lost a rating that was never withdrawn, and the withdrawn one is still shown as in review.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy of the UI tool and its review repository in memory, Chrome, main:

1. **Send to the maintainers** while the connection breaks after the request has arrived: "Your rating could not be sent." **Send to the maintainers** again: two reviews with the same content.
2. Rate an answer and send it, press **Ask this question again**, rate the new answer. The button says **Send the change**, and a press replaces the first rating: one review, two revisions, two different answers.

Main commits `0971d7fc` and `6634bfbf` (with #1449), main and learn:

3. **Send to the maintainers**, and start a new chat before the reply arrives. The first answer of the new chat is shown as IN REVIEW, and **Send the change** replaces the rating of the old chat.

Main commits `6e4b1615` and `4dc9b75a` (with #1520), main, desktop and phone, with a review service whose answer to the withdrawal was held back:

4. Rate an answer in chat A. Start chat B, rate its first answer, **Send to the maintainers**, **Withdraw feedback**, and go back to chat A before the reply arrives. The rating of chat A is gone. Only its comment is left, in the form (before #1520 that was gone, too). Chat B still has its rating and its receipt, and says IN REVIEW when it is opened again. When the rating of chat A was in review too, its receipt is deleted, so the reader can no longer withdraw it. Without the change of the chat only the rating and the receipt of chat B go, as they should.

## Root cause / current understanding

`_sendFeedbackReview` makes a new envelope for each press and keeps it nowhere. `_feedbackReviewSlot` asks `_getConversationId()` when it is called, and knows only the number of the answer, which every version of it has.

`_withdrawFeedbackReview` takes the right receipt when the button is pressed. When the reply arrives, `_forgetActiveFeedbackReview` and `_clearFeedbackAfterWithdrawal` get only the number of the answer, and use it for the chat that is open then.

## Expected behavior

As for a contribution: the receipt is kept before the request leaves, sending again goes on with the same review, and a receipt belongs to the chat and the answer it was made for, for ever. A withdrawal changes only the chat and the answer whose button was pressed, also when another chat is open.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_feedbackReviewSlot`, `_rememberActiveFeedbackReview`, `_feedbackReviewRequest`, `_sendFeedbackReview`, `_withdrawFeedbackReview`, `_forgetActiveFeedbackReview`, `_clearFeedbackAfterWithdrawal`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the reply arrives after the chat was changed, and after it was changed back
- the reply to a withdrawal arrives after the chat was changed: the closed chat must not show the withdrawn rating when it is opened again
- a reload between the lost answer and the next press
- a rating that is changed while the first one is on its way
- the switch for all ratings: several on their way at the same time, and nobody presses a button after a lost answer

## Proposed direction

The way of `_contributionReviewSlot` and `_deliverContribution`: make the slot once, when the operation starts, keep the receipt under it before sending, and ask with a change (`PUT`) whether one with an unknown outcome has arrived.

## Verification / acceptance criteria

A unit test for each of the four ways, as in `test_one_contribution_one_review.mjs`, and cases for 1 and 2 in `docs_stack_ui_data/cases/assistant-contribute.json`: the test proxy has a review repository in memory. The UI tool cannot do a late reply.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
