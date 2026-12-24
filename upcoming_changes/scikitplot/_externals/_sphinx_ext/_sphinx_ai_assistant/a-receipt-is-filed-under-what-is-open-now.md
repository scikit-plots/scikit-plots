---
title: "_sphinx_ai_assistant: A new contribution replaces an earlier one, because its receipt is filed under what is open now"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A new contribution replaces an earlier one, because its receipt is filed under what is open now

## Summary

The receipt of a contribution or a rating is kept under the chat and the scope that are open when the reply arrives or **Check status** is pressed, not under those it was made for. The next contribution then says **Update existing review** and replaces the content of the other one.

## Why it matters

Loses data: what the reader gave first is overwritten with another conversation, and its receipt now belongs to that. Reviewers see a review whose content changes the subject.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn. For this one the test proxy got a review repository in memory, because the one of the UI tool has none; routes and ledger were the real ones. Four ways, each ends with one review whose second revision is the other content:

1. **Submit for review**, and start a new chat before the reply arrives. In the new chat the button says **Update existing review**.
2. The same with **Send to the maintainers**. The first answer of the new chat is shown as IN REVIEW, and **Send the change** replaces the rating of the old chat.
3. Contribute **Rated answers**, choose **Whole conversation**, **Check status** (the card of the other scope is still there), **Submit**.
4. In a second chat, **Load private code** of the first one, **Check status**, **Submit**.

Related: after **Forget** in **Activity** the sheet still says **Update existing review**, and a press makes a second review.

## Root cause / current understanding

`_contributionReviewSlot` and `_feedbackReviewSlot` ask `_getConversationId()` when they are called. `_renderReceipt` and its buttons read `selectedScope` and `context.answerIndex` at the press. **Forget** does not refresh the contribution.

## Expected behavior

A receipt belongs to the chat, scope and answer it was made for, for ever. One that was loaded from a code or a file is never the place for new content.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_contributionReviewSlot`, `_rememberActiveContributionReview`, `_forgetActiveContributionReview`, `_feedbackReviewSlot`, `_rememberActiveFeedbackReview`, `_feedbackReviewRequest`, `_buildDatasetContributionSheet`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the reply arrives after the chat was changed, and after it was changed back
- an earlier chat that is opened again
- withdraw and forget in another scope: they must not forget the wrong receipt
- two contributions on their way at the same time

## Proposed direction

Make the slot once, when the operation starts, and pass it to everything that follows, the card included. Show a card only for its own slot. `opConversationId` in the click handler does this for the privacy question already.

## Verification / acceptance criteria

A unit test for each of the four ways: two reviews at the end, each with its own content. The UI tool cannot do a late reply, and its proxy has no review repository.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
