---
title: "_sphinx_ai_assistant: one press on a thumb sends the question, the answer and attached files as agreed training data"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: one press on a thumb sends the question, the answer and attached files as agreed training data

## Summary

**Helpful** and **Not helpful** under an answer look like a local rating. One press sends the whole question, the whole answer and the text of attached files to `/v1/feedback/review`, with `consentFlag: true` and `trainingConsentFlag: true`. The reader agreed to nothing.

## Why it matters

Loses control of data. A repository review is public, and the reader learns of it only after the press, in small text under the answer that is usually outside the visible part of the panel. A consent record that no person gave is also worthless to the project.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- Fresh browser profile. Ask with two attached files, press **Not helpful (-1)** once: one request to `/v1/feedback/review`. `query` holds the text of both files, `consentAt` is the time the page was loaded.
- Before the press nothing says so: the button, its tooltip and the privacy banner do not mention it.
- After the press: "Review & model-improvement sharing is ON. Saving or changing this rating will create/update one repository review".

## Root cause / current understanding

`_readFeedbackReviewConsent` returns the site setting `ai_assistant_panel_feedback_review_default` (default `True`) when the reader never chose, and sets `_feedbackReviewGrantedAt = Date.now()`. `_queueFeedbackReview` then sends at once. The default is a decision of the project and is documented in `README.md`; that the request claims a consent is not.

## Expected behavior

A thumb is stored in the browser at once. Nothing with content leaves it before the reader has pressed something that says what is sent and where. `consentAt` is the time of that press.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_readFeedbackReviewConsent`, `_queueFeedbackReview`, `_showFeedbackThanks`
- `__init__.py`: `ai_assistant_panel_feedback_review_default`
- `_hf_spaces_proxy`: the review endpoint, which trusts the flags

## Constraints and non-goals

The maintainer decides between the two directions below. Do not remove the review workflow.

## Edge cases to cover

- a reader who switched sharing on or off before
- a rating that is changed or withdrawn
- attached files, a pinned page, a question that was redacted before sending
- a site that sets the default to `False`

## Proposed direction

1. **Ask once, in place (recommended).** The first thumb is saved locally and opens one line under the answer: "Send this question and answer to the maintainers? It becomes public." with **Send** and **Keep private**. The choice is remembered. The site setting then only decides whether the question is asked.
2. **Say it before.** Keep the default and name the effect on the button and in the banner. This is weaker: the flags still claim more than the reader did.

In both: leave attached files out unless they are named in the question.

## Verification / acceptance criteria

Remove `known` from `answer.rating-is-private-first` in `docs_stack_ui_data/cases/assistant-answer.json`; it passes on both sites. A unit test: no stored choice means no request.

## Documentation impact

`README.md` (feedback section), the privacy sheet

## Release-note promotion

Required: readers see it.
