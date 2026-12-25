---
title: "_sphinx_ai_assistant: A refused contribution or rating does not say why"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A refused contribution or rating does not say why

## Summary

The proxy answers a refusal with a sentence that says what to do. The page drops it and shows its own, which names no reason or a wrong one. A question in the chat has the same fault.

## Why it matters

Stops the reader without a next step. Who left a key in the text is not told, and does not learn that the key should be replaced.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

| The proxy says | The page says |
|---|---|
| 422 "This text (message) looks like it holds a GitHub token. … Remove it and send again." | rating: "Your rating was saved locally, but the maintainer feedback review could not be updated." |
| the same for a contribution | "the reviewed payload does not match the current consent/schema limits" |
| 429 "Rate limit exceeded for contributions." | "Contribution failed. No retry identity is being retained for this definite response." |
| 413 | the same |
| 503 "Contribution lifecycle storage is unavailable." | "Outcome unknown. The request may have reached the server." |

A contribution can be sent five times in an hour, a rating twenty times, so that 429 is not rare.

The chat, on main commit `05fd59ec` (2026-12-25), with answers made up in the browser:

| Status | The chat says |
|---|---|
| 401, 403 | "The AI proxy rejected the request (HTTP 401). Check server-side authentication and endpoint permissions." |
| 404 | "The configured AI endpoint was not found (HTTP 404). Check the proxy route in Endpoint Configuration." |
| 413 | "The AI endpoint rejected the request (HTTP 413). Check model and proxy configuration." |

A reader can do nothing of this. The sentence that came with the status is dropped, and **Try again** below it asks the same thing once more.

## Root cause / current understanding

`_remotePost` gives `message` to `onError`. `_queueFeedbackReview`, `_sendReviewedContribution` and `_sendUpdatedContribution` look only at `status`. Every 5xx counts as unknown. In the chat, `_requestFailureDisplayText` has sentences for the codes of a provider, and for a status without a code (`AI_HTTP_ERROR`) one for the owner of the site.

## Expected behavior

The sentence of the proxy, and when it can be tried again (`Retry-After`). "Unknown" only when no answer came. In the chat first what the reader can do, such as another model or a shorter question, then one short sentence for the owner of the site.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_queueFeedbackReview`, `_sendReviewedContribution`, `_sendUpdatedContribution`, `_withdrawFeedbackReview`, `_remotePost`, `_requestFailureDisplayText`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- an answer that is not from the proxy, such as a page of the host: show the own sentence
- 503 after the content was accepted ("Retry the same submission"): the same identity must be used
- a very long reason

## Proposed direction

One function that makes the sentence from `status` and `message`, for everything that sends to the proxy. The text is shown as text, as now.

## Verification / acceptance criteria

Remove `known` from `contribute.refusal-says-why` in `docs_stack_ui_data/cases/assistant-contribute.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
