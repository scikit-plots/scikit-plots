---
title: "_sphinx_ai_assistant: A rating with a comment is published without the privacy question"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A rating with a comment is published without the privacy question

## Summary

**Send to the maintainers** sends the question, the answer and the comment at once. A mail address, a telephone number or hidden text in them is not asked about. A question, a shared page, a file and a contribution all ask.

## Why it matters

Leaks data: the rating becomes public. The switch **Maintainer feedback review** sends every later rating the same way, without any press that names it.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

1. Rate an answer with the comment "Write to jane.roe@example.net", **Send feedback**, **Send to the maintainers**.
2. One request goes to `/v1/feedback/review`, and the proxy stores the address.
3. The same text in a contribution opens **Review dataset contribution**.

A key does not become public: the proxy refuses it (422). It has left the browser by then.

## Root cause / current understanding

`_feedbackReviewRequest` calls `_remotePost` directly. `_privacyPreflightReview` is called in five other places and not here.

## Expected behavior

Before a rating leaves the browser, the same question is asked as for a contribution. **Redact** sends the text without it and keeps the comment of the reader as it is.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_queueFeedbackReview`, `_feedbackReviewRequest`, `_privacyPreflightReview`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the switch is on and a thumb is pressed: ask, and do not send without an answer
- the finding is in the question or in the answer, not in the comment
- *Go back*: the button can be pressed again and the rating stays
- the change of a rating that was sent

## Proposed direction

Ask in `_feedbackReviewRequest`, the one place that all ratings pass. The words of the dialog say "public". Source: `UI_DESIGN.md`, rule 8.

## Verification / acceptance criteria

Remove `known` from `contribute.rating-asks-about-an-address` in `docs_stack_ui_data/cases/assistant-contribute.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
