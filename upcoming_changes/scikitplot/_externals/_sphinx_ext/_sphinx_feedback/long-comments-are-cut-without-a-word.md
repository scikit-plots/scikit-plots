---
title: "_sphinx_feedback: a long comment is cut without a word"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "UI audit: feedback-widget (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_feedback"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_feedback: a long comment is cut without a word

## Summary

The field *Optional details* keeps the first 2,000 characters of a pasted text and drops the rest.
Nothing says so, and the cut comment is sent as if it were complete.

## Why it matters

The reader who writes most helps most, and their text is lost. The maintainers read a comment that
stops in the middle of a word and cannot tell why.

## Current evidence

Seen twice, on the local builds of learn and of the main documentation, desktop, 2026-12-22:

1. Open a page, press *Detailed feedback options*.
2. Paste 2,500 characters into *Optional details*: the field holds 2,000, no message.
3. Choose *Good (+3)* and press *Send feedback*: "Thank you. Your feedback was received."

The field *Public credit* does the same after 80 characters. Case: `feedback.long-comment`.

## Root cause / current understanding

Verified: `_static/sphinx-feedback.js` `renderView` sets `maxlength: '2000'` and `maxlength: '80'`. A browser cuts pasted
text at `maxlength` silently. `normalizeComment` would have refused it with a sentence, but never
sees more than the limit.

## Expected behavior

The whole text stays in the field. A line under it counts when the limit comes near and says how many
characters are too many; *Send feedback* explains the limit instead of sending a part.

## Affected paths and ownership

`scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_static/sphinx-feedback.js`; its tests
`tests/test_static_runtime.py`; the case named below.

## Constraints and non-goals

The limits of the contract stay (2,000 and 80). No text leaves the browser before the reader sends it.

## Edge cases to cover

Exactly 2,000 characters; characters outside the basic plane (the server counts code points);
line breaks; a paste over a selection; a draft restored after a failed delivery.

## Proposed direction

Remove `maxlength`, count as the server counts, and let the existing `normalizeComment` decide.

## Verification / acceptance criteria

`feedback.long-comment` passes without `known`. A unit test for 2,000 and 2,001 characters, and for
2,000 emoji.

## Documentation impact

none

## Release-note promotion

A fragment is required.
