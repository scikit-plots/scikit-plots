---
title: "_sphinx_ai_assistant: the feedback center says 'Nothing was sent' about a rating that was sent"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of the check before sending and of #1466 (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the feedback center says 'Nothing was sent' about a rating that was sent

## Summary

With the switch for sharing ratings off, the feedback center says "No active maintainer review. Nothing was sent. The button under a rating sends that one." about a rating that this button has sent.

## Why it matters

It is a statement about privacy, and it is false: the rating is public.

## Current evidence

`main` at `05fd59ec`, and before since #1333. Chrome, local build, a stand-in for the review service.

1. Switch off. Rate an answer and press **Send to the maintainers**.
2. The review is merged. Press **Check review**: the answer says "REVIEWED · merged".
3. **Feedback options**, **Open feedback center**: "Nothing was sent."

Since #1557 a merged rating keeps its receipt, so step 3 shows it. The false sentence still comes after a look at one whose receipt has expired, and in another tab.

With the switch on, the center also says nothing about a rating that did not arrive. The answer says it since #1466.

## Root cause / current understanding

Verified: the center looks only for an active review. That one is forgotten when nothing can be done with it any more, and in another tab it was never there. Since #1466 a rating keeps `sent`, and the center does not read it.

## Expected behavior

The center says the same as the answer: sent, not sent, or no rating yet.

## Affected paths and ownership

- `_static/ai-assistant.js`: the text behind "No active maintainer review"

## Constraints and non-goals

Only the sentence. When a receipt is forgotten is the other note.

## Edge cases to cover

- a rating from before #1466: it does not know whether it was sent, so the center does not claim it
- a kept chat that is opened in another tab
- a rating that was changed after it was sent

## Proposed direction

One function gives the state of a rating to the answer and to the center.

## Verification / acceptance criteria

A browser case with the three steps above, and one for a service that is busy.

## Release-note promotion

One fragment, type `fix`.
