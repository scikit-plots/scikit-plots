---
title: "_sphinx_ai_assistant: Share below an answer gives the private rating along"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Share below an answer gives the private rating along

## Summary

**Share** in the menu *More* of an answer copies the question and the answer, and also the reader's rating with its comment, and the name of the model.

## Why it matters

Leaks something of the reader. A rating is private until it is sent. Here a colleague gets it, and nobody told the reader.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome. Seen on main and on learn.

1. Rate an answer "Not really" with the comment `My boss will not like it`. Do not send it.
2. **More**, **Share**. Below the answer the clipboard holds

   ```text
   Rating: 👎 Not really — “My boss will not like it”
   ```

Where the browser has a menu for sharing (`navigator.share`, as on a phone), the same text goes to the app that is chosen there.

## Root cause / current understanding

`_shareAnswer` adds `ratingLine` from `_feedbackStore` and `modelLine` from the transcript. That a rating leaves the browser only when its reader sends it (`AI_ASSISTANT.md`) was not applied here.

## Expected behavior

The question, the answer and the address of the page. Nothing else.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_shareAnswer`

## Constraints and non-goals

The sheet **Save or share conversation** has a box of its own for ratings; it is not touched.

## Edge cases to cover

- a rating without a comment, a rating that was sent
- an answer without a question before it

## Proposed direction

Remove both lines.

## Verification / acceptance criteria

Remove `known` from `answer.share-keeps-the-rating-private` in `docs_stack_ui_data/cases/assistant-answer.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
