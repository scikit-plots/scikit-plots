---
title: "_sphinx_ai_assistant: a press on a thumb deletes the comment typed below it"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a press on a thumb deletes the comment typed below it

## Summary

The detailed form and the thumbs belong to the same answer. Pressing a thumb while a comment is written deletes the comment without a word.

## Why it matters

Loses work: the most useful feedback, a written reason, disappears when the reader completes it with a rating.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- **Feedback options**, **Detailed feedback**, type a comment, press **Helpful**: the form is replaced by the thanks text. **Edit feedback** opens an empty field. The request has `message: ""`.

## Root cause / current understanding

The handler in `_buildFbkFloat` sets `fbBlock.innerHTML = ""` and stores `message: ""`.

## Expected behavior

The thumb sets the rating of the open form and keeps the comment; the form sends both.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildFbkFloat`, `_buildFeedbackBlock`, `_rebuildFeedbackFormIn`

## Constraints and non-goals

The page feedback widget has the same question (`_sphinx_feedback/no-reason-after-one-press.md`); decide both the same way.

## Edge cases to cover

- the form is closed but has text
- a comment that was already sent, then another thumb

## Proposed direction

Read the text field before the block is replaced and carry it into the stored entry.

## Verification / acceptance criteria

Remove `known` from `answer.thumb-keeps-comment` in `docs_stack_ui_data/cases/assistant-answer.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
