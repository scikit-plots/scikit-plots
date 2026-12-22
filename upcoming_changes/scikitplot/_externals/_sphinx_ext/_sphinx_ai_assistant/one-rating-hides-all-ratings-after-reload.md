---
title: "_sphinx_ai_assistant: one rated answer hides the ratings of all answers after a reload"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: one rated answer hides the ratings of all answers after a reload

## Summary

When one answer has been rated and the page is reloaded, no answer in the conversation can be rated any more. The given rating is not shown and cannot be changed.

## Why it matters

Stops readers: the feedback of a whole conversation is lost to the project, and a reader cannot see or withdraw what was sent.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- Three answers, rate the first, reload: 3 groups of thumbs before, 0 after, with 3 answers visible.

## Root cause / current understanding

`answerIndex` is the number of `.ai-assistant-panel-feedback` blocks before the answer. `_buildFeedbackBlock` returns nothing for an index in `_feedbackGivenSet`, so the count does not grow and every later answer gets the index of the rated one. `_buildFbkFloat` returns nothing for that index too.

## Expected behavior

Every answer has its thumbs. A rated one shows the rating as pressed, with **Edit feedback**.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_renderBubble` (`answerIndex`), `_buildFeedbackBlock`, `_buildFbkFloat`, the streaming path that computes the same index

## Constraints and non-goals

Saved ratings are keyed by this index: number the answers as before, so that stored ratings still fit.

## Edge cases to cover

- errors, which count as answers
- a site with `panelFeedback: false`
- the second of three answers rated
- a rating with a comment

## Proposed direction

Count the answers in the panel (`data-answer-index` on the action row), not the forms. For a rated answer build the controls and call `_syncFeedbackRatingControls` and `_showFeedbackThanks`.

## Verification / acceptance criteria

Remove `known` from `answer.ratings-after-reload` in `docs_stack_ui_data/cases/assistant-answer.json`; it passes on both sites.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
