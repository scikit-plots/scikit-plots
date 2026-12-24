---
title: "_sphinx_ai_assistant: each answer carries a copy of the model list, and offers to ask again in two places"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: each answer carries a copy of the model list, and offers to ask again in two places

## Summary

The code of an answer has one place for its buttons (`_finishCode`). The row below the answer still has more than it needs,
and each answer holds a whole menu that hardly anybody opens.

## Why it matters

Confuses readers, and makes long conversations heavy.

## Current evidence

`main` at `a891819e` with the change of the code buttons, local build, Chrome, twice:

- 40 questions with two short pieces of code each: 2,509 buttons and 17,709 elements in the panel. 22 buttons of each answer
  are in **More**, which is closed; most of them are the list of models.
- **Ask this question again** below the question and **Retry** in **More** do the same.
- **More** contains an entry **More** with one entry, **Home**.
- Type badges have a contrast of 3.5 to 1 ([WCAG 2.2, 1.4.3](https://www.w3.org/TR/WCAG22/) asks for 4.5).

## Root cause / current understanding

Every need got its own control. `_buildBubbleMore` builds its menu, with the models, for every answer when it is drawn.

## Expected behavior

One place for one action: see `maintenances/_externals/_sphinx_ext/_notes/UI_DESIGN.md`, section "An answer".

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildBubbleMore`, `_buildFeedbackBlock`

## Constraints and non-goals

Nothing a reader can do today becomes impossible.

## Edge cases to cover

- a menu that is open while an answer is written
- touch, where nothing can be hovered

## Proposed direction

1. Build **More** when it is opened, and take it away when it closes, as `_buildOverflowMenu` does.
2. One **Try again**, with "with another model…" inside.
3. **Home** goes to the menu of the panel.

## Verification / acceptance criteria

40 questions leave fewer than 1,700 buttons, and every entry of **More** still works, with the keyboard too.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
