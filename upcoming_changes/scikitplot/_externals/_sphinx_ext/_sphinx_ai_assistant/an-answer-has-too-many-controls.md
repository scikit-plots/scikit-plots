---
title: "_sphinx_ai_assistant: an answer offers the same thing up to three times and carries 58 buttons"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: an answer offers the same thing up to three times and carries 58 buttons

## Summary

Several controls of one answer do the same, under different names. Each answer also holds its own copy of the model list.

## Why it matters

Confuses readers, and makes long conversations heavy.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- One code block: **Download code** on the block, a card with **Download**, **Save as…** in its menu, and **Download all**. The first saves `how-do-i-plot.py`, the card `how-do-i-plot-1.py` for the same code.
- A one-line `pip install` gets a file card of its own.
- **Ask this question again** under the question and **Retry** under the answer do the same.
- **More** contains an entry **More** with one entry, **Home**.
- 11 faces after two thumbs for one opinion.
- Buttons of the question row are 23 px and **More** is 21 px high; type badges have a contrast of 3.5 to 1. [WCAG 2.2](https://www.w3.org/TR/WCAG22/) asks for 24 px (2.5.8) and 4.5 to 1 (1.4.3).
- 40 short questions: 2,322 buttons and 17,014 elements in the panel.

## Root cause / current understanding

Every need got its own control. `_artifactContextualFilename` is called with other numbers by the block (`0, 1`) and by the card (`index, total`). `_buildBubbleMore` builds the model list for every answer.

## Expected behavior

One place for one action: see `maintenances/_externals/_sphinx_ext/_notes/UI_DESIGN.md`, section "An answer".

## Affected paths and ownership

- `_static/ai-assistant.js`: `_enhanceCodeBlocks`, `_appendArtifactCards`, `_buildBubbleMore`, `_buildFeedbackBlock`

## Constraints and non-goals

Nothing a reader can do today becomes impossible.

## Edge cases to cover

- one block, many blocks, blocks with a file name
- touch, where nothing can be hovered

## Proposed direction

1. Cards only for files the model named or for 15 lines and more; the block keeps **Copy** and **Download**.
2. Same name everywhere: pass the same index and total.
3. One **Try again** under the answer, with "with another model…" inside.
4. Build the model list when the menu opens, once for the panel.
5. **Home** goes to the menu of the panel.

## Verification / acceptance criteria

Remove `known` from `answer.one-name-for-one-snippet` in `docs_stack_ui_data/cases/assistant-answer.json`. 40 questions leave fewer than 700 buttons.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
