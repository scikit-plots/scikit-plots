---
title: "_sphinx_ai_assistant: cards of generated files do not show the name of the file"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: cards of generated files do not show the name of the file

## Summary

Under an answer with files, the card of each file shows an icon and its type, but no name. The type lies on top of the download icon.

## Why it matters

Confuses: with two files of one type nobody can say which is which.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- An answer with `src/app.py` and `conf/app.yaml`: `.ai-md-artifact-name` is 0 px wide on a computer, on a phone and in the large panel (1,280 px).
- The bubble is 195 px wide while 85 % of the panel is free.
- The arrow of "Presented 2 files" stands on a line of its own.

## Root cause / current understanding

The bubble is as wide as its text. The card inside has a flexible name that may shrink to nothing, beside parts that may not. With little text the name gets no room.

## Expected behavior

The name is always readable, shortened in the middle when needed (`…/app.py`), and complete in the tooltip.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-panel-bubble--assistant`, `.ai-md-artifact-card`, `.ai-md-artifact-name`, `.ai-assistant-panel-changed-files`

## Constraints and non-goals

Snippet cards (`.ai-md-artifact-list`) use the same classes and are fine at 186 px; check both.

## Edge cases to cover

- long paths, one letter, right-to-left names
- 1 and 24 files
- the smallest panel (300 px)

## Proposed direction

An answer that holds files or code takes the full width; the name has a smallest width and the type moves below it.

## Verification / acceptance criteria

Remove `known` from `answer.file-card-name` in `docs_stack_ui_data/cases/assistant-answer.json`; it passes at both sizes.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
