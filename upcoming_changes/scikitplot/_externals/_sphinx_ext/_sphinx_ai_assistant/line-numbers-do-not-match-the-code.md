---
title: "_sphinx_ai_assistant: line numbers beside code are one line off"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: line numbers beside code are one line off

## Summary

The numbers beside a code block start at the label of the language, not at the first line of code, and count one line more than there is.

## Why it matters

Confuses: "line 12" of an error message is another line on the screen.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- `pip install x` in a `bash` block: numbers 1 and 2; 1 stands beside "BASH", 2 beside the command.
- A file of 30 lines: "31 lines", numbers up to 31.
- Measured: number 1 is 18 to 19 px above the first line of code in every block with a language.

## Root cause / current understanding

`_buildLineNumberedSheet` and `_collapseArtifactPreBlocks` count `text.split(/\r?\n/)`, and the text of a block ends with a line break. The gutter begins at the top of the `pre`, where the language label takes the first line.

## Expected behavior

Number *n* is beside line *n*; a last line break is not a line, as in `wc -l` and editors.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildLineNumberedSheet`, `_collapseArtifactPreBlocks`, `_generatedArtifactPreviewItem`, the snippet preview
- `_static/ai-assistant.css`: `.ai-md-file-gutter`, `.ai-md-code-lang`

## Constraints and non-goals

The number stays outside of the code, so that copying gives only code.

## Edge cases to cover

- a block without a language, with several empty last lines, or empty
- larger text in the browser

## Proposed direction

One `lineCount(text)` for all places. Put the label above both columns.

## Verification / acceptance criteria

Remove `known` from `answer.line-numbers` in `docs_stack_ui_data/cases/assistant-answer.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
