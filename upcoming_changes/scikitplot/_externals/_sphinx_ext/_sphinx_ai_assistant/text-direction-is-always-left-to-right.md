---
title: "_sphinx_ai_assistant: Arabic, Hebrew and Persian text is laid out from left to right"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Arabic, Hebrew and Persian text is laid out from left to right

## Summary

The question field and the questions and answers in the conversation always have the direction left to right.

## Why it matters

Hard to read: the lines start on the wrong side, and full stops, brackets and code words in a sentence jump to the wrong place. Models answer in the language of the question.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn: an Arabic question has the computed direction `ltr`, in the field and in the conversation; no element carries `dir`.

## Root cause / current understanding

Nothing in `ai-assistant.js` sets `dir` on text whose language is not known.

## Expected behavior

Each text follows its own first letter; code stays left to right.

## Affected paths and ownership

- `_static/ai-assistant.js`: `createAIPanel` (field), `_renderBubble`, `_mdToHtml` (paragraphs, list items, table cells)

## Edge cases to cover

- an English question with one Arabic word
- code blocks and file names inside an Arabic answer
- exports to HTML

## Proposed direction

`dir="auto"` on the field and on each block of a message, `dir="ltr"` on code.

## Verification / acceptance criteria

Remove `known` from `panel.right-to-left` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
