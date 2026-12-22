---
title: "_sphinx_ai_assistant: Enter in an input method sends the unfinished question"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Enter in an input method sends the unfinished question

## Summary

Readers who write Japanese, Chinese or Korean confirm each word with Enter. In the question field that Enter sends the question.

## Why it matters

Every such reader is hit in nearly every question. The unfinished question goes to a paid model and the text leaves the field.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn: compose `にほん` in **Your question**, press Enter to confirm it. One request goes out, the field is empty.
- Other handlers of the same file already look at `isComposing` and `keyCode === 229` (upload shortcut, hold to speak); this one does not.

## Root cause / current understanding

The `keydown` listener of the question field checks `e.key === 'Enter' && !e.shiftKey` only. The slash menu (`_handleSlashCommandKeydown`) has the same gap.

## Expected behavior

Enter during a composition belongs to the input method. The next Enter sends.

## Affected paths and ownership

- `_static/ai-assistant.js`: `keydown` of `input` in `createAIPanel`, `_handleSlashCommandKeydown`
- the other fields that send on Enter: edit a question, skill generator, the search field

## Edge cases to cover

- Safari ends the composition before `keydown`: `isComposing` is false, `keyCode` is 229
- Enter with the slash menu open

## Proposed direction

One helper, for example `_isComposing(e)`, used by every Enter handler of the file, and a static check that no handler tests for Enter without it.

## Verification / acceptance criteria

Remove `known` from `panel.input-method` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
