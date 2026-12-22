---
title: "_sphinx_ai_assistant: a question that is being written is lost on a reload or on another page"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a question that is being written is lost on a reload or on another page

## Summary

The conversation survives a change of page, the text in the question field does not.

## Why it matters

Loses work. Writing a question while looking something up on another page of the documentation is what the panel is for.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn: type into **Your question**, reload, open the panel: the field is empty.
- Closing and opening the panel on the same page keeps the text.

## Root cause / current understanding

The field is never written to `sessionStorage`; only the transcript, the pinned pages and the size are.

## Expected behavior

The text is there again on the next page of the same tab, until it is sent or a new chat is started.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_updateSendBtnState` (every change passes it), `createAIPanel`, `clearConversation`

## Edge cases to cover

- a text with something that looks like a key: the browser keeps it in this tab only, like the transcript
- storage is full or turned off
- “Remember conversation” is off: then nothing is stored
- staged files cannot be kept; say so

## Proposed direction

Store the text with the transcript, under the same switch.

## Verification / acceptance criteria

Remove `known` from `panel.draft-survives` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites. The same rule as in `_sphinx_feedback/typed-comment-is-lost-on-reload.md`.

## Release-note promotion

Required: readers see it.
