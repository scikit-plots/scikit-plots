---
title: "_sphinx_ai_assistant: "Ask again" and "Edit" throw away the question that is being written, and ask twice"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: "Ask again" and "Edit" throw away the question that is being written, and ask twice

## Summary

**Ask this question again** (two places) and **Edit and resend** write into the text field. What the reader was writing there is gone. A quick second press asks, and pays, twice.

## Why it matters

Loses work and money.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- Write "my unsent draft text", press **Retry** at an older answer: the old question is sent, the text field is empty.
- Write a draft, press **Edit and resend**: the draft is replaced; Ctrl+Z does not bring it back.
- Main: press **Ask this question again** twice quickly: 2 requests. On learn the same press sent one, 3 times of 3; it depends on timing. The first answer is stopped, "Stopped because a newer request started". The same with **Retry** in the menu.
- **Send** pressed twice sends once.
- **Ask this question again** reports what changed in the context since; **Retry** in the menu, with the same name for screen readers, does not.

## Root cause / current understanding

Both handlers set `input.value` and call `handleAIPanelSubmit`, which reads the text field. Setting `value` in a script empties the undo list of the browser. A request that starts while another runs replaces it.

## Expected behavior

**Ask again** sends without touching the text field and does nothing while the same question is running. **Edit** keeps the draft: it comes back when the edited question is sent or the edit is cancelled.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_renderBubble` (user row), `_buildBubbleMore` (Retry), `handleAIPanelSubmit`

## Constraints and non-goals

#1310 keeps an unsent question when the page changes. This is a different way to lose it, with the page open.

## Edge cases to cover

- attachments in the text field
- a question with attachments that is asked again
- another question is running

## Proposed direction

`handleAIPanelSubmit({text, attachments})` with the text field as the default source; one function for both "ask again" controls.

## Verification / acceptance criteria

Remove `known` from `answer.ask-again-keeps-draft` and `answer.ask-again-twice` in `docs_stack_ui_data/cases/assistant-answer.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
