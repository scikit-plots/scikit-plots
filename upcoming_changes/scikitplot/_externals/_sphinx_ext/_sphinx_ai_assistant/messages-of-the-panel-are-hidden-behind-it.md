---
title: "_sphinx_ai_assistant: the messages of the panel are hidden behind the panel"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the messages of the panel are hidden behind the panel

## Summary

Everything the panel reports with `showNotification` appears in the top right corner of the page, behind the panel that covers this corner. Screen readers do not hear it either.

## Why it matters

Confuses, and hides failures: "Your rating was saved locally, but the maintainer feedback review could not be updated", "Attachments are still being prepared", "Failed to copy to clipboard" are never seen. 183 calls use this function.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- Computer: **Copy this answer**, then look at the message with `elementFromPoint`: 0 % of it is on top, also in the large panel.
- Computer, a rating that is refused: only a red edge beside the panel is visible.
- Phone: 0 % for one line, 53 % for three lines; the header of the site covers it.
- The element has no `role` and no `aria-live`.

## Root cause / current understanding

`.ai-assistant-notification` has `z-index: 1021`; the panel has `2147483500`. The rule is older than the panel and was made for the *Copy page* button.

## Expected behavior

A message is on top and near what was pressed: inside the panel, above the text field, while the panel is open; in the corner of the page otherwise. It is announced: [WCAG 2.2, 4.1.3 Status Messages](https://www.w3.org/TR/WCAG22/#status-messages).

## Affected paths and ownership

- `_static/ai-assistant.js`: `showNotification`
- `_static/ai-assistant.css`: `.ai-assistant-notification`

## Constraints and non-goals

Keep one function: all callers get the repair.

## Edge cases to cover

- a second message while the first is visible
- a long message on a phone
- the panel is closed while a message is visible
- dark mode, print

## Proposed direction

Give it a `z-index` above the panel, place it inside the width of the open panel, and add `role="status"` (`role="alert"` for errors) with a live region that exists before the text is written.

## Verification / acceptance criteria

Remove `known` from `answer.message-is-visible` in `docs_stack_ui_data/cases/assistant-answer.json`; it passes at both sizes.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
