---
title: "_sphinx_ai_assistant: The sheet for contributions is hard to read and to use with the keyboard"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The sheet for contributions is hard to read and to use with the keyboard

## Summary

Some texts have too little contrast, and the three scopes are announced as a group of radio buttons that the arrow keys do not move in.

## Why it matters

Hard for readers with low vision. A screen reader tells its user to press the arrows, and nothing happens.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn. Computer and phone.

| Text | Contrast | Needed |
|---|---|---|
| numbers in the code view | 3.0 | 4.5 |
| the chosen tab | 4.1 | 4.5 |
| "Service readiness" | 4.1, dark 2.9 | 4.5 |
| the chosen format | 4.4 | 4.5 |

Focus on **Whole conversation**, press the up arrow: focus and choice stay.

## Root cause / current understanding

`.ai-assistant-panel-json-token--number` takes the color of a warning for text. `_scopeButton` sets `role="radio"` and has only a `click` listener; `workspaceTabs` and `_wirePayloadFormatTabs` have the keys.

## Expected behavior

Contrast of 4.5, in light and dark. The arrows move in the group, and Tab reaches it once.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-panel-json-token--number`, the chosen tab and format
- `_static/ai-assistant.js`: `_scopeButton`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- **This Q&A** when it cannot be chosen: the arrows go past it
- dark mode, high contrast

## Proposed direction

Take the keys of `workspaceTabs`, or real `input type="radio"`, which have them. Source: [WCAG 2.2, 1.4.3](https://www.w3.org/TR/WCAG22/#contrast-minimum); [ARIA radio group pattern](https://www.w3.org/WAI/ARIA/apg/patterns/radio/).

## Verification / acceptance criteria

Remove `known` from `contribute.sheet-is-readable` in `docs_stack_ui_data/cases/assistant-contribute.json`. A unit test for the arrows.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
