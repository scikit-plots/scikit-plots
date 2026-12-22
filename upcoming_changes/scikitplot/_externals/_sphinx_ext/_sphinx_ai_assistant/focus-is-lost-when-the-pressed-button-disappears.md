---
title: "_sphinx_ai_assistant: after Close, Minimize and Maximize the keyboard is nowhere useful"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: after Close, Minimize and Maximize the keyboard is nowhere useful

## Summary

Three controls hide the button that was pressed or the panel around it, and do not say where the keyboard goes.

## Why it matters

Readers who use the keyboard or a screen reader lose their place. After Maximize or Collapse the panel covers the window and Escape no longer closes it, also for mouse users.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn, computer. **Maximize panel** or **Collapse full screen**: focus on the page body, Escape does nothing, because the listener is on the panel.
- **Close** and Escape: focus on “More options” of the *Copy page* button, also when the panel was opened with **Open AI Assistant**.
- **Minimize**: focus on the page body.
- Endpoint Configuration, **Delete profile** pressed twice by keyboard: focus on the page body
  (UI audit: assistant-endpoints).
- Model Configuration (commit `ef74a93f`, UI audit: assistant-models): after **Delete**, a choice in **Sort**, a page number, **Remove effort level**
  and **Cancel** in the effort editor, and after a choice in **Try a different model**: focus on the page body.

## Root cause / current understanding

`_setMaximized` sets `display: none` on the focused button. `closeAIPanel` always focuses `ai-assistant-button-dropdown`. `minimizeAIPanel` focuses nothing.

## Expected behavior

Maximize and Collapse hand the focus to each other. Close and Minimize return it to the control that opened the panel, or to the floating button when that is gone.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_setMaximized` and the copies in every sheet (`_extraMaxPairs`), `closeAIPanel`, `minimizeAIPanel`, `_openAIPanel`

## Edge cases to cover

- the panel was opened by the shortcut from a text field of the page
- the reader turned the floating button off
- **Maximize** inside the ⋮ menu of a narrow panel

## Proposed direction

Remember the opener in `_openAIPanel`; one function that moves the focus after every change of state.

## Verification / acceptance criteria

Remove `known` from `panel.focus-after-close`, `panel.escape-after-maximize` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
