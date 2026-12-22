---
title: "_sphinx_ai_assistant: the keyboard icon minimizes the panel"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the keyboard icon minimizes the panel

## Summary

The small keyboard at the top left of the panel looks like help for the shortcut. A press hides the panel.

## Why it matters

Confuses: the control does something else than it shows. A screen reader hears “Minimize panel · Right-click: close · Shift+Right-click: browser menu”, the same words as for the real Minimize button, and two controls do the same thing.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn, computer and phone: press the keyboard icon: the panel is gone.
- On a phone the keys are never shown at all, only the icon.
- Minimize carries an invisible second meaning: a right click closes.

## Root cause / current understanding

`createAIPanel` gives the hint the role, label and listeners of the Minimize button.

## Expected behavior

The icon opens **Keyboard shortcuts**, which exists in the menu, and is named so. On a device without a keyboard it is not shown. Right click opens the browser's menu everywhere.

## Affected paths and ownership

- `_static/ai-assistant.js`: `.ai-assistant-panel-kbd-hint` and `minimizeBtn` in `createAIPanel`, `_buildSheetToolbar`

## Edge cases to cover

- a site without a shortcut has no hint already

## Proposed direction

Route the hint to `_openSheet(shortcutsSheet, hint)`; drop the `contextmenu` listeners.

## Verification / acceptance criteria

Remove `known` from `panel.keyboard-icon` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
