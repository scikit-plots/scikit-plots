---
title: "_sphinx_ai_assistant: Alt+Shift+A does not work on a Mac or on a non-Latin keyboard"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Alt+Shift+A does not work on a Mac or on a non-Latin keyboard

## Summary

The panel advertises Alt+Shift+A. On a Mac Option+Shift+A types “Å”, on a Cyrillic keyboard “Ф”; the panel does not open.

## Why it matters

All Mac readers and all readers with a Cyrillic, Greek, Arabic or Hebrew layout are promised a shortcut that does nothing.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn: Alt+Shift and the key A with the typed letters `Å` and `Ф`: nothing happens. With `A` the panel opens.
- The upload shortcut Alt+U of the same panel looks at `e.code` and names this very reason in its comment.

## Root cause / current understanding

`_parseShortcut` compares `e.key` with the configured letter.

## Expected behavior

The shortcut works by the position of the key; the hint on a Mac shows ⌥⇧A.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_parseShortcut`, `_bindShortcut`, `_shortcutLabel`

## Edge cases to cover

- a site that configures `Ctrl+/`: punctuation has no `Key…` code
- AZERTY, where the letter A sits on `KeyQ`: accept the typed letter as well
- AltGr, which reports Ctrl and Alt
- a key that is held down must not open and close in turns (`e.repeat`)

## Proposed direction

Accept either the typed character or `code`, and ignore `e.repeat`.

## Verification / acceptance criteria

Remove `known` from `panel.shortcut-mac`, `panel.shortcut-cyrillic` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
