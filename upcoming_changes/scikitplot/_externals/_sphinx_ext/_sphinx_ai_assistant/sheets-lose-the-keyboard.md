---
title: "_sphinx_ai_assistant: the keyboard leaves the sheets, and the sheets have no name"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-info-sheets"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the keyboard leaves the sheets, and the sheets have no name

## Summary

After closing a sheet that was opened from the menu, or after a click on its text, the keyboard is nowhere: Escape, Tab order and the letters stop working. A screen reader is not told that a sheet opened, or which one.

## Why it matters

Stops readers who use the keyboard or a screen reader, and mouse users who close with Escape.

## Current evidence

Main commit `16d3711a`, local build with the test proxy, Chrome.

Main and learn, computer.

- **Open menu**, **More**, **Privacy & Responsibility**, Escape: the sheet closes, the keyboard is on the page body. The next Escape does nothing. The same for all five sheets of this area.
- Open the same sheet, click on a word in it, Escape: the sheet stays open. The same after a click on an answer.
- With a sheet open press Alt+Shift+A twice: the panel comes back with the sheet, and the keyboard is in **Your question** behind it. What is typed cannot be seen.
- `role`, `aria-label` and `aria-modal` are missing on Usage Policy, Privacy, Terms, Keyboard shortcuts, Project Links, Share and Contribute; Skill Generator has a name and no role. Model and Endpoint Configuration have all three.

## Root cause / current understanding

Three causes in one place:

- `_openSheet` remembers `document.activeElement`. From the menu that is a menu entry, which is hidden a moment later; `_closeSheet` calls `focus()` on it without effect.
- The panel listens for keys itself, but cannot hold the focus (no `tabindex="-1"`). A click on text moves the focus to the body, outside of the listener.
- Opening the panel always focuses the question field. Each sheet sets up its own `role` and name, or forgets it.

## Expected behavior

The keyboard is in the open sheet, or on a control that can be seen. Escape closes the topmost thing, always. Each sheet is a dialog with its title as the name.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_openSheet`, `_closeSheet`, `openAIPanel`, the sheet builders

## Edge cases to cover

- the opener is gone, hidden or disabled: go to **Open menu**
- a sheet opened from another sheet
- text selected with the mouse stays selected
- a site that switched off some of the sheets

## Proposed direction

1. One function builds the frame of a sheet (role, name from the title, head, close button) for all ten.
2. `_openSheet` keeps the opener only if it is still visible when the sheet closes; otherwise the menu button.
3. The panel gets `tabindex="-1"`. Opening the panel focuses the open sheet if there is one.

Do it together with [the pressed button disappears](focus-is-lost-when-the-pressed-button-disappears.md), which has the same function at its end.

## Verification / acceptance criteria

- UI case `info.escape-after-the-menu` passes and loses its `known` entry.
- UI case `info.escape-after-a-click` passes and loses its `known` entry.
- UI case `info.sheet-has-a-name` passes and loses its `known` entry.
