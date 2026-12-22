---
title: "_sphinx_ai_assistant: closing and opening again within 0.3 s removes the panel and its button"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: closing and opening again within 0.3 s removes the panel and its button

## Summary

The reader closes or minimizes the panel and opens it again before the closing animation ends. Afterwards neither the panel nor the “Ask AI” button is on the page.

## Why it matters

The reader is stopped: with the mouse the only ways back are a reload or the entry in the “More options” menu. Happens to anybody who closes by mistake.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn, computer and phone: press **Close AI Assistant** and at once **Open AI Assistant**. After one second: panel hidden, button hidden, focus on the page body.
- The same with **Minimize panel**.
- The shortcut brings the panel back, because it only looks at `display`.

## Root cause / current understanding

`closeAIPanel` and `minimizeAIPanel` hide the panel in a `setTimeout` (300 and 280 ms). `_openAIPanel` hides the button and shows the panel, but does not cancel that timer, which then hides the panel that was just opened.

## Expected behavior

The last press wins. Whenever the panel is hidden, the button is shown, unless the reader turned it off.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_openAIPanel`, `closeAIPanel`, `minimizeAIPanel`, `_applyPanelTriggerVisibility`

## Edge cases to cover

- close, open, close, open in one second
- minimize, then the shortcut
- reduced motion, where no animation runs

## Proposed direction

Keep the timer in one variable and clear it on every change of state; or finish on `transitionend` only while the panel is still closed.

## Verification / acceptance criteria

Remove `known` from `panel.reopen-at-once`, `panel.minimize-reopen-at-once` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
