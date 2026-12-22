---
title: "_sphinx_ai_assistant: Escape in a menu under an answer closes the whole panel, arrow keys do nothing"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Escape in a menu under an answer closes the whole panel, arrow keys do nothing

## Summary

The menus **More actions**, **More options** of a file and of a snippet, and **Feedback options** each have their own code. They differ from each other and from what a menu does.

## Why it matters

Stops readers who use the keyboard or a screen reader: they lose the panel when they leave a menu, and their place after every choice.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

| Menu | Focus after opening | Arrow keys | Escape |
|---|---|---|---|
| More actions | stays on the button | nothing | closes the panel |
| More options of a file or snippet | first entry | work | closes the panel |
| Feedback options | stays on the button | nothing | closes the menu |
| Open menu (main menu of the panel) | first entry | nothing | closes the menu |

- Closed **Feedback options** is transparent, not hidden: Tab goes through three entries nobody can see, at every answer.
- After choosing a model, **Download patch**, **Save as…** or **Home**, the keyboard is on the page body.
- The main menu (UI audit: assistant-info-sheets) has `role="menu"`, but arrow keys, Home and End do nothing. **⋮ More
  options** opens the same menu and leaves the keyboard on ⋮; Escape then moves it to **Open menu**.
- `aria-pressed` is set on `role="menuitem"`, which does not support it.
- **Try a different model** beside the model name (commit `ef74a93f`, UI audit: assistant-models): focus goes to the first entry, arrow keys, Home
  and End do nothing, Escape closes the panel. The current model is marked with "✓" in its text only.
- **Open actions for …** at a model on a phone: Escape closes the menu and the model sheet.

## Root cause / current understanding

Five menus, five implementations (`_buildBubbleMore`, `_buildOverflowMenu`, `_buildFbkFloat`, the sheet overflow, the model list). The Escape listener of the panel does not know that a menu is open. `.ai-assistant-fbk-popup` uses `opacity: 0`.

## Expected behavior

The [menu button pattern](https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/): opening moves the focus to the first entry, arrows, Home and End move it, Escape closes only the menu, and closing returns the focus to the button.

## Affected paths and ownership

- `_static/ai-assistant.js`: the functions above, `_closeBubbleMoreWrapper`, the Escape listener of the panel
- `_static/ai-assistant.css`: `.ai-assistant-fbk-popup`

## Constraints and non-goals

`focus-is-lost-when-the-pressed-button-disappears.md` is about Close, Minimize and Maximize. Its "one function that moves the focus" can be shared.

## Edge cases to cover

- a menu that opens another list inside (Change model)
- a menu at the edge of a phone
- a press outside

## Proposed direction

One `menu(button, entries)` used by all. It handles Escape in the capture phase and stops the event.

## Verification / acceptance criteria

Remove `known` from `answer.escape-in-more`, `answer.escape-in-file-menu` and `answer.hidden-entries` in `docs_stack_ui_data/cases/assistant-answer.json`.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
