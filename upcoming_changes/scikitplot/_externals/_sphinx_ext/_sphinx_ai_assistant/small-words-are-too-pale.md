---
title: "_sphinx_ai_assistant: Small words are too pale to read"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Small words are too pale to read

## Summary

Small words of the panel stand out too little from their ground, in light and in dark. One button becomes unreadable while the mouse is on it.

## Why it matters

WCAG 2.2, 1.4.3, and rule 6 of `UI_DESIGN.md`: 4.5 to 1. These texts are only 10 to 13 px high, and some carry news: "Thanks for your feedback!", the limits of a link.

## Current evidence

Main commit `05fd59ec`, main site, Chrome, the colors as computed by the browser.

| Text | Light | Dark | Class |
|---|---|---|---|
| Time below a question | 3.37 | 3.35 | `ai-assistant-panel-bubble-time` |
| "+1" beside a face | 2.72 | 3.24 | `ai-fbk-score` |
| "Space" in the hint for speaking | 3.72 | 3.78 | `ai-assistant-mic-shortcut-kbd` |
| "Thanks for your feedback!" | 4.36 | enough | `ai-assistant-panel-feedback-thanks` |
| Notes in the share sheet ("… up to 256 KB") | 2.76 | enough | `ai-assistant-conv-share-session-note` |
| Chosen format in the share sheet | 4.11 | 4.37 | `ai-assistant-conv-share-fmt-badge` |
| "Page 1 of 2" of the model list | 3.76 | 3.63 | `ai-assistant-panel-filter-page-info` |
| Chosen filter of the model list | 3.96 | enough | `ai-assistant-panel-filter-chip--active` |
| "Add model" | 4.06 | enough | in the model list |
| "Use your own API key" | 4.38 | enough | `ai-assistant-panel-own-key-toggle` |
| *Display: Simple / Advanced* in **Endpoint Configuration**, the chosen one with the mouse on it | 1.0 | 1.0 | `ai-assistant-panel-ep-mode-btn--active` |

Entries that cannot be used, such as a model that is not available, are left out: WCAG asks nothing of them.

## Root cause / current understanding

An `opacity` of 0.70 to 0.75 on top of a color that is quiet already (the time, "Space", "Page 1 of 2"), a fixed color where the theme does not have the variable (`#8c959f` for the notes of the share sheet), and the main color of the theme as text on a tinted ground (the chosen filter). In the last row `:hover` sets the color of the text to the one that the chosen button has as its ground.

## Expected behavior

4.5 in both schemes, also with the mouse or the keyboard on a control.

## Affected paths and ownership

- `_static/ai-assistant.css`: the classes of the table; `.ai-assistant-panel-ep-mode-btn:hover`

## Constraints and non-goals

- Colors come from the variables of the theme (rule 9), not from new fixed ones.
- The contribution sheet has a note of its own: `the-contribution-sheet-is-hard-to-read-and-to-reach.md`.

## Edge cases to cover

- a site with other colors for its theme
- *high contrast* of the system
- the same classes in the feedback at the end of a page

## Proposed direction

One variable for quiet text that has 4.5 on every ground of the panel, no `opacity` on text, and `:hover` only for the button that is not chosen.

## Verification / acceptance criteria

Remove `known` from `answer.small-words-can-be-read` in `docs_stack_ui_data/cases/assistant-answer.json`; add the step `readable` for the share sheet and the model list, in light and dark.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
