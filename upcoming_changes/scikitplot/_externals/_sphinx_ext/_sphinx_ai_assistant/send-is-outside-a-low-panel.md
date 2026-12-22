---
title: "_sphinx_ai_assistant: in a low window or a small panel Send is outside the panel"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: in a low window or a small panel Send is outside the panel

## Summary

The question area does not shrink. When the panel is lower than about 430 px, the row with **Send question**, the model and the attachments is cut off at the bottom, and no line of the conversation is visible.

## Why it matters

On a phone held sideways, at 200 % zoom on a laptop, or after making the panel small, the reader can neither read an answer nor press Send. The small size is remembered for the whole visit.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Learn, window 640 × 360 (1280 × 720 at 200 %): panel 11–355 px, Send at 367–397 px, conversation 0 visible lines.
- Main and learn, window 667 × 375: the same.
- Window 1280 × 900, panel dragged to its own minimum of 300 × 320: Send at 926–956 px, below the window; still so after a reload.

## Root cause / current understanding

`.ai-assistant-panel-footer` has `flex-shrink: 0` and holds the field, the staged pages (about 130 px) and the actions; `overflow` of the panel is `visible`. `MIN_H = 320` in `_attachResizer` is lower than header, sub-bar, hint and footer together.

## Expected behavior

Send and at least a few lines of the conversation are visible at every size the panel can have.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-panel`, `.ai-assistant-panel-footer`, `.ai-assistant-panel-attachments`
- `_static/ai-assistant.js`: `_attachResizer`

## Edge cases to cover

- a phone with its keyboard open
- a question of ten lines
- large text settings

## Proposed direction

In a low panel: staged pages as one line, no speak hint, no footer note; the field scrolls. Use a container query on the panel's height, so that window, zoom and dragging are one case.

## Verification / acceptance criteria

Remove `known` from `panel.low-window`, `panel.phone-on-its-side` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
