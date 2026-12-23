---
title: "_sphinx_ai_assistant: in a low window or a small panel the question area leaves no room for the conversation"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: in a low window or a small panel the question area leaves no room for the conversation

## Summary

The question area does not shrink. It takes 205 to 290 px, so in a low window two lines of the conversation are left, and in a very low one **Send question** is cut off at the bottom.

## Why it matters

On a phone held sideways, at 200 % zoom on a laptop, or after making the panel small, the reader cannot read an answer. The small size is remembered for the whole visit.

## Current evidence

Local build with the test proxy, Chrome, after the pages became small lines in the question field (Send can be reached again at 640 × 360 and 667 × 375). One page goes along, one question was asked:

| Window | Panel | Question area | Conversation |
|---|---|---|---|
| 640 × 400 (1280 × 800 at 200 %) | 384 px | 211 px | 86 px |
| 667 × 375, phone sideways | 359 px | 239 px | 56 px |
| 390 × 844, phone | 633 px | 285 px | 261 px |
| 320 × 256 (1280 × 1024 at 400 %) | 192 px | 215 px, Send outside | 56 px |

- Window 1280 × 900, panel dragged to its own minimum of 300 × 320: Send below the window; still so after a reload (main commit `4366d414`).

## Root cause / current understanding

`.ai-assistant-panel-footer` has `flex-shrink: 0` and holds the pages, the field, up to two rows of actions, and a note of up to three lines; `overflow` of the panel is `visible`. `MIN_H = 320` in `_attachResizer` is lower than header, sub-bar, hint and footer together.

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

In a low panel: one row of actions, no speak hint, no footer note; the field scrolls. Use a container query on the panel's height, so that window, zoom and dragging are one case.

## Verification / acceptance criteria

In each window of the table Send can be reached and the conversation has at least half of the panel, or five lines when the panel is lower than 400 px; a case in `docs_stack_ui_data/cases/assistant-panel.json` says so.

## Release-note promotion

Required: readers see it.
