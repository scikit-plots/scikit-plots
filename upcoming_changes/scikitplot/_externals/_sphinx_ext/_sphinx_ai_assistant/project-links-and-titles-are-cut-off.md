---
title: "_sphinx_ai_assistant: Project Links and the titles of sheets are cut off"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-info-sheets"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Project Links and the titles of sheets are cut off

## Summary

The description of every card in **Project Links** ends in “…”, and so do the titles “Privacy & Resp…” and “Keyboard short…”.

## Why it matters

The part that says what a link is for cannot be read, and there is no other place that shows it. On a phone there is no tooltip either.

## Current evidence

Main commit `16d3711a`, local build with the test proxy, Chrome.

Main and learn, computer and phone, default size of the panel (360 px).

| Text | Room | Needed |
|---|---|---|
| “Browse, contribute, report issues, and review the scikit-plots source.” | 245 px | 374 px |
| “Reviewed feedback and dataset contributions from this panel” | 245 px | 333 px |
| Address of the dataset | 245 px | 400 px |
| Title “Privacy & Responsibility” | 132 px | 179 px |
| Title “Keyboard shortcuts” | 132 px | 147 px |

Below the four cards half of the sheet is empty.

## Root cause / current understanding

The texts have `white-space: nowrap` with an ellipsis. The head of each sheet holds the title and five buttons that belong to the conversation (new chat, export, minimize, maximize, close) in one row.

## Expected behavior

A description is shown in full on two or three lines. A title is whole at the default size.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-panel-link-card-desc`, `.ai-assistant-panel-link-card-url`, the head of the sheets
- `_static/ai-assistant.js`: `_buildSheetToolbar`

## Edge cases to cover

- a long address breaks anywhere, it does not widen the card
- a long title given by the site
- 200 % text size

## Proposed direction

Let the descriptions wrap. In sheets that do not show the conversation, leave out **Start a new chat** and **Export conversation**: they act on something that cannot be seen there, and the title then has room.

## Verification / acceptance criteria

- UI case `info.links-are-whole` passes and loses its `known` entry.
- UI case `info.title-is-whole` passes and loses its `known` entry.
