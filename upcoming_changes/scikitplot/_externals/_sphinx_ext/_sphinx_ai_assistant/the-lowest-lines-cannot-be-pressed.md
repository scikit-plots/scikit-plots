---
title: "_sphinx_ai_assistant: The lowest lines of the conversation cannot be pressed, marked or scrolled"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "repair of the rating that did not know whether it was sent"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The lowest lines of the conversation cannot be pressed, marked or scrolled

## Summary

The row with the microphone floats over the last 32 px of the conversation. It is as wide as the panel, and invisible where it
has no button. It takes every press there, so a button or link that the reader sees below it does nothing.

## Why it matters

Stops the reader without a word: the button is there, and nothing happens. After a scroll by a few lines it works.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome, computer and phone.

A conversation of three long answers was moved by 4 px at a time. At each place every button and link that was fully visible was
looked at, and what lies over its middle:

| Window | seen | covered by the row |
|---|---|---|
| computer | 8,538 | 345: links, "Copy this answer", the thumbs, "More actions" |
| phone | 4,722 | 348, that is 7 of 100 |

In the same place, on a computer: the wheel moves the conversation by 0 px, and words cannot be marked.

What the panel itself brings into view stops above the row since #1466 (`scroll-padding-bottom`). What the reader scrolls does not.

## Root cause / current understanding

`.ai-assistant-panel-speak-row` is a box of 2rem with `margin-top: -2rem` and `z-index: 3`. It had no height until R173T96, which
gave it one so that phones paint its icon. Only its two buttons need the presses.

## Expected behavior

A press, the wheel and the marking of words go to what the reader sees at that place.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-panel-speak-row`
- `_static/ai-assistant.js`: `_revealDetailedFeedbackInPanelBody` counts the room below the row as visible, too

## Constraints and non-goals

The microphone and its arrow stay as they are. The row keeps its box, which phones need to paint it.

## Edge cases to cover

- the row is unfolded: then its sentence covers the whole width, and it is visible
- a finger: the room around the microphone must not get smaller
- a swipe that begins on the row

## Proposed direction

Tried in Chrome: 0 covered in both windows, the wheel moves the conversation, and words can be marked.

```css
.ai-assistant-panel-speak-row { pointer-events: none; }
.ai-assistant-panel-speak-row > * { pointer-events: auto; }
```

## Verification / acceptance criteria

Remove `known` from `panel.lowest-lines-can-be-pressed` in `docs_stack_ui_data/cases/assistant-panel.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
