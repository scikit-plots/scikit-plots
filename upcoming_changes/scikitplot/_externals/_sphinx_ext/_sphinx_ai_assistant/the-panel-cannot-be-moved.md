---
title: "_sphinx_ai_assistant: the panel cannot be moved, and dragging its head selects the page"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "comparison with the chat of GitHub, asked for by the maintainer (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the panel cannot be moved, and dragging its head selects the page

## Summary

The panel stands at the lower right. A reader who needs what is behind it must close it or make it small. The head looks
like the head of a window; dragging it does nothing to the panel and selects the text of the page behind.

## Why it matters

The assistant explains the page the reader is looking at, and hides a part of it: "On this page", **Copy page**, the search.

## Current evidence

`main` at `08e3a0c5`, Chrome, twice, 1280, 1920 and 1024 px wide:

- the head dragged by 500 px: the panel has the same place and size as before, and the text of the page is selected
- the pointer over the head is the normal arrow
- at 1280 px the panel (360 x 784) covers "On this page", **Copy page** and **Search**, but none of the article
- the window of a file preview, opened from the panel, *can* be dragged by its head

A trial in the browser: at the left edge the panel covers the navigation instead. In the middle it covers 37 % of the
text of the article. So the reader has to choose the place; no fixed one is right for every page.

## Root cause / current understanding

The panel has edges that change its size (`ai-assistant-panel-resizer…`) and nothing that changes its place. The file
preview has its own code for both (`_previewBindDrag`, and a second listener on the same head).

## Expected behavior

1. Dragging the head moves the panel. A small handle at the left shows that. Buttons in the head stay buttons.
2. The same without dragging: **Move to the left** / **Move to the right** in the menu (WCAG 2.2, 2.5.7), and the arrow
   keys while the handle has the keyboard.
3. The panel is never outside the window, also after the window got smaller or the panel larger.
4. A double press on the head brings it back to its corner.
5. The place stays for this tab. *Larger* fills the window as today, and *smaller* returns to the chosen place.
6. On a phone the panel fills the window and has no handle.

## Affected paths and ownership

`_static/ai-assistant.js`, `_static/ai-assistant.css`.

## Constraints and non-goals

- One function moves the panel and the file preview; the two listeners of the preview become one.
- The head keeps its height and its buttons. Selecting text in the conversation works as before.
- No docking that pushes the page aside.

## Edge cases to cover

- changing the size at each edge after moving; an open menu, sheet or microphone options
- a drag that ends outside the window, a second finger, Escape during a drag
- a page written from right to left, zoom of 200 %, a tablet that is turned

## Verification / acceptance criteria

Browser cases: drag, menu, keyboard, a smaller window, larger and back, another page in the same tab.

## Release-note promotion

A feature fragment.
