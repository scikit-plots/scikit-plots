---
title: "_sphinx_ai_assistant: keyboard focus moves behind the open panel, and small targets"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: keyboard focus moves behind the open panel, and small targets

## Summary

Priority 3. With the conversation open, Tab goes on to controls of the page that the panel
covers, and some controls in the sheets are too small to press reliably. Open sheets
and dialogs keep the keyboard, and closed ones and the closed microphone options never have it
(`test_sheet_keyboard.mjs`). The buttons of the conversation and of every header have room for
a finger on a touch screen (`panel.pressed-with-a-finger`).

## Current evidence

Desktop, 1200 px: page controls under the panel (search, colour mode, "Copy page") had the
keyboard and were not visible. WCAG 2.2, 2.4.11 *Focus not obscured*.

Under 24 x 24 px with a mouse: "Contribute" (73 x 18), "Remove" on a staged page (22 x 22),
microphone "Copy" (40 x 10) and "Alternative" (296 x 12), the reasoning switch (32 x 18).
On a tablet, in the sheets: the filters of the model list (27 px high), "Show URLs" (21), the
"Simple" and "Advanced" switch (27), the copy buttons beside an address (26 x 27).

On a phone the panel suggests holding the *Space* key to speak.

## Expected behavior

Focus stays visible: a page control that receives focus scrolls clear of the
panel. Every target is at least 24 x 24 px. Keyboard hints appear only with a keyboard.

## Affected paths and ownership

`_static/ai-assistant.js`, `_static/ai-assistant.css`.

## Verification / acceptance criteria

A real-browser test tabs from the open panel through the page and finds no invisible stop.

## Release-note promotion

A fix fragment.
