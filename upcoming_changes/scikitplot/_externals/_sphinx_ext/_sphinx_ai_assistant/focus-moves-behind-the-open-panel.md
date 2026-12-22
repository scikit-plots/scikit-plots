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

Priority 3. With the panel open, Tab reaches controls the panel covers, and several of the
panel's own controls are too small to press reliably.

## Current evidence

Desktop, 1200 px: 22 of the first 60 Tab stops were not visible at the time they had focus:
the microphone menu's hidden controls, and page controls under the panel (search, colour
mode, "Copy page"). WCAG 2.2, 2.4.11 *Focus not obscured*.

Under 24 x 24 px: "Contribute" (73 x 18), "Remove" on a staged page (22 x 22), microphone
"Copy" (40 x 10) and "Alternative" (296 x 12), the reasoning switch (32 x 18).

On a phone the panel suggests holding the *Space* key to speak.

## Expected behavior

Focus stays visible: hidden menus leave the Tab order, and a page control that receives focus
scrolls clear of the panel. Every target is at least 24 x 24 px. Keyboard hints appear only
with a keyboard.

## Affected paths and ownership

`_static/ai-assistant.js`, `_static/ai-assistant.css`.

## Verification / acceptance criteria

A real-browser test tabs through the open panel and finds no invisible stop.

## Release-note promotion

A fix fragment.
