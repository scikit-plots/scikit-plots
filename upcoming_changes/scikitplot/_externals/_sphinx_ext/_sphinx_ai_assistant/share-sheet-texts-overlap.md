---
title: "_sphinx_ai_assistant: The heading Destination lies over the text above it"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The heading Destination lies over the text above it

## Summary

In a panel of normal size the description of the format runs into the heading **Destination**.

## Why it matters

Confuses: two lines are printed over each other in the first screen of the sheet.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

Main and learn, computer and phone: the box of the description is 0 px high, its text ends 7 px below the beginning of the heading (computer 381 to 420 px, heading from 413 px; phone 519 to 557, heading from 550).

## Root cause / current understanding

`.ai-assistant-conv-share-format-host` has `flex: 1 1 auto; min-height: 0` in a column that is higher than the panel, so the browser shrinks it to nothing. The rule is from the time when the box held a preview.

## Expected behavior

The heading stands below the description.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-conv-share-format-host`, and the rules of `.ai-assistant-conv-share-format-preview`, which no script creates

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the longest description (YAML) in the narrowest panel
- a maximized panel, where nothing shrinks today

## Proposed direction

`flex: none` for the parts of a column that scrolls.

## Verification / acceptance criteria

Measure in the UI tool that the bottom of the description is above the top of the heading. The tool has no verb for it yet.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
