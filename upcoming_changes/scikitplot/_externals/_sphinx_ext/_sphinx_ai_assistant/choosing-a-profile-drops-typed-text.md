---
title: "_sphinx_ai_assistant: choosing another profile drops an address that was not saved"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: choosing another profile drops an address that was not saved

## Summary

Text typed into the base, dataset or route fields disappears when another profile is chosen, added or deleted.

## Why it matters

The reader loses what was typed. Closing and opening the sheet keeps it, so nobody expects it.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Profile `Alpha`: type another base address, do not save.
2. Choose *Default Proxy*, then *Alpha* again: the old address is back. No question, no message.

## Root cause / current understanding

`_refreshUrls` writes the stored values into the fields on every change.

## Expected behavior

Typed text that is not saved comes back with its profile, or a line says “Not saved: … **Undo**”.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_refreshUrls`

## Edge cases to cover

- a change that comes from outside while typing
- two profiles with unsaved text
- after saving nothing is left over

## Proposed direction

Keep a draft for each key in memory and prefer it when the fields are filled; “Save” and “Undo” remove it.

## Verification / acceptance criteria

- UI case `endpoints.typed-address-survives` passes and loses its `known` entry.
