---
title: "_sphinx_ai_assistant: a profile that could not be stored looks saved"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a profile that could not be stored looks saved

## Summary

When the browser refuses to store a profile (storage full or blocked), the sheet says “Profile added”. After a reload the profile is gone.

## Why it matters

The reader's settings are lost without a warning.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Let `localStorage.setItem` fail (storage full).
2. Add a profile: “Profile added”, the card is there and active; no message.
3. Reload: the profile is gone.

The same with **Add model** in Model Configuration (commit `ef74a93f`, UI audit: assistant-models, main and learn): the model is in the list, nothing
is said, after a reload it is gone.

The UI cases cannot make the storage fail, so this note has no case that shows it.

## Root cause / current understanding

`_persistCustom` catches every error and returns nothing; `addProfile` returns `{ok: true}`.

## Expected behavior

The profile works for this page, and a line says “Not stored: this browser refuses to save it. It is gone after a reload. Export it to keep it.”

## Affected paths and ownership

- `_static/ai-assistant.js`: `_EP._persistCustom`, `addProfile`; the model list has the same `_persistCustom`

## Edge cases to cover

- private window
- storage becomes full later, while saving
- deleting a profile when nothing can be written: it comes back after a reload

## Proposed direction

`_persistCustom` returns whether it wrote; `addProfile` and `removeProfile` pass it on as `stored`. The panel already has a line for conversations that cannot be stored; use the same one.

## Verification / acceptance criteria

- A Node test with a storage that throws: adding, saving and deleting report it.
- By hand: the three steps above show the line.
