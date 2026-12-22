---
title: "_sphinx_ai_assistant: \"Save routing\" never says that it saved"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: \"Save routing\" never says that it saved

## Summary

In the advanced view “Saved” is written and removed in the same moment.

## Why it matters

The reader sees no result and presses again, or leaves believing that nothing was saved.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Add a profile, press **Advanced**, change the address of chat, press **Save routing**.
2. The address is stored; no message can be seen, not even after 0.2 s.

## Root cause / current understanding

The handler writes “Saved” into `_advSaveStatus` and then calls `_epSafe.setActive`. That refreshes the sheet, and `_refreshUrls` empties `_advSaveStatus`. The simple view has a status of its own that is not emptied.

## Expected behavior

“Saved” stays for two seconds, as in the simple view.

## Affected paths and ownership

- `_static/ai-assistant.js`: handler of `_advSaveBtn`, `_refreshUrls`

## Edge cases to cover

- an error message goes away when another profile is chosen
- saving twice

## Proposed direction

Write the message after the refresh.

## Verification / acceptance criteria

- UI case `endpoints.advanced-says-saved` passes and loses its `known` entry.
