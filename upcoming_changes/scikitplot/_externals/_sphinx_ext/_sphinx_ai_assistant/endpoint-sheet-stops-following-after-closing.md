---
title: "_sphinx_ai_assistant: after it was closed once, the endpoint sheet shows old values"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: after it was closed once, the endpoint sheet shows old values

## Summary

The first close with × ends the connection between the sheet and the profiles for the rest of the page view. Opened again, it no longer follows changes.

## Why it matters

“Saved” appears and the sheet shows the old address: the reader saves again or believes the change is lost. After deleting the active profile no profile is marked as active.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Add profile `Alpha`, close the sheet with ×, open it again.
2. Change the base address, press **Save simple profile**. The table “Resolved endpoints” keeps the old address; the new one is stored.
3. Or delete the active profile: the status line says *Default Proxy*, no card is selected. Without the close in step 1 both work.

## Root cause / current understanding

The handler of `hClose` and the menu button of the sheet call `_unsubscribe()`. The sheet is built once and only hidden; nothing subscribes again when it is opened.

## Expected behavior

The sheet shows the state of the profiles whenever it is open.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildEndpointConfigSheet`: `hClose`, `_buildSheetHamburgerBtn(sheet, 'ep', …)`, `_openStateObserver`

## Edge cases to cover

- closing by Escape, by the menu, by another sheet
- a change made while the sheet is closed
- running checks still stop when it closes

## Proposed direction

Do not unsubscribe on close. `_domObserver` already does it when the sheet leaves the page.

## Verification / acceptance criteria

- UI case `endpoints.follows-after-reopening` passes and loses its `known` entry.
