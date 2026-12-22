---
title: "_sphinx_ai_assistant: The page's Share sheet shows one address and copies another"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The page's Share sheet shows one address and copies another

## Summary

The address in **Share** is the one from when the page was loaded. **Copy link** copies the current one, without a message, and closes the sheet.

## Why it matters

Confuses: a reader who opened a section and copies the shown address sends the top of the page.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. Open a page, go to a section (`#other`), open **Share this page**: the field shows the address without `#other`, also after closing and opening the sheet again.
2. **Copy link**: the clipboard has the address with `#other`. The sheet closes and nothing is said.

## Root cause / current understanding

`_buildShareSheet` fills the field once, while the panel is built. `_copyShareLink` reads `location.href` and ignores whether the browser allowed copying.

## Expected behavior

The sheet shows and copies the same address, and says "Link copied" when it was.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildShareSheet`, `_copyShareLink`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- an address with `?…`: `_pageUrl` removes it, `location.href` does not
- clipboard refused: see `copy-says-done-when-nothing-was-copied.md`
- Email, X, LinkedIn, Reddit and Hacker News get the address of `_pageUrl`

## Proposed direction

Draw the field when the sheet opens, with `_beforeOpen` as the other sheets do, and use this one address for every target. Copy through the one copy function.

## Verification / acceptance criteria

A Node test: change `location.hash`, open the sheet, compare the field with the copied text. The UI tool cannot change the section without loading the page.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
