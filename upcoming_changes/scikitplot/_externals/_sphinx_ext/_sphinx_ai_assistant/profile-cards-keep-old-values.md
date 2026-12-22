---
title: "_sphinx_ai_assistant: a profile card keeps its old name and addresses"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a profile card keeps its old name and addresses

## Summary

A card is made once. Saving other addresses or importing the profile again does not change it.

## Why it matters

The list of profiles and the table below it contradict each other. The reader cannot tell which one is true.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

- Press **Show URLs** on the card of `Delta`, save another address for chat: the table “Resolved endpoints” shows the new one, the card the old one, also after hiding and showing it.
- Import a profile with the key of `Mine` and the name *Other*: the status line says *Other*, the card *Mine*.

## Root cause / current understanding

`_appendProfileCard` writes name, features and addresses at creation. `_refreshAll` renews every other part of the sheet, not the cards; `detailWrap` is filled only while it is empty.

## Expected behavior

A card shows the profile as it is.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_appendProfileCard`, `_refreshAll`

## Edge cases to cover

- the keyboard stays on the card that is renewed
- opened addresses stay open
- 20 profiles

## Proposed direction

Draw the cards from `_epSafe.list()` in `_refreshAll`, as the comparison table is.

## Verification / acceptance criteria

- UI case `endpoints.card-follows-saving` passes and loses its `known` entry.
