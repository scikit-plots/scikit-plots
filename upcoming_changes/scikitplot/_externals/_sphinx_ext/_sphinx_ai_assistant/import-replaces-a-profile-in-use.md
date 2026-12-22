---
title: "_sphinx_ai_assistant: importing profiles replaces one with the same key without asking"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: importing profiles replaces one with the same key without asking

## Summary

An imported profile whose key exists replaces the old one. When it is the active one, the conversation goes to the imported address at once. The page says only “Imported 1”, and the card keeps the old name.

## Why it matters

The reader does not learn that questions now go to another server. The old settings are lost.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

1. Add profile `Mine` (`https://mine.example.com`); it is active.
2. Import `{"custom_mine": {"label": "Other", "base": "https://other.example.net"}}`.
3. All eight addresses point to `other.example.net`. The card still says **Mine · Active**. The text above the field says that profiles are never overwritten, which holds for those of the site only.

## Root cause / current understanding

`importProfile` is `addProfile`, which updates an existing key. The import handler makes a card only for a new key and does not look whether the key existed.

## Expected behavior

The check before the import says “1 new, 1 replaces *Mine* (in use)”. Replacing needs a second press, or the imported one gets a new key.

## Affected paths and ownership

- `_static/ai-assistant.js`: import handler, `_inspectImportJson`, `importProfile`

## Edge cases to cover

- the same profile imported twice changes nothing
- the imported key belongs to a profile of the site: refused, as today
- a profile with a token in memory

## Proposed direction

Compute the plan (new, same, replaces, refused) once in the check and show it; the button applies exactly that plan.

## Verification / acceptance criteria

- UI case `endpoints.import-asks` passes and loses its `known` entry.
