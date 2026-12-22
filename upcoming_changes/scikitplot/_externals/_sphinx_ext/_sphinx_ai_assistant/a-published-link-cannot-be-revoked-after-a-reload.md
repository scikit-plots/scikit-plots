---
title: "_sphinx_ai_assistant: A published link cannot be revoked after a reload, and nothing says so"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A published link cannot be revoked after a reload, and nothing says so

## Summary

**Revoke** exists only until the page is loaded again or another page of the documentation is opened. The sheet does not say this when the link is made.

## Why it matters

Leaks data: a reader who notices a mistake one click later cannot take the conversation back for 30 days. Every link in the documentation is such a click.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. Create a global link. The sheet says "Revoke permanently removes the server share."
2. Reload. The same link has **Forget** instead of **Revoke**, and "remote revoke is unavailable without the edit capability".

Closing the tab removes the record too, because it is in `sessionStorage`.

## Root cause / current understanding

The key for deletion (`editToken`) is kept in the memory of the page only. That is on purpose: `_maintenance/RULESET.md`, rule 146, allows to store it only when the reader asks for it. The reader is neither told nor asked.

## Expected behavior

Before the link is made, the sheet says how long it can be deleted. The reader can choose to keep the key in this browser.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildConversationShareSheet`, `_saveGlobalSS`, `_upsertGlobalLedger`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a shared computer
- full or forbidden storage
- a link that has expired: its key goes too
- several tabs

## Proposed direction

Decision for the maintainer. (a) A box **Keep the key for deleting this link in this browser**, off, stored with the expiry date and removed with it. (b) A button **Copy the key for deleting**, and a field to use it later. Both keep rule 146. In every case one sentence beside **Create global link**: "You can delete it only until you leave this page."

## Verification / acceptance criteria

Remove `known` from `share.revoke-after-reload` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
