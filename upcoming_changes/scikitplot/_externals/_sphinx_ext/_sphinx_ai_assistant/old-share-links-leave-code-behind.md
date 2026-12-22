---
title: "_sphinx_ai_assistant: Code for old share links that nothing creates any more"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Code for old share links that nothing creates any more

## Summary

The assistant still opens three kinds of old links from the address of a page and offers **Delete legacy local Share artifacts**. No code creates such links.

## Why it matters

Confuses: a button whose words mean nothing to a reader. Every page of the documentation runs the check for these addresses, and code that nobody uses must still be reviewed.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

`_buildSelfContainedHashUrl`, `_buildDataUri`, `_idbSaveShare` and `_idbShareUrl` have no caller. `_checkShareHash` runs on every page and on every change of the address, and opens a new tab for `#ai-share-c2.…`, `#ai-share-c1.…` and `#ai-share-…-json`. The button was used twice: "Legacy local Share artifacts deleted", with nothing stored.

## Root cause / current understanding

Self-contained links became `data:` addresses. The code for the earlier forms stayed.

## Expected behavior

Neither the readers nor the button exist.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_checkShareHash`, `_decodeSelfContainedEnvelope`, `_encodeShareHashPayload`, `_decodeShareHashPayload`, `_buildSelfContainedHashUrl`, `_buildDataUri`, `_idbSaveShare`, `_idbLoadShare`, `_idbDeleteShare`, `_idbClearShares`, `_idbShareUrl`, `clearLegacyBtn`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- tests that call these functions
- a database that is still in a reader's browser: delete it once, without a button

## Proposed direction

Remove them. The maintainer decided that no backward compatibility is needed for the switch of the proxy; the same question here is only whether anybody still has such a link.

## Verification / acceptance criteria

The names above are gone from `ai-assistant.js`, and the suites pass.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
