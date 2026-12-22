---
title: "_sphinx_ai_assistant: Open on a self-contained link never works"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Open on a self-contained link never works

## Summary

**Open** beside a self-contained link always ends with "Browser blocked direct data-link navigation". The same button in the list of links does the same.

## Why it matters

Confuses: the reader cannot look at what they are about to send, except by copying a very long address by hand.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. **Self-contained link**, **Create link**.
2. **Open**: no tab, only the message. The text under the link says so too: "If the browser blocks page-initiated data: navigation, copy the same data link".

## Root cause / current understanding

`_openArtifact` calls `window.open` with a `data:` address. Browsers refuse that for every page, not for some: a page must not open a `data:` address in a tab of its own. With `noopener` the call also returns `null` when it worked, so the result says nothing.

## Expected behavior

**Open** shows the page that the link holds.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_openArtifact`, `_buildPortableSelfContainedDataUrl`, `_renderResult`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the shown page must be the content of the link, byte for byte
- a very long conversation

## Proposed direction

Open the same HTML as a temporary `blob:` address, as **Local preview** does. It has a policy that forbids scripts, and `portable.content` is there already. Then the sentence about blocked navigation and the message can go.

## Verification / acceptance criteria

Remove `known` from `share.open-data-link` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
