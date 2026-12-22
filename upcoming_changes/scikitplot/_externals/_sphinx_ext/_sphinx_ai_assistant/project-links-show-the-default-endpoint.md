---
title: "_sphinx_ai_assistant: Project Links opens the server that was active when the page loaded"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-info-sheets"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Project Links opens the server that was active when the page loaded

## Summary

The card **Active Endpoint** keeps the first address. After another profile is chosen it still leads to the old server.

## Why it matters

Confuses: the reader opens the status page of a server that is not in use and takes it for the state of their own.

## Current evidence

Main commit `16d3711a`, local build with the test proxy, Chrome.

Learn, computer.

1. **Endpoint Configuration**, add profile `Mine` (`https://alpha.example.com`); it becomes the active one. The button of the panel says “active: Mine”.
2. **Project Links**: **Active Endpoint** still shows and opens `127.0.0.1`, the default proxy.

A reload corrects it.

## Root cause / current understanding

`_buildLinksSheet` calls `_EP.resolveEndpoint('training')` once, when the panel is built.

## Expected behavior

The card shows the server in use, or is not there when a profile has none.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildLinksSheet`

## Edge cases to cover

- the profile is changed while the sheet is open
- a profile without a contribution address
- `ai_assistant_panel_hf_endpoint_url` is set: that address is the owner's and stays

## Proposed direction

Subscribe the card to the profile changes (`_EP.subscribe`), as the button of the panel does. Use the base address of the profile: the way over the contribution address fails for a profile that has none.

## Verification / acceptance criteria

- UI case `info.active-endpoint-follows` passes and loses its `known` entry.
