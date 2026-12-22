---
title: "_sphinx_ai_assistant: the import of a profile in use names the wrong address"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of #1331"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the import of a profile in use names the wrong address

## Summary

Before an import replaces the profile in use, the sheet says where the next question goes. It names the base address, also when the file sets another address for the chat.

## Why it matters

Misleads: the reader agrees because they know the address in the notice. Only the other one is new.

## Current evidence

Seen on `3aa0fa81` merged with `main` (`ef74a93f`), the tree that #1331 brought, local build with the test proxy, Chrome, main and learn, computer, twice each.

1. Add the profile *Mine*, `https://mine.example.com`. It is in use.
2. Import `{"custom_mine": {"label": "Mine", "base": "https://mine.example.com", "chat": "https://other.example.net/v1/chat/completions"}}`.
3. The notice: "Mine is in use: your next question goes to https://mine.example.com."
4. After the import the Chat route is `https://other.example.net/v1/chat/completions`.

The next question went to neither: the chosen model, offered by the test proxy, has an address of its own.

## Root cause / current understanding

`planImport` returns `base` only, and the notice prints it.

## Expected behavior

Every address that changes is named, the one of the chat first.

## Affected paths and ownership

- `_static/ai-assistant.js`: `planImport`, `_showImportPlan`

## Edge cases to cover

- the chat address is relative or empty and follows the base
- the chosen model has an address of its own
- only the address for sharing or for contributions changes

## Proposed direction

`planImport` compares the resolved addresses and returns the changed ones. The notice lists them: "Chat: https://mine.example.com → https://other.example.net". That is true whatever model is chosen. Source: `UI_DESIGN.md`, rule 8.

## Verification / acceptance criteria

Remove `known` from `endpoints.import-names-the-chat-address` in `docs_stack_ui_data/cases/assistant-endpoints.json`; the steps are those above.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
