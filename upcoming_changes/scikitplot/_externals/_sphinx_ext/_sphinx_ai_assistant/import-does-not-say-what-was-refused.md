---
title: "_sphinx_ai_assistant: an import does not say which profiles were refused, or why"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-endpoints"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: an import does not say which profiles were refused, or why

## Summary

“Imported 20; skipped 3 invalid or protected profiles.” The reason and the names are missing, and here the listed reasons are wrong: the limit of 20 was reached.

## Why it matters

The reader cannot repair the file.

## Current evidence

Main commit `1f229740`, learn site, local build with the test proxy, Chrome, computer size.

- Import 23 valid profiles: 20 are taken, 3 skipped as “invalid or protected”.
- Import one with a private address: “Entries may be invalid, protected, or over the custom-profile limit.”

## Root cause / current understanding

`addProfile` returns a sentence for each refusal. The import handler counts the refusals and drops the sentences.

## Expected behavior

One line for each refused profile: its key and the sentence. The check before the import already shows them, and says how many places are left.

## Affected paths and ownership

- `_static/ai-assistant.js`: import handler

## Edge cases to cover

- more than a handful of refusals: the first five and a number
- keys and labels from the file are shown as text, never as HTML

## Proposed direction

Keep `{key, error}` for each refusal and list them under the message.

## Verification / acceptance criteria

- UI case `endpoints.import-names-refusals` passes and loses its `known` entry.
