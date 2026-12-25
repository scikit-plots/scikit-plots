---
title: "_sphinx_ai_assistant: A preview of YAML or TOML closes at once"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A preview of YAML or TOML closes at once

## Summary

**Share**, preview, YAML or TOML: a tab opens and closes at once, and a file with a name such as `3e0e2674-ef27-450a-94a1-9f3f840f7d63` is saved. The sheet says "Preview ready".

## Why it matters

Confuses the reader: it says that there is something to see, and there is nothing.

## Current evidence

Main commit `05fd59ec`, local build with the test proxy, Chrome. Seen on main and on learn.

| Format | Tab |
|---|---|
| HTML, JSON, Text | stays open |
| YAML, TOML | gone at once, a file is saved |

## Root cause / current understanding

The preview is a `blob:` address with the type of the format. Chrome shows `text/…` and JSON and downloads `application/yaml` and `application/toml` (`_EXPORT_FORMATS`).

## Expected behavior

A preview can be read, in every format.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_EXPORT_FORMATS`, and the local preview in `_buildConversationShareSheet`

## Constraints and non-goals

The type of a saved file stays as it is.

## Edge cases to cover

- **Open** on a preview that was made before
- letters outside ASCII: the type needs `charset=utf-8`

## Proposed direction

`text/plain;charset=utf-8` for the preview of a format that is no page.

## Verification / acceptance criteria

Remove `known` from `share.preview-of-yaml-stays` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
