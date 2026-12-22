---
title: "_sphinx_ai_assistant: A published link shows the names of attached files and pages"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A published link shows the names of attached files and pages

## Summary

**Global link** publishes the name, type and size of every file and page that was attached to a question. No option of the sheet controls it, no text says it, and **Minimal** does not remove it.

## Why it matters

Leaks data: a name such as `salary-Jane-Doe.csv` becomes public. The reader chose the most careful setting.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. Attach a file `salary-Jane-Doe.csv` and ask a question.
2. **Export conversation**, any format, **Global link**, **Content & privacy**, **Minimal**. No box is ticked.
3. **Create global link**.

The request to `/v1/share` has no page title in `session`, but `resources.items` holds `salary-Jane-Doe.csv`, `text/csv`, 7 bytes, and the title of the page. The page of the link shows both to everybody. The self-contained link and the saved file take the same list.

## Root cause / current understanding

`_buildConversationSnapshot` cleans the list with `_sanitizeShareResourceManifest`, which removes only the address of a page. The content options have no entry for attachments, and **Page title** acts on `session.page_title` alone.

## Expected behavior

What is not ticked is not in the shared copy. **Minimal** and **Standard** say "1 file" at most.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_buildConversationSnapshot`, `_normalizeConversationContentOptions`, `_conversationContentPreset`, `_sanitizeShareResourceManifest`, `customControls`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a folder and an archive: `relativePath` and `archiveName`
- a file name that stands in the answer: it is text of the conversation and stays
- the page title as the name of a page resource
- links that were published before

## Proposed direction

One new option **Names of files and pages**, off in **Standard** and **Minimal**. When off, the list keeps the numbers and drops names, paths, types and addresses. Source: `UI_DESIGN.md`, rule 8.

## Verification / acceptance criteria

Remove `known` from `share.minimal-hides-file-names` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
