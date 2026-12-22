---
title: "_sphinx_ai_assistant: Export and Save file give different files, and Share link opens a preview"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Export and Save file give different files, and Share link opens a preview

## Summary

The same words lead to different results. A file from **Export conversation** has a session number and is saved without the check for keys and hidden characters; **Save file** in the sheet has no session number and runs the check. And with **Share link** chosen, a format opens the sheet with **Local preview**, not with a link.

## Why it matters

Confuses, and a file that is passed on can hold a key that the other way would have found.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

- Mode **Download**, **JSON**: `session.id` and every `session_id` are set. In the sheet, **Save file**, **Save JSON**: both are `null`.
- The message after the first: "JSON exported — load with pd.DataFrame(data[“records”])". After the second: "JSON saved locally as ai-conversation-local-save-json-…".
- The menu's last line says **Share link** in a new browser. A press on **HTML** opens the sheet; the marked destination is **Local preview**, the button says **Open preview**.

## Root cause / current understanding

`_downloadConversationFormat` calls `_buildConversationSnapshot()` without options and without `_privacyPreflightReview`. The sheet ends its construction with `_selectDestination('local')`.

## Expected behavior

One way to save, one content, one message. What the menu says is what the sheet has chosen.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_downloadConversationFormat`, `_buildExportDropdownBtn`, `_buildShareExportSection`, `_buildExportModeControl`, `_buildConversationShareSheet`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a site that takes no shared links: the menu must not offer them
- the stored mode of a reader (`ai-assistant-export-link-mode`)

## Proposed direction

Remove the mode. The menu lists the formats, each press saves the file through the function of the sheet, and a last entry **Share a link…** opens the sheet with the link chosen. That removes the switch, its stored value and the second list of formats in the page's **Share** sheet. Source: `UI_DESIGN.md`, rules 1 and 3.

## Verification / acceptance criteria

Remove `known` from `share.link-mode-chooses-a-link` in `docs_stack_ui_data/cases/assistant-share-export.json`.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
