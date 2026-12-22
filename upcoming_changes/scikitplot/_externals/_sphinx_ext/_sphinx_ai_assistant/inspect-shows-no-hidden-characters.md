---
title: "_sphinx_ai_assistant: Inspect does not show the hidden characters it announces"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Inspect does not show the hidden characters it announces

## Summary

"Invisible formatting characters detected (6) · Inspect" opens **Advanced**, which has only sizes and a button for old links.

## Why it matters

Confuses: hidden characters can carry instructions for a model. The reader is warned and cannot see where they are.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

Ask a question with U+202E, U+200B and U+2066, open the sheet, press the warning. **Advanced** opens with "JSON · 4 KB · 2 messages · source URL sanitized", the size limits and **Delete legacy local Share artifacts**. Pressing the main button shows the real list, in **Review before sharing**.

## Root cause / current understanding

The click handler of `warning` opens the panel `advanced`; `_refreshSummary` has the findings of `_privacyPreflightScan` and shows only their number.

## Expected behavior

**Inspect** shows which characters stand in which message.

## Affected paths and ownership

- `_static/ai-assistant.js`: `warning`, `_refreshSummary` in `_buildConversationShareSheet`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the six are three characters counted in `turns` and again in `records`: count each once
- many messages with findings
- characters that a language needs, such as the zero-width joiner

## Proposed direction

Open the existing review dialog from the warning. It already lists the findings.

## Verification / acceptance criteria

A Node test that presses the warning and reads the list.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
