---
title: "_sphinx_ai_assistant: Copy says "Copied!" when nothing was copied"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: Copy says "Copied!" when nothing was copied

## Summary

When the browser refuses the clipboard, the copy buttons still show "Copied!". For code and for a question the message says "Markdown copied to clipboard!". **Share** says nothing at all when the browser refuses to share.

## Why it matters

Loses work: the reader closes the page and pastes something old.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- Clipboard refused in the browser and `execCommand` returning `false`: **Copy this answer** shows a check mark and "Markdown copied to clipboard!"; **Share** shows "Q & A copied — ready to share."
- After the refused copy the keyboard is on the page body.
- **Copy code** with a working clipboard copies the code and reports "Markdown copied".
- `navigator.share` refused with `NotAllowedError`: no message, nothing copied.
- UI audit assistant-share-export, commit `094ba252`: **Copy link** and **Copy data link** in **Save or share conversation** say "Markdown copied to clipboard!". **Copy link** in the page's **Share** sheet says nothing.

## Root cause / current understanding

`fallbackCopy` and `execCmdCopy` in `_shareAnswer` ignore the return value of `document.execCommand("copy")`, which is `false` when it did not work; it does not throw. Both take the focus with a hidden text field and do not give it back. The message is one fixed text. `_shareAnswer` treats `NotAllowedError` (refused) like `AbortError` (cancelled by the reader).

## Expected behavior

A check mark only after the clipboard has the text. Otherwise: "Your browser did not allow copying. Select the text and press Ctrl+C." The message names what was copied.

## Affected paths and ownership

- `_static/ai-assistant.js`: `copyToClipboard`, `fallbackCopy`, `_shareAnswer`

## Constraints and non-goals

One copy function for the panel; `_shareAnswer` has its own second one.

## Edge cases to cover

- a page inside a frame without the clipboard permission
- an address without HTTPS
- a very long answer

## Proposed direction

Return a result from one `copyText(text)`; callers say what they copied. Give the focus back in the fallback.

## Verification / acceptance criteria

Remove `known` from `answer.copy-code-says-code` in `docs_stack_ui_data/cases/assistant-answer.json`. The refused clipboard is tested with Node, because the tool cannot take a permission away from a page.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
