---
title: "_sphinx_ai_assistant: A new chat while a link is being made leaves an unknown public link and a dead button"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-share-export"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A new chat while a link is being made leaves an unknown public link and a dead button

## Summary

When the reader starts a new chat before the service has answered, the link is created, but nobody hears of it. The main button of the sheet then stays off for every destination until the page is loaded again.

## Why it matters

Leaks data and stops the reader: a public link exists for 30 days, its address and its key for deletion are thrown away, and nothing can be shared or saved in the sheet any more.

## Current evidence

Main commit `094ba252`, local build with the test proxy, Chrome. Seen on main and on learn, computer window, unless a line says otherwise.

1. Slow answer of `/v1/share` (3 s). **Global link**, **Create global link**.
2. Close the sheet, **Start a new chat**, wait, ask another question, open the sheet.

The service has stored the link. **Created artifacts** says "No managed artifacts in this page session." **Create global link** is disabled, **Save JSON** too.

## Root cause / current understanding

In the click handler of `primaryBtn`, `success` and `failure` return at once when the conversation has changed. They do so before `primaryBtn.disabled = false` and before the link is recorded.

## Expected behavior

The link appears in the list with **Revoke**, with a message that it belongs to the earlier conversation. The button works again after every answer.

## Affected paths and ownership

- `_static/ai-assistant.js`: `success`, `failure` in `_buildConversationShareSheet`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- the failure after a new chat
- an update instead of a new link
- the reader leaves the page while the link is made

## Proposed direction

Record the link first, whatever the conversation is now; only the result box depends on the conversation. Free the button in one place for all ways out.

## Verification / acceptance criteria

A Node test with a service that answers after the reset. The UI tool has no slow answers.

## Documentation impact

none, except the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
