---
title: "_sphinx_ai_assistant: leaving the page during an answer leaves a false error in the conversation"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: leaving the page during an answer leaves a false error in the conversation

## Summary

When the reader goes to another page or reloads while an answer is being written, the conversation then says: “The browser could not reach the AI endpoint. Check network access, CORS, and Endpoint Configuration.”

## Why it matters

Confuses, and sends readers to settings that are fine. The message stays in the conversation, in its exports and in shared copies. The answer was paid for and is not shown.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn: model *Stub · slow*, send, reload within a second, open the panel: the false message stands under the question.

## Root cause / current understanding

The browser ends the request when the page goes away; `fetch` then fails with a `TypeError`, not with an `AbortError`. The error path takes it for a network failure and saves it to the transcript in the last moment of the page.

## Expected behavior

The question says “Stopped because the page was left” and offers to ask again. No error is saved.

## Affected paths and ownership

- `_static/ai-assistant.js`: the `catch` of `handleAIPanelSubmit`, the message at line 558

## Edge cases to cover

- a real network failure during a visible page stays an error
- going back to a page that the browser kept alive (`pageshow` with `persisted`)
- iOS sends `pagehide` when the app is changed

## Proposed direction

Listen to `pagehide` while a request runs: mark the turn as left, abort the request, save that state. The error path does nothing for a marked turn.

## Verification / acceptance criteria

Remove `known` from `panel.leave-while-answering` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites.

## Release-note promotion

Required: readers see it.
