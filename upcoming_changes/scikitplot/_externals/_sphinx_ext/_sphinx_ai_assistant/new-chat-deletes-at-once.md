---
title: "_sphinx_ai_assistant: one press on \"Start a new chat\" deletes the conversation"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI cases of the docs stack (docs_stack_ui.py, 2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: one press on "Start a new chat" deletes the conversation

## Summary

"Start a new chat" is a small icon between "Open menu" and "Export conversation". One press
removes the conversation, the attached files, the pinned pages and the ratings from the page and
from the browser storage. Nothing asks and nothing can bring them back.

## Current evidence

`clearConversation()` in `_static/ai-assistant.js` clears `_TRANSCRIPT_KEY`,
`_FEEDBACK_STATE_KEY` and `_PINNED_PAGE_CONTEXT_KEY` at once. UI case `assistant.new-chat`.

A question that is typed and not sent yet is deleted too (UI audit: assistant-panel, 2026-12-22).
Undo has to bring it back.

## Expected behavior

The new chat starts at once, and a line in the panel says "Conversation closed. **Undo**". Undo
brings back the conversation as it was. It stays until the first question of the new chat is
sent. A confirmation dialog is the worse choice: readers start new chats often and rarely by
mistake.

## Edge cases to cover

- An empty conversation: no line.
- An answer still arriving: it is stopped; Undo shows what had arrived, marked as stopped.
- Attached files live in memory only: Undo keeps them within the same page view.
- A reload after "new chat": the old conversation is gone, as today.
- A conversation that was shared: its link belongs to the old conversation again after Undo.

## Verification / acceptance criteria

`assistant.new-chat` passes and loses its `known` entry.
