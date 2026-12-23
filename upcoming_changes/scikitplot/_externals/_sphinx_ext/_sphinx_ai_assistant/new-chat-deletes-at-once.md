---
title: "_sphinx_ai_assistant: one press on \"Start a new chat\" deletes the conversation"
status: in-progress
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

## Expected behavior

*Start a new chat* deletes nothing. The chat goes into a list, **Chats**, and the empty panel offers the last
three under *Go on with*. So there is nothing to undo, and no question to answer first.

## Decided direction (2026-12-23)

Undo was the first idea. It ends with the first question of the new chat, which is when a reader notices what is
missing. Every assistant that people know has a list instead.

1. **One choice, three places.** *On this device* (90 days), *In this tab* (as today, the default), *Nowhere*. The
   site sets the default, the reader decides. Nothing is written to the device before the reader chose it.
2. **The chats are where the choice says.** Whoever goes back from the device to the tab is told how many chats
   that deletes, and can cancel.
3. **A chat is its questions and answers, the ratings, the pinned pages and the unsent text.** Its identifier stays, so a
   shared link and its *Delete link* belong to it again when it is opened.
4. **Two tabs.** Each write names the version it saw. A chat that went on in another tab is kept as a second
   chat, not overwritten. A chat that was deleted in another tab is not written again.
5. **What looks like a key or a password is not kept**, although the reader sent it.

## Edge cases to cover

- An empty conversation: no entry. Text that is typed and not sent stays in the field.
- An answer still arriving: it is stopped; the chat shows what had arrived, marked as stopped.
- Images, audio and videos of a chat stay as long as the chat, a video that is being made included.
- A browser that refuses its database, or clears it: said once, the chat goes on in the tab.
- A chat from an older version of the panel, and a damaged one: the others still open.
- 1,000 chats, and one with 2,000,000 characters.

## Verification / acceptance criteria

`assistant.new-chat` passes and loses its `known` entry. On main and learn, computer and phone: a chat is found
after its tab was closed; *In this tab* leaves nothing on the device; *Delete all* leaves nothing anywhere.
