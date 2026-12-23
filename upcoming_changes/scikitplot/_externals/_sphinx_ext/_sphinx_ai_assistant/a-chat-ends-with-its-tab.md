---
title: "_sphinx_ai_assistant: a chat ends with its tab, and there is no list of earlier ones"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of storage for the whole docs stack (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a chat ends with its tab, and there is no list of earlier ones

## Summary

The panel keeps one conversation, in the tab. Closing the tab, or a press on *Start a new chat*, ends it.
Nobody can go back to what the assistant explained last week. Every assistant that readers know from
elsewhere has a list of earlier chats.

## Current evidence

`main` at `81a6df44`, `_static/ai-assistant.js`:

- the conversation, its ratings, the pinned pages and the unsent question are in `sessionStorage`
  (`_TRANSCRIPT_KEY` and its neighbours), at most 200 entries and 2,000,000 characters
- *Remember conversation* (`panelRememberConversation`) is on by default and means this tab only
- bookmarked answers are in `localStorage`: the one thing that stays, without the question around it
- the only way to keep a chat is to export a file; the panel cannot open it again

## Expected behavior

1. **On this device.** Earlier chats are in a list: title, page, date. Opening one goes on with it. The title is
   the first question; it can be changed.
2. **The reader decides.** The first chat that would be kept asks once: keep chats on this device, or only in
   this tab. On a computer that others use the answer is "only in this tab". Off means nothing is written.
3. **Forgetting works.** Delete one, delete all, and by itself after a time that is shown (90 days). Nothing is
   sent anywhere.
4. **A copy is a file.** *Save all chats* writes one file, *Open* reads it on another device or site. Where the
   browser allows it, a folder on the disk that is kept up to date.
5. *Start a new chat* puts the chat into the list instead of deleting it. That closes
   `new-chat-deletes-at-once.md` in a better way than an undo.

## Affected paths and ownership

`_static/ai-assistant.js` (`_saveTranscript`, `clearConversation`, the menu, export), `ai-assistant.css`,
`__init__.py` (`panel_persist`, `panelRememberConversation`), the docs of privacy.

## Constraints and non-goals

- Never in a repository and never at the proxy: a chat is private (`STORAGE.md`, rule 9).
- IndexedDB, not `localStorage`: a chat with files has megabytes, and `localStorage` has 5 MB for the whole site,
  the theme and the search included. AI Learn has a store of this kind (`draft-store.js`).
- Secrets that the panel hides before sending are hidden in what is kept, too.

## Edge cases to cover

- two tabs with the same chat; a chat that is open while it is deleted in the other tab
- a browser that refuses its database, or clears it: say so once, go on in the tab
- a chat from an older version of the panel, a damaged entry, a file made by somebody else
- the site moves to another address: its chats stay behind, the file is the way across
- 1,000 chats; a chat of 2 MB; a title from right to left

## Proposed direction

1. The store and the list, with *Start a new chat* on top of it.
2. Save and open a file (the JSON of the export, version and checksum in its head).
3. The folder on the disk.

## Verification / acceptance criteria

UI cases on main and learn, computer and phone: a chat is found after the tab was closed; "only in this tab"
leaves nothing in the browser's storage; delete all leaves nothing; a file goes from one site to the other.

## Release-note promotion

Required: readers see it.
