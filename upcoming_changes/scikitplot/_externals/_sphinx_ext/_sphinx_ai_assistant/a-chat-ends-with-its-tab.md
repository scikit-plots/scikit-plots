---
title: "_sphinx_ai_assistant: a kept chat cannot leave its device, and three things do not go with it"
status: planned
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of storage for the whole docs stack (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a kept chat cannot leave its device, and three things do not go with it

## Summary

Earlier chats are in a list now, in the tab or on the device, as the reader chooses (*Chats* in the menu,
`README.md`, "Chats"). Two things are left: a way to take them to another device or address, and
three small records that still live beside the chat they belong to.

## Current evidence

`_static/ai-assistant.js`:

- the store is IndexedDB of one address in one browser (`ai-assistant-v1`). Another computer, another browser or
  a new address of the site starts with an empty list. *Export* writes one chat, and the panel cannot open it
- Safari deletes what a script stored after seven days of use without a visit to the site
  (<https://bugs.webkit.org/show_bug.cgi?id=276998>), so "on this device" can end earlier than the reader chose
- the codes to take a rating or a given chat back (`_ACTIVE_FEEDBACK_REVIEW_KEY`, `_ACTIVE_CONTRIBUTION_REVIEW_KEY`)
  are in the tab and are found by the position of the answer in the open chat. After the chat was put away and
  opened again, *Withdraw* is gone
- a bookmark is a number made of the address, the question and the answer (`_answerBookmarkId`). The same
  answer has no mark on the next page, and no list shows what is marked
- the draft of a question belongs to the tab, not to the chat

## Expected behavior

1. **All chats are one file.** *Save all chats* writes it, *Open* reads it here, on another device or on another
   site. What is there already is not doubled. The file says what it holds and is checked before it is read.
2. **A folder on the disk**, kept up to date, where the browser allows it.
3. **What belongs to a chat goes with it:** the codes to take something back, and the marks. *Chats* can show
   the marked answers of all chats.

## Affected paths and ownership

`_static/ai-assistant.js` (`_openChatRecord`, `_takeChat`, `_buildChatsSheet`, `_answerBookmarkId`, the two review
maps), `README.md`, the user guide.

## Constraints and non-goals

- Never in a repository and never at the proxy: a chat is private (`STORAGE.md`, rule 9).
- A code to take something back is a key. It is never in an exported file unless the reader asks for it.
- A file is untrusted: size, version, number and form are checked, text stays text, nothing is run.

## Edge cases to cover

- a file with 1,000 chats; a chat that is newer here than in the file; a damaged entry between good ones
- a file from a newer version of the panel; a file made by somebody else
- a folder that was moved or whose permission ended
- a code whose server forgot it (`a-shared-link-ends-with-the-server.md`)

## Proposed direction

1. The codes and the marks move into the record of the chat.
2. Save and open the file: the records of the store, with version and checksum in the head.
3. The folder on the disk.

## Verification / acceptance criteria

UI cases on main and learn, computer and phone: a file goes from one site to the other and back without a
double; a rating is taken back after its chat was put away and opened again; a mark is found from another page.

## Release-note promotion

Required: readers see it.
