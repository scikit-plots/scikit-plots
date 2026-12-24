---
title: "_sphinx_ai_assistant: a long chat is drawn at once, and the page stands still for seconds"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "a chat with a very long answer was lost after a reload (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a long chat is drawn at once, and the page stands still for seconds

## Summary

When a kept chat is opened, the panel draws every message before the reader can do anything. With an
ordinary chat nobody notices. With one of megabytes the page does not answer for seconds.

## Current evidence

Chrome on two processors, longest pause after a reload:

| Chat | Elements in the panel | Longest pause |
|---|---|---|
| 2 questions, short answers | 4,479 | 0.1 s |
| 1 question, an answer of 110,000 letters | 6,421 | 0.2 s |
| 100 questions, answers of 2,000 letters | 59,431 | 0.9 s |
| 39 questions, answers of 45,000 letters | 59,089 | 1.6 s |
| 100 questions, answers of 45,000 letters | 145,831 | 4.3 s |

## Root cause / current understanding

`_replayTranscript` in `_static/ai-assistant.js` calls `_renderBubble` for all messages in one go.

## Expected behavior

The end of the chat is there at once and can be used. Earlier messages follow without a jump of what is read.

## Edge cases to cover

- ratings, versions and *Ask again* go by the position of an answer: it must not depend on what is drawn
- search in the page, export, sharing and a link to an answer before all of it is drawn
- a reader who scrolls up at once; a screen reader; a phone

## Proposed direction

Draw the last messages, then the earlier ones in small parts while the browser is idle.

## Verification / acceptance criteria

No pause above 0.2 s for the last row of the table; the UI cases `chats.*` and `answer.*` pass on both sites.

## Release-note promotion

Required: readers feel it.
