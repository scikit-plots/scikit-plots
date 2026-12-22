---
title: "_sphinx_ai_assistant: after a reload every answer belongs to the last question"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-answer"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: after a reload every answer belongs to the last question

## Summary

After a reload or on the next page, **Retry**, **Share**, the ratings, **Bookmark** and **Contribute this Q&A** of every older answer use the question that was asked last.

## Why it matters

Pays for the wrong question, shares a question with an answer that does not belong to it, and stores wrong pairs as training data. Nothing on the screen shows it. Bookmarks set before are gone.

## Current evidence

Main commit `a26564c0`, local build with the test proxy, Chrome, main and learn, computer and phone unless a line says otherwise. Each was seen at least twice.

- Ask "Question ONE?" and "Question TWO?", reload. First answer, **More**, **Share**: the clipboard holds `Q: Question TWO?` with the answer to ONE.
- First answer, **More**, **Retry**: "Question TWO?" is sent.
- Bookmark the first answer, reload: the menu says "Bookmark this answer" again, although its mark is still in `localStorage`.

## Root cause / current understanding

`_replayTranscript` calls `_renderBubble` without the question. `_renderBubble` then looks for the last `user` entry of the whole `_transcript`, which is right only for a new answer. `_answerBookmarkId` hashes that question, so the mark is not found.

## Expected behavior

An answer keeps its question for as long as it exists.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_replayTranscript`, `_renderBubble`

## Constraints and non-goals

No change of the stored format is needed: the order of the transcript already says which question belongs to which answer.

## Edge cases to cover

- an error between two answers
- the same question asked twice
- a question with attachments, whose stored text is longer than the shown one
- a transcript that was cut at its beginning, so the first entry is an answer

## Proposed direction

`_replayTranscript` walks the transcript once and passes the last question it has seen.

## Verification / acceptance criteria

Remove `known` from `answer.question-after-reload` and `answer.bookmark-after-reload` in `docs_stack_ui_data/cases/assistant-answer.json`; they pass on both sites.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
