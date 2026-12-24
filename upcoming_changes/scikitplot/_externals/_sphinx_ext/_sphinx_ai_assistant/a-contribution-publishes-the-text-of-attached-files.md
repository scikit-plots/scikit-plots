---
title: "_sphinx_ai_assistant: A contribution publishes the text of attached files"
status: open
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: A contribution publishes the text of attached files

## Summary

A contributed conversation holds the whole text of every file that was attached to a question. The sheet does not say it, no option controls it, and **Minimal** does not remove it. A rating of the same answer leaves it out.

## Why it matters

Leaks data: the content of a private file goes to a public dataset and may be used for training. The reader chose the most careful setting.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

1. Attach `notes.txt` ("The whale in this file is blue.") and ask "What color is it?".
2. **Contribute**, **Minimal**. The word "file" or "attached" stands nowhere above the preview.
3. The preview, and what the proxy stored, hold the question, then `<user-attachments>` and the text of the file.

The same answer, sent with **Send to the maintainers**, holds only the question.

## Root cause / current understanding

`_feedbackReviewPayload` takes the question out of the stored text with `_splitQuestionWithAttachments`. `_contributionQaRecord` and `_buildWholeConversationContributionRecord` take the stored text as it is.

## Expected behavior

The text of a file is not a part of a contribution, unless the reader ticks an option that names it. The option is off in every preset.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_contributionQaRecord`, `_buildWholeConversationContributionRecord`, `_reviewContentPreset`, `_buildReviewContentPrivacyControl`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- all three scopes: this Q&A, rated answers, whole conversation
- several files, a folder, an archive, a pinned page, marked text
- an answer that quotes the file: it is text of the conversation and stays
- a contribution that was sent before and is updated now

## Proposed direction

Use `_splitQuestionWithAttachments` in one function that all contributions and ratings share. Say "1 file was attached; its text is not sent". Source: `UI_DESIGN.md`, rule 8; `DESIGN.md`, rule 9.

## Verification / acceptance criteria

Remove `known` from `contribute.no-attached-text` in `docs_stack_ui_data/cases/assistant-contribute.json`. The same for the other two scopes in the unit tests.

## Documentation impact

the texts of the sheet

## Release-note promotion

One fragment, type `fix`.
