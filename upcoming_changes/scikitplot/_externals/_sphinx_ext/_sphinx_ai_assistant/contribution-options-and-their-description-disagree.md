---
title: "_sphinx_ai_assistant: What the sheet says it sends does not follow its options"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: What the sheet says it sends does not follow its options

## Summary

**Included after review** lists ratings, notes, model and page, also when **Minimal** has taken them out. **Reviewer note** does nothing for **This Q&A** and **Rated answers**: the comment of the rating is sent although it is not ticked.

## Why it matters

The reader cannot trust the summary, only the code view. Who takes out the note still publishes it.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

1. Rate an answer with the comment "COMMENT-X". **Contribute**, **Rated answers**.
2. Take the tick from **Reviewer note**. The preview still holds "COMMENT-X".
3. **Minimal**: the preview has no comment, model or page. The text beside it still names all three.

## Root cause / current understanding

`_setIncludedText` looks at the scope alone. `_applyContributionContentOptions` uses `includeNotes` only for a conversation; the comment of a rating follows `includeRatings`.

## Expected behavior

One list, made from the content that would be sent. An option that has no effect in a scope is not shown there, and an option about notes acts on every note.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_setIncludedText`, `_applyContributionContentOptions`, `_buildReviewContentPrivacyControl`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- ratings on, notes off: the thumb is sent and the comment is not
- a comment in a whole conversation (`feedback.note`)
- nothing optional is left

## Proposed direction

Make the text from the payload, not from the scope.

## Verification / acceptance criteria

Remove `known` from `contribute.description-follows-options` in `docs_stack_ui_data/cases/assistant-contribute.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
