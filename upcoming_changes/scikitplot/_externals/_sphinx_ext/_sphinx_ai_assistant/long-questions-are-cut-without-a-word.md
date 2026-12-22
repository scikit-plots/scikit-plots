---
title: "_sphinx_ai_assistant: a question over 4,000 characters is cut and the rest is gone"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-panel"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a question over 4,000 characters is cut and the rest is gone

## Summary

The panel sends the first 4,000 characters, adds “… [truncated]” and empties the field. Nothing warns before sending.

## Why it matters

Loses work and money. A long question usually is pasted code or an error first and the actual question last: exactly that part is cut, and the model answers something else.

## Current evidence

Main commit `4366d414`, local build with the test proxy, Chrome.

- Main and learn: about 5,000 characters ending in “Which line is wrong?”: the request and the shown question end in “word… [truncated]”, folded behind **Show more**.
- **Edit and resend this question** brings back the cut text only.

## Root cause / current understanding

`handleAIPanelSubmit`: `MAX_CHARS = 4000`, `rawText.slice(0, MAX_CHARS)`; the field has no counter and no limit.

## Expected behavior

Nothing is cut in silence. The reader sees that the text is too long, and by how much, before it is sent, and the text stays in the field; or the whole text goes as an attached text, which has its own, shown limit.

## Affected paths and ownership

- `_static/ai-assistant.js`: `handleAIPanelSubmit`

## Edge cases to cover

- 4,000 is counted in UTF-16 units and can split an emoji
- a limit of the endpoint that is lower

## Proposed direction

A counter from about 90 % of the limit, and Send that explains instead of sending. The limit becomes a setting next to the other panel limits.

## Verification / acceptance criteria

Remove `known` from `panel.long-question` in `docs_stack_ui_data/cases/assistant-panel.json`; the cases pass on both sites. Compare `_sphinx_feedback/long-comments-are-cut-without-a-word.md`.

## Release-note promotion

Required: readers see it.
