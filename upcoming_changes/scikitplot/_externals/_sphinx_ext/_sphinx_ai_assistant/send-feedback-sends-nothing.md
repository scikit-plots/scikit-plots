---
title: "_sphinx_ai_assistant: "Send feedback" sends nothing"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
decision: "Does the button only save (then its name is Save), or does it send as well?"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: "Send feedback" sends nothing

## Summary

The button below a rating with a comment says **Send feedback**. It saves both in the browser. After it, "Thanks for your feedback!" and, smaller, "Saved in this browser only" with a second button that does send.

## Why it matters

Confuses the reader: who stops at the thanks believes that the maintainers got the comment. They never do.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn.

1. **Feedback options**, **Show detailed feedback form**, a face, a comment.
2. **Send feedback**. No request leaves the browser.
3. **Send to the maintainers** below the thanks sends it.

## Root cause / current understanding

The rating became local, and the words of the button and of the thanks stayed: `panelFeedbackSubmit` in the page, `ai_assistant_panel_feedback_submit` in `docs/source/conf.py` and its default in the extension.

## Expected behavior

The button says what it does: **Save**, or it sends. The thanks come when something has arrived.

## Affected paths and ownership

- `_static/ai-assistant.js`: `_rebuildFeedbackFormIn`, `_showFeedbackThanks`
- `__init__.py`: the defaults of `panelFeedbackSubmit` and `panelFeedbackThanks`
- `docs/source/conf.py`: `ai_assistant_panel_feedback_submit`, `ai_assistant_panel_feedback_thanks`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- a site without a place for ratings: then only saving is possible
- the switch **Maintainer feedback review** is on: the button does send
- a site that has set its own words

## Proposed direction

Two ways, the maintainer decides. (a) Rename to **Save**. (b) One press for both, as in AI Learn: the form says what becomes public and its button sends. (b) takes a step away and is what `UI_DESIGN.md`, *A rating*, describes for the other bars. Source: rule 1.

## Verification / acceptance criteria

Remove `known` from `contribute.label-of-the-form` in `docs_stack_ui_data/cases/assistant-contribute.json`. Other cases press this button by its name and need the new one.

## Documentation impact

the settings in the README of the extension

## Release-note promotion

One fragment, type `fix`.
