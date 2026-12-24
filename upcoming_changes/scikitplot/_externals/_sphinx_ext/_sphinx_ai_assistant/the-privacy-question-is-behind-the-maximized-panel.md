---
title: "_sphinx_ai_assistant: The privacy question is behind the maximized panel"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-contribute"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: The privacy question is behind the maximized panel

## Summary

In the maximized panel the dialog **Review before sending** opens behind the panel. Nobody sees it. A question with a mail address, a number or hidden text is not sent, and nothing says why.

## Why it matters

Stops the reader: **Send** does nothing. The keyboard is in the hidden dialog, so that Tab, Tab, Enter presses **Send unchanged** without anybody seeing it.

## Current evidence

Main commits `0971d7fc` and `6634bfbf` (with #1449), local build with the test proxy, Chrome. Seen on main and on learn. Computer and phone.

1. Open the Assistant, **Maximize panel**.
2. Ask "Write to jane.roe@example.net" and press Enter.

Nothing happens. The dialog is in the page and has the focus, but at the place of each of its three buttons lies the panel. The same with **Submit for review** of a contribution. In the panel of normal size all three can be pressed.

## Root cause / current understanding

The dialog is a child of `body` with `z-index: 100020`. The maximized panel has `2147483500`. The preview of a file had the same problem and has `2147483647` since then, with a comment that says why.

## Expected behavior

The question is above the panel in every size.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-privacy-preflight-overlay`
- `_static/ai-assistant.js`: `_privacyPreflightReview`

## Constraints and non-goals

Only what this note names. The other findings of the audit have their own notes.

## Edge cases to cover

- every way that asks: a question, a file, a shared page, a contribution
- the dialog above an open preview of a file
- the panel in its isolated frame

## Proposed direction

Smallest: the number of the preview for the overlay too. Better: a `dialog` element with `showModal()`, which is above everything without a number and keeps the keyboard inside. Source: [HTML, the dialog element](https://html.spec.whatwg.org/multipage/interactive-elements.html#dom-dialog-showmodal).

## Verification / acceptance criteria

Remove `known` from `contribute.question-in-maximized-panel` in `docs_stack_ui_data/cases/assistant-contribute.json`.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
