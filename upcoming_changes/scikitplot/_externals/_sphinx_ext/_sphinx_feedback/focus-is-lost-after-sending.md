---
title: "_sphinx_feedback: the keyboard loses its place after sending"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "UI audit: feedback-widget (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_feedback"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_feedback: the keyboard loses its place after sending

## Summary

After a rating was sent by keyboard, the focus falls to the page body. The next Tab continues
somewhere else, and a screen reader starts reading the page.

## Why it matters

Readers who use only a keyboard lose their place on every rating.

## Current evidence

Seen twice, on the local builds of learn and of the main documentation, desktop, 2026-12-22:

1. Move to *Not helpful (-1)* with Tab, press Enter: after the thanks, `document.activeElement` is `body`.
2. The same with *Send feedback*: the button is hidden with its form and the focus falls to `body`.

Case: `feedback.keyboard-place`.

## Root cause / current understanding

Verified: `_static/sphinx-feedback.js` disables or hides the button that has the focus. `thenKeepFocus` moves the focus to the
status line, but only for *Try again* and *Don't send*.

## Expected behavior

The focus is on the status line, as after *Try again*, when it was in the widget before; it never moves
when the reader was already somewhere else.

## Affected paths and ownership

`scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_static/sphinx-feedback.js`; its tests
`tests/test_static_runtime.py`; the case named below.

## Constraints and non-goals

The page must not scroll. Both views of the widget (sidebar and page end) stay in step; only the used one
gets the focus.

## Edge cases to cover

A slow answer while the reader has moved on; a press by mouse; the second view; an error, where the
button stays usable.

## Proposed direction

Use `thenKeepFocus` for every control that is locked or hidden by its own press.

## Verification / acceptance criteria

`feedback.keyboard-place` passes without `known`.

## Documentation impact

none

## Release-note promotion

A fragment is required.
