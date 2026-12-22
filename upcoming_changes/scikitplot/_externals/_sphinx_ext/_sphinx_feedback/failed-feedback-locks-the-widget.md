---
title: "_sphinx_feedback: one failed submission locks the feedback widget"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_feedback"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_feedback"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_feedback: one failed submission locks the feedback widget

## Summary

Priority 2. When the feedback service fails once, the reader can only press the same thumb
again. The other thumb and the detailed form stay disabled, also after a reload, and nothing
says how to continue.

## Current evidence

Real browser, feedback service answering 503:

- Message: "Unable to confirm feedback delivery: Page feedback storage is temporarily
  unavailable. Retry will reuse the same feedback id."
- Enabled: "Not helpful" (the button already pressed). Disabled: "Helpful", "Detailed feedback
  options". The same after a reload.
- No button is called "Retry", and no way to change the answer or give up exists.

Code: `_static` feedback script, the `hasPending` branches.

## Root cause / current understanding

Verified: the lock prevents counting one reader twice after a lost reply. That protection is
right; it only lacks a way out and plain words.

## Expected behavior

- The message says "We could not save your feedback. Nothing was lost." with **Try again** and
  **Cancel**.
- *Try again* sends the same feedback with the same id, so it is never counted twice.
- *Cancel* asks the service whether the first attempt arrived. If it did, that is shown; if not,
  the widget is free again. Without an answer the widget stays usable, and the new answer replaces
  the pending one under the same id.
- A pending submission is retried by itself, once, on the next page load.

## Edge cases to cover

Offline, a 429 with a wait time, the reply lost after the feedback was stored, two tabs, a page
rebuilt in between.

## Verification / acceptance criteria

A test per case; the counter never counts one reader twice.

## Release-note promotion

A fix fragment.
