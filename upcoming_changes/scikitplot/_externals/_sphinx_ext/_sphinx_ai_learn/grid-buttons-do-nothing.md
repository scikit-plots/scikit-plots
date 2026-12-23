---
title: "_sphinx_ai_learn: the grid buttons 4 and 5 never give four or five columns"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the grid buttons 4 and 5 never give four or five columns

## Summary

Collections and bookmarks have four buttons for the number of columns. **4** and **5** give the same three columns as **3**. On a phone and a tablet none of the four does anything.

## Why it matters

Confuses: a pressed button that shows another number than the page.

## Current evidence

Main commit `add5799f`, Chrome, twenty records in *Currently Reading*. Seen twice.

| Window | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| 390 px | 1 | 1 | 1 | 1 |
| 768 px | 2 | 2 | 2 | 2 |
| 1280 px | 2 | 3 | 3 | 3 |
| 1920 px | 2 | 3 | 3 | 3 |

## Root cause / current understanding

`topic.css` needs a list of 64 rem for four and 78 rem for five columns. The theme's text column is narrower in every window.

## Expected behavior

As many columns as fit, without a button: `grid-template-columns: repeat(auto-fill, minmax(min(100%, 18rem), 1fr))`.

## Proposed direction

Remove `user-library-grid-control.html`, `gridColumns` and `applyGridColumns` in `topic.js`, the rules for `data-grid-columns` and the stored value `library-grid-columns`. This removes about thirty-five lines.

## Verification / acceptance criteria

Remove `known` from `catalogue.no-grid-buttons`; the number of columns is 1, 2 and 3 at 390, 768 and 1280 px.

## Release-note promotion

Required: readers see it.
