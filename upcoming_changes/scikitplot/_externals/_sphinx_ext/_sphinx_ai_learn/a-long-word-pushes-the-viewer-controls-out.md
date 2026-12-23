---
title: "_sphinx_ai_learn: a long word pushes the controls of the picture viewer out of the window"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a long word pushes the controls of the picture viewer out of the window

## Summary

On a phone, the title of a whiteboard with a word wider than the window makes the viewer as wide as the word. The picture moves to the right; the counter and **Next image** are outside.

## Why it matters

Stops the reader on a phone, rarely: long compound words, file names or addresses as titles. Titles that wrap are fine.

## Current evidence

Main commit `add5799f`, Chrome, 390 px, test site *many*, a word of 80 letters. Seen twice: **Next image** at 543 px, the counter at 528 px, the picture from 115 to 473 px.

## Root cause / current understanding

`.learn-lightbox` (`topic.css`) is a grid without columns, so its column grows with the longest word of `.learn-lightbox-caption`.

## Expected behavior

`grid-template-columns: minmax(0, 1fr)` for the viewer and `overflow-wrap: anywhere` for its caption.

## Verification / acceptance criteria

Remove `known` from `catalogue.viewer-long-word`.

## Release-note promotion

Required: a fix fragment.
