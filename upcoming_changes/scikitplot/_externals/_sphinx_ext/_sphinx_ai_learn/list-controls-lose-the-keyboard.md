---
title: "_sphinx_ai_learn: the keyboard is lost when a list control is pressed"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the keyboard is lost when a list control is pressed

## Summary

The reading status and the bookmark of a card are replaced by their own press. The keyboard then falls back to the top of the page.

## Why it matters

Stops readers who use a keyboard or a screen reader: they start again at the header. WCAG 2.2, 2.4.3.

## Current evidence

Main commit `add5799f`, Chrome, template and learn. Seen twice: `document.activeElement` is `body` after a press, because the whole list is written anew.

## Root cause / current understanding

`topic.js`: `host.replaceChildren()` in `render` of `[data-user-library]`.

## Expected behavior

After a change in a collection the keyboard is on the same control, or on the next record when this one has left.

## Verification / acceptance criteria

A case for a collection. More cards already lead the keyboard to the first new one (`test_long_lists_js.py`).

## Seen in the library

Main commit `59d8da66`, Chrome, template and learn, each seen twice.

- A list box that is closed changes at every arrow. The first one rebuilds the card, so three arrows from *Unread* give *Want to Read* and
  *Completed* cannot be reached.
- A mark that another tab changes rebuilds the page and takes the keyboard too.

Case: `library.keyboard-stays`.

## Release-note promotion

Required: readers notice it.
