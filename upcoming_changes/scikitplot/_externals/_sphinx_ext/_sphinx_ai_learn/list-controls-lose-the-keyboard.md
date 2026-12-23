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

Four controls are switched off, hidden or replaced by their own press. The keyboard then falls back to the top of the page.

## Why it matters

Stops readers who use a keyboard or a screen reader: a second Enter on **Load 12 more** does nothing, and they start again at the header. WCAG 2.2, 2.4.3.

## Current evidence

Main commit `add5799f`, Chrome, template and learn. Each seen twice: `document.activeElement` is `body` afterwards.

| Control | What its press does to it |
|---|---|
| **Load 12 more** of a list | it is disabled while the page loads |
| **Load 12 more** of prompts, skills and collections | it is hidden when nothing is left |
| **Reset** | the options that hold it close |
| Reading status and bookmark in a collection | the whole list is written anew |

## Root cause / current understanding

`topic.js`: `loadMore.disabled = loading` in `apply`; `button.hidden` in `render`; `setFilterOptions(false)` in the handler of Reset; `host.replaceChildren()` in `render` of the library.

## Expected behavior

- While a page loads, the button stays focusable (`aria-disabled`, `aria-busy`) and ignores presses.
- When it goes away, the keyboard is on the first new record.
- After Reset it is on the button that opens the options, or the options stay open.
- After a change in a collection it is on the same control, or on the next record when this one has left.

## Verification / acceptance criteria

Remove `known` from `catalogue.keyboard-after-load-more` and `catalogue.keyboard-after-reset`; add a case for a collection.

## Seen in the library

Main commit `59d8da66`, Chrome, template and learn, each seen twice.

- A list box that is closed changes at every arrow. The first one rebuilds the card, so three arrows from *Unread* give *Want to Read* and
  *Completed* cannot be reached.
- A mark that another tab changes rebuilds the page and takes the keyboard too.

Case: `library.keyboard-stays`.

## Release-note promotion

Required: readers notice it.
