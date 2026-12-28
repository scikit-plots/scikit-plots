---
title: "_sphinx_ai_learn: the bookmarks and collections of a reader have no search"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-library"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the bookmarks and collections of a reader have no search

## Summary

*Bookmarks* and the reading collections show the newest first and can be made longer, but a reader cannot search or filter them. This is
what is left of a larger note, which gave this file its name: since #1556 a mark keeps its title and its day.

## Why it matters

With a hundred bookmarks a reader who knows a word of the title still has to look through all of them.

## Current evidence

Main commit `b4e36005`, and the same after #1556: `user-library.html` has no search field, and the library in `topic.js` knows no question
and no filter. The lists of records have both (`explorer.js`).

## Expected behavior

- The search and the filters of the lists work in *Bookmarks* and in each collection.
- A record that the site no longer has is found by the title that its mark kept.

## Proposed direction

Use `explorer.js`, not a second search. It takes its records from `learn-catalog.js`, so the copy of the catalog in each of the five pages
goes at the same time. Today that copy has 3.5 KB for 10 records and 13 KB for 54 (sites *template* and *many* of `docs_stack_ui.py`), so it
grows with the site.

## Edge cases to cover

Nothing fits; a marked answer, which is no record; a record that is gone; a page that was opened from a disk; without storage.

## Verification / acceptance criteria

A case in `docs_stack_ui_data/cases/learn-library.json`: twenty bookmarks, a word, one left.

## Release-note promotion

Required: readers see it.
