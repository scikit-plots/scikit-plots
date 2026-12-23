---
title: "_sphinx_ai_learn: a record page does not see what another tab changed"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-library"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a record page does not see what another tab changed

## Summary

A bookmark that is removed on the page *Bookmarks* is still "Bookmarked" on the record's own page in another tab. The reading status behaves the same.

## Why it matters

Confuses: the button says what is not true, and the first press on it seems to do nothing useful. Readers open several records in tabs and sort them later in *Bookmarks*.

## Current evidence

Main commit `59d8da66`, Chrome, template and learn. Seen twice on each.

1. Open a topic, press **Bookmark**.
2. In another tab open *Bookmarks* and press **Remove bookmark**.
3. The topic still says "Bookmarked", pressed. A press makes it "Bookmark", a second one "Bookmarked".

The pages *Bookmarks* and *Collections* do follow another tab.

## Root cause / current understanding

`topic.js`, `[data-learn-page]`, reads both values once. Only `[data-user-library]` listens to the event `storage`.

## Expected behavior

One function reads and writes the reader's marks and tells every control about a change, from this tab or another one.

## Verification / acceptance criteria

Remove `known` from `library.other-tab`.

## Release-note promotion

Required: readers see it.
