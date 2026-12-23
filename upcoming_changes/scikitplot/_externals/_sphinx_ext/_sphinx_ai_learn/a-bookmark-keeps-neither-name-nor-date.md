---
title: "_sphinx_ai_learn: a bookmark keeps neither the name nor the date of what was saved"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-library"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a bookmark keeps neither the name nor the date of what was saved

## Summary

A bookmark is the word `true` under the identifier of a record. When a site removes or renames the record, the bookmark is no longer shown and nothing says so. The others stand in the order of their titles, not of the days they were saved.

## Why it matters

Loses: the reader remembers that something was saved and finds no trace of it, not even its name. With a hundred bookmarks the one of yesterday is hard to find.

## Current evidence

Main commit `59d8da66`, Chrome, template and learn. Each seen twice.

- Three records saved, one of them no longer in the catalog: "Showing 2 of 2 bookmarks in this browser." The third is still in the storage, for good.
- Reading states: the same. A finished record that is gone also leaves the count of *Completed*.
- Sixteen bookmarks of the test site *many* stand from *Alder* to *Pine*, whatever was saved last. There is no search on the page.

## Root cause / current understanding

`topic.js`, `[data-user-library]`: `render` goes through the records of the page and asks for each whether it is saved. What is saved and not in the page is never seen. The stored value holds no name and no time.

## Expected behavior

- The newest saved record is first, with the day: "Saved 23 December 2026".
- A record that is gone is one line without a link: "Ash. No longer on this site", with **Remove**.
- The search and the filters of the lists (`explorer.js`) work here too.

## Proposed direction

Store `{"at": "2026-12-23T16:00:00Z", "title": "Ash"}` under the key of today. `true` stays valid: such a mark has no date and its record gives the title. Go through what is stored, not through the catalog. Take the records from `learn-catalog.js` instead of a copy in each of the five pages.

## Edge cases to cover

A stored value that is no JSON; a title with markup; the same record saved in two tabs; five hundred bookmarks; a browser that refuses the storage.

## Verification / acceptance criteria

Remove `known` from `library.gone` and `library.newest-first`.

## Release-note promotion

Required: readers see it.
