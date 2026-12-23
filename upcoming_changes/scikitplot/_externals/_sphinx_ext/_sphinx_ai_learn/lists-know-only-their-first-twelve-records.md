---
title: "_sphinx_ai_learn: a list searches, sorts and filters only its first twelve records"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a list searches, sorts and filters only its first twelve records

## Summary

A list is written in pages of twelve. Search, sorting, categories and time work on the rows of the page, not on the list. With more than twelve records the answers are wrong. The public Learn site has sixteen topics, so it happens there today.

## Why it matters

Stops the reader: they are told that a topic does not exist. "Added ↓" promises the newest first and hides it.

## Current evidence

Main commit `add5799f`, Chrome, template and learn, computer and phone. Each seen twice.

| Where | Steps | Seen |
|---|---|---|
| public Learn site, 16 topics | open `learn-ai/topics/index.html?q=support+vector` | "Showing 0 of 0 matching topics in 12 loaded records." The sidebar beside it lists *Support Vector Machines* |
| test site *many*, 16 topics | search "yew" | nothing; found after "Load 12 more" |
| the same | open the list | *Maple* stands first; *Yew* is newer and not there |
| the same | sort by title | A to Z ends at *Maple* |
| the same | open an address with `?category=poisonous`, which only *Yew* has | twelve other topics, and an empty menu |
| 402 sources | search the last one | found after 22 presses |

Categories of later pages are missing from the menu. After "Load 12 more" they stand at its end under their identifier, `data-engineering` below "Data Science".

The search compares the typed text with the text of the row. So "github" and "hn" find every topic, because these are labels in each row, and "regression bayesian" or two spaces between the words find nothing.

## Root cause / current understanding

`ExplorerDirective.run` (`_pages.py`) sorts by identifier and writes twelve records and their categories. `apply`, `sortItems` and `addCategoryOptions` (`topic.js`, `[data-learn-explorer]`) take the rows in the page for the whole list.

## Expected behavior

- Search, sorting, category and time cover every record of the kind.
- All words must occur, in any order, in title, summary, category, publisher, format or status. Labels do not count.
- The menu names every category, the same way everywhere.
- Without scripts the pages stay, newest first.

## Proposed direction

1. Recommended: one small index for each kind, written at build time and fetched when a reader first uses a control. It holds what the search needs and the address of the page that has the row. 410 records are 123 KiB, 14 KiB compressed; the 50 of Learn are 19 and 4.
2. Fetch every page when the reader types. No new file, but 34 requests and 4 MiB for 402 records.

## Edge cases to cover

Twelve, thirteen and thousands of records; a search while the index is not there, which must say what was searched; other scripts; an address with a category that does not exist.

## Verification / acceptance criteria

Remove `known` from `catalogue.search-all`, `catalogue.newest-first`, `catalogue.shared-category`, `catalogue.words-in-any-order` and `catalogue.labels-are-no-text`.

## Release-note promotion

Required: readers see it.
