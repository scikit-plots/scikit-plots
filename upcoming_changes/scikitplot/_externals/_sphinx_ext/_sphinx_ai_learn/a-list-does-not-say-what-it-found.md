---
title: "_sphinx_ai_learn: a list does not say what it found"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a list does not say what it found

## Summary

When nothing matches, or nothing is there, a list shows an empty table. The texts around it describe how the list is stored and contradict each other.

## Why it matters

Confuses. The reader sees no difference between "nothing matches", "nothing is there yet" and "broken", and no way back.

## Current evidence

Main commit `add5799f`, Chrome, template and learn, computer and phone. Each seen twice.

- Search for "zzzzzz": a table head without a row. Above it "Showing 0 of 0 matching topics in 2 loaded records.", below it "Catalog records 1–2 of 2."
- A site without records, which is what an author has after removing the examples: Topics, Open Problems and Sources are a table head without a row. Only the lists of cards have a sentence.
- Choose a category and close the options: nothing on the page names it any more.
- Grammar: "1 open problems", "0 audio in this catalog snapshot", "No audio have been added".
- Internal words: "catalog snapshot", "loaded records", "signal values". "Load 12 more" stands there when one is left.
- At 390 px the search field has room for 191 px of its hint. Open Problems needs 211, Whiteboards 218, Documents 208, Sources 284.

## Root cause / current understanding

One status line reports the mechanism (`apply` in `topic.js`); the templates `topic-explorer.html`, `catalog-explorer.html`, `explorer-start.html` and `explorer-pager.html` repeat it. The sentence for an empty list is only in `explorer-end.html`, which tables do not use.

## Expected behavior

- One line above the list, in the reader's words: "16 topics", "3 topics in Statistics from the last 30 days".
- Nothing matches: "No topic matches “zzzzzz”." and one button **Clear search and filters**.
- Nothing is there: "No topics yet.", with the link to create one where the site has it.
- The end of the list: "12 of 16 shown" and **Show 4 more**.
- A short hint in every list, such as "Search topics".

Sources: `UI_DESIGN.md`, rules 1 and 3; WCAG 2.2, 4.1.3 for the announcement.

## Verification / acceptance criteria

Remove `known` from `catalogue.no-match`, `catalogue.nothing-yet`, `catalogue.chosen-filter-is-named` and `catalogue.plain-words`. `learn.explore-nothing` expects "Showing 0 of 0" today and changes with it.

## Release-note promotion

Required: readers see it.
