---
title: "_sphinx_ai_learn: titles and summaries from right to left are set from left to right"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: titles and summaries from right to left are set from left to right

## Summary

An Arabic or Hebrew title or summary stands at the left, and its full stop at the wrong end.

## Why it matters

Confuses: a sentence that mixes scripts is read in the wrong order. The template is meant for any subject, so for any language.

## Current evidence

Main commit `add5799f`, Chrome, test site *many*, topic "شجرة الزيتون". Seen twice: the computed `direction` of title and summary is `ltr` in the head of a record, in the cards of a section and in collections. Lists are repaired.

## Root cause / current understanding

The templates print the text of a record without `dir`. The page's language decides, which is that of the site and not of the record.

## Expected behavior

`dir="auto"` on every element that holds one text of a record: title, summary, author, publisher. The browser then takes the direction of that text.

## Affected paths and ownership

`card.html`, `media-card-start.html`, `overview.html`; `makeItem` in `topic.js`. The heading of the page is written by Sphinx. The Assistant has its own note, `text-direction-is-always-left-to-right.md`.

## Verification / acceptance criteria

Remove `known` from `catalogue.right-to-left-page`.

## Release-note promotion

Required: readers see it.
