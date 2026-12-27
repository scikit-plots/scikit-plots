---
title: "_sphinx_ai_learn: a collection overwrites its messages at once with the count"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a collection overwrites its messages at once with the count

## Summary

A collection writes its messages into the line that also holds the count, and writes the count last. The lists of the catalog did the same until they were rewritten.

## Why it matters

Confuses: a changed reading status or a removed bookmark is not confirmed. A screen reader hears a number.

## Current evidence

Main commit `add5799f`, Chrome, template and learn. Each seen twice.

| Press | The line held the message for | Then |
|---|---|---|
| another reading status in a collection | not at all | "Showing 12 of 19 records in Currently Reading." |
| **Remove bookmark** in a collection | not at all | the same |

## Root cause / current understanding

`render` (`topic.js`, `[data-user-library]`) follows every mark and writes the count into the one element for words. So `makeItem` has no
place for a message, and writes none since #1522: it was overwritten at once.

## Expected behavior

The count and the message have a place each, as in a list (`explorer.html`). The message names the record: "Bayesian Regression is now in Want to Read."

## Verification / acceptance criteria

Remove `known` from `catalogue.reading-status-is-confirmed`.

## Seen in the library

Main commit `59d8da66`, Chrome, template and learn, seen twice: after **Remove bookmark** by mistake the record is gone from the page. No
line names it and nothing takes the press back.

## Release-note promotion

Required: readers see it.
