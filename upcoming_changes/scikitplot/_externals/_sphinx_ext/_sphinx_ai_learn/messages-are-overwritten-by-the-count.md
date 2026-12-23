---
title: "_sphinx_ai_learn: messages are overwritten at once by the count"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: messages are overwritten at once by the count

## Summary

A list and a collection write their messages into the line that also holds the count, and write the count last. The reader never sees "Could not load more items".

## Why it matters

Stops the reader without a word: without a connection, **Load 12 more** does nothing, however often it is pressed.

## Current evidence

Main commit `add5799f`, Chrome, template and learn. Each seen twice.

| Press | The line held the message for | Then |
|---|---|---|
| **Load 12 more** without a connection | 12 ms | "Showing 12 of 12 matching topics in 12 loaded records." |
| another reading status in a collection | not at all | "Showing 12 of 19 records in Currently Reading." |
| **Remove bookmark** in a collection | not at all | the same |

## Root cause / current understanding

`ensureLoaded` (`topic.js`) writes the message in its `catch` and then calls `apply`, which writes the count into the same element. `makeItem` writes "Reading status updated." and calls `render`, which does the same.

## Expected behavior

The count and the message have a place each. A failed load says what happened and what to do, stays until the next press, and the button is **Try again**. The page's **Next** link is the way without scripts and need not appear.

## Edge cases to cover

Slow answers (10 s for each page, one after the other); a page that is gone after a new build of the site; the second page fails after the first was added.

## Verification / acceptance criteria

Remove `known` from `catalogue.offline` and `catalogue.reading-status-is-confirmed`.

## Seen in the library

Main commit `59d8da66`, Chrome, template and learn, seen twice: after **Remove bookmark** by mistake the record is gone from the page. No
line names it and nothing takes the press back.

## Release-note promotion

Required: readers see it.
