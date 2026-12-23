---
title: "_sphinx_ai_learn: a switch says done when nothing was stored"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a switch says done when nothing was stored

## Summary

When the browser refuses to store, or its storage is full, the switch of a prompt or a skill still says that it is off. On the next page it is on again.

## Why it matters

Confuses: a message claims a success that did not happen.

## Current evidence

Main commit `add5799f`, Chrome, template and learn, `localStorage` refused as with "Block all cookies". Seen twice.

- Topic Prompts, switch the first one: "Disabled eli14 prompt for topic pages." Reload: it is on.
- The message uses the identifier, not the name "Explain it Like I'm 14". It stands below the last card, at 2025 px in a window of 900.
- Collections: "0" four times and "Collection counts reflect this browser only."

## Root cause / current understanding

`installInteractionVisibility` (`topic.js`) catches the error of `setItem` without a word and then writes the message. The library reads with the same silent `catch`.

## Expected behavior

- Stored: "“Explain it Like I'm 14” is hidden on topic pages.", near the switch.
- Not stored: the switch goes back and the message says so: "This browser does not store settings, so the choice was not kept."
- Collections say once that nothing can be stored.

## Seen in the library

Main commit `59d8da66`, Chrome, template and learn, seen twice.

- A full storage: the reading status of a record shows *Completed* beside "Browser storage is unavailable." After a reload it is *Unread*.
- Without scripts Bookmarks says "You do not have any bookmarks yet." and Collections says "0" four times. Both are not known.

Case: `library.not-kept`.

## Verification / acceptance criteria

Remove `known` from `catalogue.switch-not-kept`. A Node test with a storage that throws covers the way back.

## Release-note promotion

Required: readers see it.
