---
title: "_sphinx_ai_assistant: a broken ZIP is added a second time, and the reason is a code"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "messages told failures in green (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a broken ZIP is added a second time, and the reason is a code

## Summary

*Inspect contents* on a ZIP that cannot be read puts the same file into the question again. The message says
"ZIP browsing was blocked (ZIP_EOCD_MISSING). The original archive remains staged as an opaque resource."

## Why it matters

The file would be sent twice. Nobody knows what the code means or what to do.

## Current evidence

Commit `0971d7fc`, Chrome, main: add `broken.zip`, press *Details*, *Inspect contents*. Two cards `broken.zip`.

## Root cause / current understanding

`_queueZipImport` in `_static/ai-assistant.js` stages the file when it cannot be read. That is right for a ZIP that is
not in the question yet, and wrong for one that is, as with *Inspect contents*.

## Edge cases to cover

- a ZIP with a password, one that is too large, one inside another

## Proposed direction

Do not add a file that is there. Say in words: "This ZIP cannot be opened here. It goes along as it is."

## Verification / acceptance criteria

The UI case `files.archive-is-broken` counts one card, and its message holds no code.

## Release-note promotion

Required: readers see it.
