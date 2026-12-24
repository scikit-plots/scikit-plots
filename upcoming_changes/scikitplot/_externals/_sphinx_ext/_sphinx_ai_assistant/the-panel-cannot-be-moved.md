---
title: "_sphinx_ai_assistant: two pieces of code move the window of a file preview"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "comparison with the chat of GitHub, asked for by the maintainer (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: two pieces of code move the window of a file preview

## Summary

The panel can be moved (`_followPointer`, `_attachMover`). The window of a file preview still has two older ways of its
own to do the same, both on its head.

## Why it matters

Whoever repairs one of them does not see the other. Neither knows what the panel had to learn: a link of the page below
the pointer is dragged instead, and Escape during a movement closes the window.

## Current evidence

`_static/ai-assistant.js`: `_previewBindDrag`, and a second `pointerdown` listener on the same head in the function that
builds the preview. The first writes `left` and `top` by `_previewApplyGeom`, the second by itself.

## Root cause / current understanding

The second was there first, for a preview without a size of its own; the first came with *Minimise* and *Maximise*.

## Expected behavior

One movement, with `_followPointer`. The window stays inside the browser window by one rule. Escape during a movement
takes the movement back.

## Affected paths and ownership

`_static/ai-assistant.js`, `_static/ai-assistant.css`.

## Verification / acceptance criteria

Browser cases: drag a preview, drag it with a link of the page below it, Escape, a smaller window.

## Release-note promotion

A fix fragment.
