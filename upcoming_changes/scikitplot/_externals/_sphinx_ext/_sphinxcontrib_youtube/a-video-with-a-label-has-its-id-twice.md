---
title: "_sphinxcontrib_youtube: a video with a label has its id twice"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube"
discovered_during: "review of the docs stack (December 2026)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinxcontrib_youtube"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinxcontrib_youtube: a video with a label has its id twice

## Summary

A label in front of a `youtube` directive becomes the `id` of the frame around the player and of the player itself.

## Why it matters

An id must be unique in a page. Links to the video still work, because a browser takes the first. A checker for HTML or accessibility reports every labelled video, and a script that looks for the id gets the frame.

## Current evidence

`.. _my-video:` before `.. youtube:: ID`, built on 2026-12-25: `<div class="video_wrapper" id="my-video" ...>` and `<iframe ... id="my-video" ...>`.

## Root cause / current understanding

Verified: `visit_video_node_html` in `utils.py` gives the node to `starttag` twice, and `starttag` writes the ids of the node each time.

## Expected behavior

The frame has the id. The player has none.

## Affected paths and ownership

`_sphinxcontrib_youtube/utils.py`. The extension is vendored: apart from this its logic stays as its author wrote it.

## Edge cases to cover

Two labels before one video, Vimeo and PeerTube, a video as a link only.

## Proposed direction

The tag of the player is written without the ids of the node.

## Verification / acceptance criteria

A test that counts the id in the page. No other attribute of the player changes.

## Release-note promotion

One fragment, type `fix`.
