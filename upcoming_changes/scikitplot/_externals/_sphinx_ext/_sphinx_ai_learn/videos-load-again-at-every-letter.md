---
title: "_sphinx_ai_learn: every letter in the video search loads all players again"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: every letter in the video search loads all players again

## Summary

The list of videos embeds a YouTube player for each video. Each press of a key in its search field loads all of them again, and each loads three times when the page opens.

## Why it matters

Costs the reader data and time, stops a video that is playing, and tells YouTube when the reader types.

## Current evidence

Main commit `add5799f`, Chrome, template and learn. Requests to `/embed/`, each counted twice.

| Site | Players | After opening | After four letters |
|---|---|---|---|
| the content of the public Learn site | 5 | 15 | 35 |
| test site *many* | 2 | 6 | 14 |

## Root cause / current understanding

`sortItems` (`topic.js`) appends every record anew on each `apply`, also when the order is the same. A frame that is moved in a document loads again. `apply` runs twice when the page opens.

## Expected behavior

A search or a filter never touches a player that stays. Opening the page loads no player: the reader starts a video by pressing it (`UI_DESIGN.md`, rule 8).

## Proposed direction

1. The smallest repair: move records only when the order changes. Sorting still reloads.
2. Recommended: a card with a **Play** button that puts the player in place when it is pressed. Nothing is asked from YouTube before. The first repair is still needed for a player that runs.

## Verification / acceptance criteria

Remove `known` from `catalogue.players-stay`.

## Release-note promotion

Required: readers notice it.
