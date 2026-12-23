---
title: "_sphinxcontrib_youtube: a page asks YouTube for every player before anybody presses play"
status: in-progress
kind: "security"
area: "scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube"
discovered_during: "request of the maintainer: long lists that go on by themselves (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinxcontrib_youtube"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinxcontrib_youtube: a page asks YouTube for every player before anybody presses play

## Summary

Every video of a page is a frame of YouTube that loads when the page opens. YouTube learns who reads the page, and the reader's
computer runs a player for each video, also for those that nobody plays.

## Why it matters

- **Privacy.** A reader who plays nothing is reported to another company all the same. `UI_DESIGN.md`, rule 8: before something leaves
  the browser, the reader has pressed something that says what goes where.
- **Cost.** A gallery that goes on by itself (`:show-more:`) adds players without an end. Today only the length of the lists prevents it.

## Current evidence

Main commit `990912f0` and the public page `youtube/index.html` of Learn, Chrome, twice each.

| Page of 24 videos, 12 shown | Players asked for at opening |
|---|---|
| public site, desktop | 12 of 12 had loaded |
| the same page built here, 1280 by 900 px | 12 of 12, down to 3631 px |
| the same, phone, 390 by 844 px | 5 of 12 |
| after **Show 12 more**, desktop | 24 of 24 |

The address is `www.youtube.com`, not the one with less tracking (`:privacy_mode:`), unless an author asks for it. The lists and pages of
AI Learn have the same frames where a site sets `ai_learn_media = True`, from `www.youtube-nocookie.com`.

## Root cause / current understanding

`visit_video_node_html` (`utils.py`) and `explorer-card.html` write `<iframe src>`. `loading="lazy"` only waits until the frame is near
the window, and "near" is several windows away. `youtube_catalog_max_embeds` (24) limits the damage in `youtube-gallery` alone.

## Expected behavior

- Before a press, nothing is asked from YouTube. In the place of the player stand its title, a sign for play and the words "plays from YouTube".
- One press loads the player and starts it. The keyboard stays there.
- Without scripts it is a link to the video.
- A picture may be shown when the site has it itself. `video_download_thumbnails` already fetches them for books.
- A site can have today's behavior back with one setting.

## Edge cases to cover

Vimeo and PeerTube, which use the same writer; `:aspect:` and `:height:`; a print; an e-book; a search or an order that hides or moves a card
whose player runs; a page opened from a disk; two galleries on a page; a reader without a mouse.

## Proposed direction

Write a link with the address of the player beside it, and one small script that puts the frame in its place. `explorer-card.html` uses the same.
After that `youtube_catalog_max_embeds` can go or grow: a card then costs as little as a picture.

## Verification / acceptance criteria

A case `gallery.player-after-a-press`: `fetched | /embed/ | 0` at opening and after **Show 12 more**, `1` after a press. The same for the videos of
AI Learn; `catalogue.players-stay` then has nothing left to test and goes.

## Release-note promotion

Required: readers and authors notice it.
