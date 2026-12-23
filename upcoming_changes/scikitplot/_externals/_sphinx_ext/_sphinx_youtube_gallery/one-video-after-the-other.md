---
title: "_sphinx_youtube_gallery: watch the videos of a gallery one after the other, with a swipe"
status: open
kind: "api"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_youtube_gallery"
discovered_during: "request of the maintainer (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_youtube_gallery"
towncrier_type: "feature"
towncrier_fragment: ""
---

# _sphinx_youtube_gallery: watch the videos of a gallery one after the other, with a swipe

## Summary

Whoever wants to watch several videos goes back to the gallery after each one. The maintainer asked for a flow as readers know it from short
videos on a phone: one video fills the window, and a swipe brings the next.

A gallery that goes on by itself is there (`:show-more:`). This is the other half: not more cards, but one video at a time.

The ground is there: a video loads after a press, and a page has one player at a time (`sk-player.js`). A flow with a loaded player in every step
would fill the memory of a phone.

## Expected behavior

- A gallery with videos has one button, **Watch one after the other**. It begins with the first card that is shown, or with the card that was playing.
- One video fills the window with its title, "3 of 24" and a link to its page. A swipe, the wheel, Page Down or an arrow brings the next.
- Only the video in view has a player. The one before is stopped and removed.
- The first one plays after the press on the button; that press is the consent. The others start as they come into view, if the browser allows it.
- The order is the one of the gallery: its search, filters and sorting hold here too. More cards are fetched as the gallery does it.
- It ends. After the last one stands "That was the last one" and the way back, not the first video again.
- Close, Escape and Back lead to the gallery, and there to the card of the last video.

## Constraints and non-goals

- No count of what somebody watched, nothing sent anywhere, no suggestions that are not in the gallery.
- `_sphinx_youtube_gallery` stays an adapter: the view belongs to `_sphinx_collection`, so `gallery-grid` and the videos of AI Learn have it too.
- Without scripts nothing changes: the button is not there.

## Edge cases to cover

A browser that refuses to start a video with sound; one video; a video that was removed from YouTube; upright and wide videos in upright and wide
windows; "reduce motion", where the next one appears without sliding; a screen reader, for which it is a dialog; Back in the middle.

## Proposed direction

A `<dialog>` with `scroll-snap-type: y mandatory`, one section for each card, and an observer that gives the player to the section in view. The
link of a card (`a.sk-player`) has all that a section needs; `sk-player.js` needs one more function, to play a link without a press on it.
About 120 lines of script and 40 of style.

## Verification / acceptance criteria

Cases on a computer and a phone: begin, next, search first and then begin, close and be at the same card. Never more than one `iframe`.

## Release-note promotion

A `feature` fragment.
