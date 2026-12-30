---
title: "_sphinx_ai_learn: small faults of the one press and of the pages about media"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "check of pull request #1586 by another chat (2026-12-30)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: small faults of the one press and of the pages about media

## Summary

Priority 3. The check of #1586 found seven faults that had to be repaired, and these smaller ones. None loses a text or sends one that
the page does not name, except point 4, where the page is silent about a cut.

## Why it matters

Each makes a reader look for something that is there, or shows something that is not.

## Current evidence

Seen by the chat that checked #1586, in Chromium on a computer and on a phone. Not repeated yet by the chat that wrote this note.

1. **A link to a medium opens it only once.** A topic, *Video* switched off: a link to `#learn-topic-<id>-video` opens the part. Switch it
   on and off, press the link again: nothing happens.
2. **The page of all media on a site without any medium** explains switches, and there are none.
3. **A topic on a site that cannot make video, audio and documents**: three dead links in "On this page" with the theme furo, and an empty
   `video.html` without a heading with `add_toctree`.
4. **A long published text is cut without a word.** Of an overview of 25,913 letters the AI gets 9,000, and of another section 5,000. The
   line below the button does not say it.
5. **Two tabs that open at the same moment** take the drafts of the former overview twice (2 of 3 tries).
6. **An old draft hides a newer one.** With a draft of the former overview and a newer one of *Summary*, the older one is shown.
7. **Arabic and Hebrew lists**: the points stand at the left edge, the words at the right edge.
8. **Options in the overview** goes to its last field: the page jumps 1,870 px, on a phone 3,140 px, and the way back to the first tick is
   27 times Shift+Tab.
9. ***Publish draft…* with the keyboard**, for a draft without a wish: the keyboard stays on the button.
10. **Generate Now at the lower edge of the window**: "Generating…", *Stop* and an error stand below the window.
11. **JavaScript off**: a media switch can be pressed and says "off", and the part stays. Prompts and skills do the same.

## Root cause / current understanding

Unknown for most of them. Point 1: the address does not change, so the browser sends no `hashchange`. Point 4: `contextFor` in
`section-generation.js` counts what it leaves out, and not what it shortens.

## Expected behavior

1. The part opens again. 2. One sentence says that there is nothing yet. 3. No trace of what a site cannot make. 4. The line says that
the end is left out. 5. Every draft is there once. 6. The newer one is shown. 7. Points and words stand side by side. 8. The keyboard
goes to the beginning of the settings. 9. It goes into the box. 10. What happens is in sight. 11. No switch without a script.

## Affected paths and ownership

`_static/section-generation.js`, `_static/topic.js`, `_static/topic.css`, `_static/draft-store.js`, `_templates/learn/media-group.html`,
`_templates/learn/media-library.html`, `_pages.py`, `_materialize.py`.

## Constraints and non-goals

- No request changes: `docs_stack_ui_data/requests/learn-requests.json` holds them letter by letter.
- One pull request for each cause. A point that is repaired leaves this note.

## Edge cases to cover

A part whose switch is off, a page of one part, a phone, dark mode, a theme without the bar at the side, a store that another tab fills.

## Verification / acceptance criteria

- Every point is seen twice on a site of `docs_stack_ui.py` before it is repaired, and has a case or a test that fails before.

## Documentation impact

None.

## Release-note promotion

A fix fragment for each repair.
