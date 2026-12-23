---
title: "_sphinx_ai_learn: what a reader can do with a topic stands at the very end of its page"
status: in-progress
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "request of the maintainer (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: what a reader can do with a topic stands at the very end of its page

## Summary

*Prompts and skills* decides which texts a topic shows, and *Not written yet* says what a reader can add. Both stand after everything
else, so whoever opens a topic for the first time does not learn that they exist.

## Current evidence

"Bayesian Regression" of the template, built from main `ec8c613e`, Chrome, in px from the top:

| | Desktop, 7,095 px long | Phone, 11,691 px long |
|---|---|---|
| Summary | 1,131 | 1,637 |
| Not written yet | 6,254 (88 %) | 10,564 (90 %, the 13th screen) |
| Prompts and skills | 6,725 (95 %) | 11,218 (96 %, the 14th screen) |

- A switch at the end changes a text that stands several screens above it, out of sight.
- The switches have the order of the prompts (`order` in their JSON). The texts have the order of each record's `index.json`. In all 18
  topics of Learn and the template the two agree today, because the files were written that way; a new `order` moves only the switches.
- An open desk in *Not written yet* is 1,800 px long on a desktop and 3,000 px on a phone, a draft up to 3,900 px. The group cannot
  simply move up: a reader's own draft would push the article away.

## Expected behavior

- After the summary: *Prompts and skills*, then *Not written yet*, both short. The article follows within half a screen.
- One order for a topic, the same in every topic: the texts of prompts and skills stand in the order of the topic prompts and skills.
- A part that nobody has written is a name in the list. What a reader writes stands where the text will stand when it is published.
- Paper, plain text and the Markdown of a page have the article only.

## Affected paths and ownership

`_registry.py` (`reading_order`), `_materialize.py`, `_pages.py`, `_templates/learn/`, `_static/section-generation.js`, `topic.js`, `topic.css`.

## Verification / acceptance criteria

Cases on desktop and phone: the first four parts of a topic; a switch and its effect are in one window; write a missing part, reload, delete
the draft; a link to a missing part. A test that a prompt's new `order` moves its text.

## Release-note promotion

An enhancement fragment.
