---
title: "_sphinx_ai_learn: a topic page is mostly empty sections"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "reading a topic on the live template (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a topic page is mostly empty sections

## Summary

A reader who wants to read about a topic has to scroll past sections that hold
nothing. Each has a full heading, a card, and four lines about its own state.

## Current evidence

The live topic "Bayesian Regression", desktop:

| What the reader sees | Why it does not help |
|---|---|
| Video, audio, document, whiteboard, open problems, tweets: "Not available", "No one has generated ...", "No references attached · evidence review not applicable.", "Media generation belongs to its dedicated generation studio." | four lines say one thing |
| **Hide content** on a section without content | nothing to hide |
| **Subscribe on YouTube**, always disabled, with the name of a setting as its tooltip | a message for the site's owner, shown to readers |
| "1 sources", "Evidence · 1 references" | grammar |
| 18 switches for prompts and skills between the media and the texts | settings stand before the content |

## Expected behavior

- Sections with a text come first and complete. Empty ones are one line each in a
  group "Not written yet", with their **Generate** action.
- No action that cannot work is shown to a reader.
- One sentence for each state. Counts agree with their noun.
- The switches are one closed group after the texts.
- A link to a section of an empty group still opens it.

## Affected paths and ownership

`_pages.py`, `_materialize.py`, `_templates/learn/section-start.html`,
`section-end.html`, `overview.html`, `_static/topic.js`, `topic.css`.

## Verification / acceptance criteria

UI cases on a topic with one text, with all texts and with none, on desktop and phone.

## Release-note promotion

An enhancement fragment.
