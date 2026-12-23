---
title: "_sphinx_ai_learn: the questions at the end of a topic cannot be asked"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "reading a topic on the live template (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the questions at the end of a topic cannot be asked

## Summary

A topic page has its order and its cards (#1414, "The page of a record" in the README). Two things on it still promise more than they do:
the questions under *Continue Learning*, and the search box at the top.

## Current evidence

Seen in Chrome on 2026-12-23, "Bayesian Regression" as the template publishes it:

| What the reader sees | Why it does not help |
|---|---|
| Five questions under *Continue Learning* | they are not links: the reader has to type them again somewhere |
| *Explore a topic* with *Mode: Research* | it always answers "Research generation will be available when the AI connection is configured" (`topic.js`), also with one |

## Expected behavior

1. A question under *Continue Learning* is one press away from an answer: the assistant opens with it. Without an
   assistant on the site it stays a line of text.
2. *Research* and *Deep Research* in the search box do what they say, or they are not offered.

## Proposed direction

One pull request each:

1. The questions: `window.AI_ASSISTANT.ask(question)`, which opens the panel with the question written, so that the
   reader sends it.
2. The search box: the same call for *Research*, with the matches of the catalog as context.

## Affected paths and ownership

`_pages.py`, `_templates/learn/search.html`, `_static/topic.js`; `_sphinx_ai_assistant/_static/ai-assistant.js` for the questions.

## Constraints and non-goals

The head card, its buttons and the cards of the parts stay as they are: `UI_DESIGN.md`, "The page of a record in AI Learn".

## Edge cases to cover

A question that is a whole paragraph; an answer that is still being written in the panel; a topic with one text; no assistant on the
site; no JavaScript.

## Verification / acceptance criteria

UI cases on desktop and phone, on a site with the assistant and on one without.

## Release-note promotion

An enhancement fragment.
