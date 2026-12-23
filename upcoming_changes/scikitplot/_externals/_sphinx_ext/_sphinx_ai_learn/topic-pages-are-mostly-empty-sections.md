---
title: "_sphinx_ai_learn: the head of a topic is a form, and its questions lead nowhere"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "reading a topic on the live template (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the head of a topic is a form, and its questions lead nowhere

## Summary

A topic page has one order now: its summary and its own texts, its media, the topic prompts and the skills with
their texts, and the questions to go on with; what nobody has written yet is named where it will stand. What is
left is the head of the page, which is a form, and the questions at its end, which cannot be asked.

## Current evidence

Seen in Chrome on 2026-12-23, "Bayesian Regression" as the template publishes it:

| What the reader sees | Why it does not help |
|---|---|
| "1 sources", "Revision tree-ed5f2baf73feac68" in the head | words of the authors, and grammar |
| *Explore a topic* with *Mode: Research* | it always answers "Research generation will be available when the AI connection is configured" (`topic.js`), also with one |
| Five questions under *Continue Learning* | they are not links: the reader has to type them again somewhere |
| *Generate AI Overview* at the head and *Generate Now* below the summary | two ways to write the same text: a published overview becomes the summary |

## Expected behavior

1. A question under *Continue Learning* is one press away from an answer: the assistant opens with it. Without an
   assistant on the site it stays a line of text.
2. The head of a topic: what it is about, its contents, bookmark and reading state. No form.
3. One way to write a summary.
4. No action that cannot work is shown. One sentence for each state. Counts agree with their noun.

## Proposed direction

One pull request each:

1. The questions (1): `window.AI_ASSISTANT.ask(question)`, which opens the panel with the question written, so that the
   reader sends it.
2. The head, and one way to write a summary (2, 3, 4): *Write a new version* opens the desk of the summary, and
   `overview-generation.js`, its desk (19 KB in every page) and `learn.page-overview-draft.v1` go.

## Affected paths and ownership

`_pages.py`, `_templates/learn/overview.html`, `_static/overview-generation.js`, `topic.js`, `topic.css`;
`_sphinx_ai_assistant/_static/ai-assistant.js` for the questions.

## Edge cases to cover

A question that is a whole paragraph; an answer that is still being written in the panel; a draft of an older overview
in the browser; a topic with one text; no assistant on the site; no JavaScript.

## Verification / acceptance criteria

- UI cases on desktop and phone.
- "Bayesian Regression": less than 190 KB.

## Release-note promotion

An enhancement fragment.
