---
title: "_sphinx_ai_learn: the frame around a text is larger than the text"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "reading a topic on the live template (2026-12-23)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the frame around a text is larger than the text

## Summary

A topic page is an article now: its texts first, what nobody has written yet as one list after them, the
switches last, and the desk for writing once in the page. What is left is the frame. Around every text
stand six lines about the text, the head of the page is a form, and nothing says that an AI wrote it.

## Current evidence

Seen in Chrome on 2026-12-23, "Bayesian Regression" as the template publishes it:

| What the reader sees | Why it does not help |
|---|---|
| Six lines around every text: state, "Hide content", contributor, review, rating, two buttons | the frame is larger than a short text; on a phone the rating alone takes five lines |
| "Contributed by Anonymous" under a text that MiniMax-M3 wrote | the page holds `authorship: ai-generated` and the model, and does not say so |
| "No references attached · evidence review not applicable.", "Evidence · 1 references", "1 sources", "Revision tree-ed5f2baf73feac68" | words of the authors, and grammar |
| Five questions under *Continue Learning* | they are not links: the reader has to type them again somewhere |
| *Generate AI Overview* at the head and *Generate Now* below the summary | two ways to write the same text: a published overview becomes the summary |

The form for a detailed rating stands 11 times in the page: 60 of 312 KB.

## Expected behavior

1. **One quiet line below a text**: who wrote it (also "written by AI", with the model and the date), its sources
   or that it has none, was it helpful, and a menu for the rest. A state is shown only when it is not
   "published".
2. The sources of a text are visible, numbered and with their place in the source.
3. A question under *Continue Learning* is one press away from an answer.
4. The head of a topic: what it is about, its contents, bookmark and reading state. No form.
5. One way to write a summary.
6. No action that cannot work is shown. One sentence for each state. Counts agree with their noun.

## Proposed direction

One pull request each:

1. The line, the sources and the questions (1, 2, 3, 6), with the form for a rating once in the page.
2. The head, and one way to write a summary (4, 5): *Write a new summary* opens the desk of the summary, and
   `overview-generation.js`, its desk (19 KB in every page) and `learn.page-overview-draft.v1` go.

## Affected paths and ownership

`_pages.py`, `_materialize.py`, `_templates/learn/section-start.html`, `section-end.html`,
`generation-feedback.html`, `overview.html`, `_static/section-generation.js`, `topic.js`, `topic.css`.

## Edge cases to cover

A text without provenance, with several contributors, with twelve sources, changed since its review; a draft; a
topic with one text; no assistant on the site; no JavaScript; a long model name on a phone; printing.

## Verification / acceptance criteria

- UI cases on desktop and phone.
- "Bayesian Regression": less than 250 KB, and on a phone the frame of a text without sources is at most 90 px high.

## Release-note promotion

An enhancement fragment.
