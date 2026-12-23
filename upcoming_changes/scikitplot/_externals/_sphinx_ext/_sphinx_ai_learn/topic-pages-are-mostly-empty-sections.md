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

A reader who opens a topic comes to read about it. The page gives them settings, empty cards and
forms first, and the article last.

## Current evidence

Measured in Chrome on 2026-12-23, "Bayesian Regression" as the template publishes it (32 sections, 11 of
them written):

| What | Computer | Phone |
|---|---|---|
| Height of the page | 12,953 px (14 screens) | 20,126 px (24 screens) |
| Where the first text of the article begins ("What is Bayesian regression?") | after 10,200 px, below *Tweets* and *HackerNews* | after 15,200 px |
| Elements in the page | 8,966: 764 fields and 989 buttons, of which a reader sees 19 and 75 | the same |
| Size of the page | 628 KB | the same |

| What the reader sees | Why it does not help |
|---|---|
| Video, audio, document, whiteboard, open problems, tweets: "Not available", "No one has generated ...", "No references attached · evidence review not applicable.", "Media generation belongs to its dedicated generation studio." | four lines say one thing |
| **Hide content** on a section without content | nothing to hide |
| **Subscribe on YouTube**, always disabled, with the name of a setting as its tooltip | a message for the site's owner, shown to readers |
| "1 sources", "Evidence · 1 references" | grammar |
| 18 switches for prompts and skills between the media and the texts | settings stand before the content |
| Six lines around every text: state, "Hide content", contributor, review, rating, two buttons | the frame is larger than a short text |
| Five questions under *Continue Learning* | they are not links: the reader has to type them again somewhere |

## Root cause / current understanding

Verified:

- `section-end.html` puts a complete writing desk into every section: the form to edit a draft, the model
  menu, 25 lens boxes, the credit field and nine buttons. 25 of them make up 60 % of the page.
- `_materialize.py` (`_render_record`) writes the sections in the order of `index.json`. New texts are
  appended there, so the article stands behind the empty places that every topic starts with.

## Expected behavior

1. **The article comes first**: summary, the texts of the topic, then published media, then the texts from
   prompts and skills, then questions to go on with, then the sources.
2. **What is not written yet is one group at the end**, one line each, with one action. A place that a
   reader cannot fill (open problems, tweets, HackerNews) is not shown while it is empty.
3. The switches for prompts and skills are one closed group after the texts.
4. **One quiet line below a text**: its sources, who wrote it, was it helpful, and a menu for the rest. A state
   is shown only when it is not "published".
5. A question under *Continue Learning* is one press away from an answer.
6. The writing desk exists once in the page and is put into a section when somebody opens it.
7. A link to a section still opens it, also in the group.
8. No action that cannot work is shown. One sentence for each state. Counts agree with their noun.

## Proposed direction

One pull request each:

1. The writing desk once (6). Nothing changes for a reader except the speed.
2. The order and the group (1, 2, 3, 7).
3. The line below a text, the questions and the sources (4, 5, 8).

## Affected paths and ownership

`_pages.py`, `_materialize.py`, `_templates/learn/section-start.html`, `section-end.html`,
`section-ai-generation.html`, `overview.html`, `_static/section-generation.js`, `topic.js`, `topic.css`.

## Edge cases to cover

A topic with every text, with one and with none; a draft in a section of the group; two sections that generate
at the same time; a link with a section's anchor; no JavaScript; no AI service; a page opened from the
browser's back button; the own page of each section.

## Verification / acceptance criteria

- UI cases on a topic with one text, with all texts and with none, on desktop and phone.
- "Bayesian Regression": less than 200 KB, less than 100 fields, and the article begins on the second
  screen.

## Release-note promotion

An enhancement fragment.
