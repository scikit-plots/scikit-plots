---
title: "_sphinx_ai_learn: the search of a list knows only equal words, and ends in a dead end"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "thirteen questions to the lists of topics, open problems and sources, with the records of Learn (2026-12-24)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: the search of a list knows only equal words, and ends in a dead end

## Summary

Above every record stands *Explore a topic*, which understands a question (#1443). The lists of topics, open problems and
sources have a search of their own, which does not, and the start page of AI Learn has none.

## Why it matters

A list is where a reader arrives with a question. "No topic matches" is wrong when the site has the answer, and it does not
say what to do when the site has not.

## Current evidence

The 45 records of Learn, in Chrome:

| Asked | List today | *Explore a topic* |
|---|---|---|
| topics: how do I choose a prior? | nothing | Bayesian Regression |
| topics: overfitted trees | nothing | Decision Trees |
| sources: how is lasso solved? | nothing | scikit-learn: Linear Models |
| sources: scikit-learn.org | nothing | the sources of that site |
| sources: the *stable* address of a page that is there as *1.9* | nothing | nothing |
| topics: neural networks | nothing, and no way on | nothing, and *Start this topic* |

Of 13 questions the lists answer 4. *Explore a topic* answers 8 well, gives a doubtful record for 2 ("good enough", "do I
need"), and 2 are about something that no record has.

The heading *Trending topics* above the list says what nobody measures: the newest record stands first.

## Root cause / current understanding

Verified: `find` in `explorer.js` wants every word of the question as letters in the title, the summary or the facts of a
record. `find` in `explore.js` reads the texts too and weighs the words. Two functions do one thing (`DESIGN.md`, rule 9).

## Expected behavior

- One field on a page. A list has the box that every record has, and the list is its result.
- What the list finds today by a part of a word is still found, and comes first.
- Below the result: how many records of other kinds are about it, as links that keep the question; *Research this question*
  on a site with an AI service.
- Nothing found: start the topic, the open problem or the source, with the question or the address filled in. An address that
  is nearly the one of a source shows that source first (same site and page, another version).
- The start page of AI Learn has the box, for all kinds.
- Filters, order, the address of a search, the pages without scripts and *Show more* work as before.

## Affected paths and ownership

`_static/explorer.js`, `_static/explore.js`, `_templates/learn/explorer*.html`, `index-explorer-header.html`, `search.html`,
`_explorer.py`, `_static/topic.css`.

## Constraints and non-goals

- Records of AI Learn only (`DESIGN.md`, "Decided").
- Nothing is loaded for a reader who only reads.

## Edge cases to cover

An empty list; one record; 5,000; a question with a filter that hides its only match; an old address with `?q=`; Back; a list
that begins with its second page; no scripts; a question in another script; a kind without a page to create one.

## Proposed direction

`find` of `explore.js` takes the kinds and the number that are wanted, and the list asks it when there is a question. The box
of `search.html` gets its name and its hint from the page.

## Verification / acceptance criteria

The questions above, as UI cases on desktop and phone. The time for 5,000 records is measured.

## Release-note promotion

An enhancement fragment.
