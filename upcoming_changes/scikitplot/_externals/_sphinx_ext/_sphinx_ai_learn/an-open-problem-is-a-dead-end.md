---
title: "_sphinx_ai_learn: an open problem leads to no other problem and takes no result"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "work on how content is created (2026-12-30)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: an open problem leads to no other problem and takes no result

## Summary

Priority 4. The page of an open problem ends after its topics. A reader finds no similar problem, does not see where a source raises
the question, and cannot add what came out of work on it.

## Why it matters

A problem is a gap with a name (`DESIGN.md`). Whoever comes to it wants to know who else met it and what was tried. Today that
knowledge stays outside of the site, and the next person starts from zero.

## Current evidence

The three sites `template`, `learn` and `many` of `docs_stack_ui.py build`, on main `fff18934`. The page of their open problem has the headings
*Statement*, *Background*, *References* and *Related Topics*, and nothing after them. The list of topics without a problem says that none was
generated, also when somebody looked and found none.

## Root cause / current understanding

Verified: `related_records` in `_pages.py` returns every kind, and the page of a problem shows only the topics (`related_kind = "topic"`).
A citation has a `locator`, so a place in the source can be written already. A result has no contract, and "looked, and found none" has no field.

## Expected behavior

1. **Related problems** below the topics: those that a record names, then those that share a topic or a source. At most ten, and the
   heading is not there without one.
2. A reference shows its place in the source, and a new problem that was made from a source asks for it.
3. "Nobody has looked yet" and "looked, and found none, on this day" are two sentences.
4. **Findings**: a short summary, the text, code if there is some, the name of the author, the day. Newest first. A finding goes through
   the same review as every text, can be corrected, and does not close the problem by itself.

## Affected paths and ownership

`_pages.py`, `_schema.py`, `_publication.py`, `_materialize.py`, `_templates/learn/`, `_registry.py`.

## Constraints and non-goals

- No model decides what is related: the records say it, and a build asks nobody.
- One pull request for each point.

## Edge cases to cover

A problem without a topic, a hundred problems of one topic, a problem that names itself, two that name each other, a finding with
hostile text, a finding that is as long as a page.

## Verification / acceptance criteria

- A case that goes from one problem to a related one and back.
- A finding without a review is on no page.
- A site with one problem shows no empty heading.

## Documentation impact

The README of the extension, "The page of a record"; `CREATING.md`, "Open problems".

## Release-note promotion

An enhancement fragment for each point.
