---
title: "_sphinx_ai_learn: a reader cannot add an open problem from its topic"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "the order of a topic page (#1414)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a reader cannot add an open problem from its topic

## Summary

*Open Problems* is a card on every topic page. It shows the problems of the topic, or says that there are none, and offers nothing to do.
Every other part that is missing can be made from its card.

## Current evidence

Main `8828a06b`. The two topics of the template have no open problem: their card says "We haven't generated a list of open problems
mentioned in this topic yet". The 16 topics of Learn have one to three each, without a way to add another. The studio exists
(`open-problems/new`), but a link to it from a topic would promise too much: `record-generation.js` reads `?subject=` from the address
for a source only (`kind === 'source' && attachment.subject_id`), so the form would open empty and the problem would belong to no topic.

## Expected behavior

- The card has one button to add a problem, on a site that has the studio.
- The studio opens with the topic as its context, says so, and the published problem is linked with the topic.

## Affected paths and ownership

`_pages.py` and `section-end.html` for the button, `_static/record-generation.js`, `_publication.py` for the link.

## Verification / acceptance criteria

A case from a topic to the studio and back; a test that the published problem lists the topic under `related`; a site without the
studio offers nothing.

## Release-note promotion

An enhancement fragment.
