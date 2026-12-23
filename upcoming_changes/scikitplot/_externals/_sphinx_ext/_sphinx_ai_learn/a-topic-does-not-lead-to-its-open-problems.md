---
title: "_sphinx_ai_learn: a topic without open problems does not say that a reader can add one"
status: open
kind: "enhancement"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "the order of a topic page (#1402)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a topic without open problems does not say that a reader can add one

## Summary

*Open Problems* has a fixed place on a topic page, but it is there only when a problem exists. Every other part that is missing is
named with a way to make it.

## Current evidence

Main `26ec38f4`. The two topics of the template have no open problem, and nothing on their pages says that the site collects them. The
16 topics of Learn have one to three each: the page shows them, without a way to add another. The studio exists
(`open-problems/new`), but a link to it from a topic would promise too much: `record-generation.js` reads `?subject=` from the address
for a source only (`kind === 'source' && attachment.subject_id`), so the form would open empty and the problem would belong to no topic.

## Expected behavior

- *Open Problems* stands between *Skills* and *Continue Learning* on every topic of a site that has the studio, with one button to add one.
- The studio opens with the topic as its context, says so, and the published problem is linked with the topic.

## Affected paths and ownership

`_registry.py` (`reading_order`, `makes`), `_materialize.py`, `_static/record-generation.js`, `_publication.py` for the link.

## Verification / acceptance criteria

A case from a topic to the studio and back; a test that the published problem lists the topic under `related`; a site without the
studio offers nothing.

## Release-note promotion

An enhancement fragment.
