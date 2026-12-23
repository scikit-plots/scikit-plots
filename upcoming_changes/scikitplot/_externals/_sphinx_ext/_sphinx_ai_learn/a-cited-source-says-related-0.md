---
title: "_sphinx_ai_learn: a source that topics cite says "Related 0""
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: a source that topics cite says "Related 0"

## Summary

The list of sources says "Related 0" for a source that topics cite, and the source's own page says that no related topic exists.

## Why it matters

Confuses: the reader cannot go from a source to what was made from it. An author takes a source for unused.

## Current evidence

Main commit `add5799f`, template. Seen twice.

- *Bayesian Regression* cites *scikit-learn: Linear Models*; its row says "1 linked source".
- The row of that source says "Related 0". Its page says under **Related Topics**: "Not available", "This section has not been generated yet".
- Both sources of the template are like this. The sources of Learn name their topics by hand, so it does not show there.

## Root cause / current understanding

`related_records` (`_pages.py`) looks only at the field `related`. `source_records` looks at the citations, from the topic to the source. Nothing looks the other way.

## Expected behavior

A topic that cites a source belongs to its related records. The list says "Used by 1 topic"; the page of the source links it.

## Constraints and non-goals

Both functions go through the whole catalogue for each record. With many records, build the reverse direction once.

## Verification / acceptance criteria

Remove `known` from `catalogue.a-cited-source-is-used`; a unit test for `related_records` with a citation and no `related`.

## Release-note promotion

Required: readers see it.
