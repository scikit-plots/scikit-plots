---
title: "_sphinx_ai_learn: topics show six empty boxes for signals that no topic has"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn"
discovered_during: "UI audit: learn-catalogue"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_learn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_learn: topics show six empty boxes for signals that no topic has

## Summary

Each topic shows six boxes, Citations, YouTube, GitHub, Reddit, HN and X, with a dash in each. Six of the eight ways to sort do nothing.

## Why it matters

Confuses, and hides the list: on a phone the boxes take 45 % of each topic.

## Current evidence

Main commit `add5799f`, Chrome. Each seen twice.

- No record of the two sites has a value: 0 of 16 topics on Learn, 0 of 2 on the template. No code of the project writes one.
- **Sort by** Citations, YouTube, GitHub, Reddit, Hacker News or X, in both directions: the order does not change.
- The text above says "signal values appear only when catalog data is available", the one below "Missing signal values are intentionally not estimated".

## Root cause / current understanding

`topic-explorer.html` prints the fields of the schema, not the values of the record. `ExplorerDirective.run` offers every field for sorting.

## Expected behavior

A topic shows a figure only when it has one. **Sort by** offers a figure only when two records differ in it. Without any, the column is gone and the two texts with it.

## Verification / acceptance criteria

Remove `known` from `catalogue.no-empty-signals`. A build test with one topic that has a value shows that value and its way to sort.

## Release-note promotion

Required: readers see it.
