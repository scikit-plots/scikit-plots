---
title: "_sphinx_ai_assistant: a long model name makes the model sheet scroll sideways"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "UI audit: assistant-models"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a long model name makes the model sheet scroll sideways

## Summary

A name without spaces is not wrapped or cut. The whole sheet becomes wider than the panel.

## Why it matters

Confuses: the actions of every row move out of sight. Names of quantized models are often this long.

## Current evidence

Main commit `ef74a93f`, local build with the test proxy, Chrome. Main on a computer and learn on a phone, each seen at least twice.

**Add model** with a label of 90 characters without a space: the scroll area is 1042 px wide in a sheet of 358 px (computer) and 388 px (phone).

## Root cause / current understanding

The text column of a row is a flex item without `min-width: 0` and `overflow-wrap`.

## Expected behavior

The name wraps inside its row.

## Affected paths and ownership

- `_static/ai-assistant.css`: `.ai-assistant-panel-model-row`

## Edge cases to cover

- right-to-left names
- badges beside the name
- long own metadata

## Proposed direction

`min-width: 0` for the text column and `overflow-wrap: anywhere` for name, id and metadata. Source: [WCAG 2.2, 1.4.10 Reflow](https://www.w3.org/TR/WCAG22/#reflow).

## Verification / acceptance criteria

By hand: add the model above, the sheet does not scroll sideways. The steps of the UI cases cannot measure a width.

## Documentation impact

none

## Release-note promotion

Required: readers see it.
