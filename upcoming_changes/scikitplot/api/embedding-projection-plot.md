---
title: "api: the projection plot of embeddings has no hover labels"
status: open
kind: "other"
area: "scikitplot/api"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "feature"
towncrier_fragment: ""
---

# api: the projection plot of embeddings has no hover labels

## Summary

`plot_embedding_projection` draws the pieces of a corpus as points. To know which piece a point is, one has to look up its row with `project_embeddings`. In an interactive backend the text could stand beside the mouse.

## Why it matters

A point that stands apart is a question: which text is this? Today the answer takes a second step in code.

## Current evidence

- `plot_embedding_projection` has no option for texts, and `scikitplot/api/decomposition/_embedding.py` connects no `motion_notify_event`.

## Root cause / current understanding

Left out when the plot was added: it needs a design of its own (backends, notebooks, several points on one spot).

## Expected behavior

`plot_embedding_projection(X, ..., texts=...)` shows the start of the text of the point under the mouse in interactive backends. With other backends the picture is the same as before.

## Affected paths and ownership

- `scikitplot/api/decomposition/_embedding.py`

## Constraints and non-goals

No new base dependency; nothing changes for a saved picture; one text for each row of `X`, also when a sample is drawn (`EmbeddingProjection.rows` has the rows).

## Edge cases to cover

- Several points on one spot (the same text many times): say how many
- A figure that is closed or drawn again
- Text with `$`, which Matplotlib reads as a formula

## Proposed direction

One annotation that is moved and filled on `motion_notify_event`, with `PathCollection.contains` for each group.

## Verification / acceptance criteria

- A simulated mouse event over a known point shows the text of its row, also with a sample

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.api` / `feature`, one bullet, when the change lands.
