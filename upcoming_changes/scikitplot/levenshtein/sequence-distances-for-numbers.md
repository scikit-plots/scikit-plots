---
title: "levenshtein: time warping is slow for many short rows and has no lower bound for a search"
status: open
kind: "other"
area: "scikitplot/levenshtein"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.levenshtein"
towncrier_type: "feature"
towncrier_fragment: ""
---

# levenshtein: time warping is slow for many short rows and has no lower bound for a search

## Summary

`dtw_distance`, `dtw_path` and `dtw_pairwise` are there (`scikitplot/levenshtein/_dtw.py`). A table of many short rows is still slow, and a search has to compute every distance, also of rows that cannot be the nearest one.

## Why it matters

Nearest-neighbour search, clustering and classification of time series compute very many distances of short rows.

## Current evidence

- `dtw_pairwise` of 140 rows with 100 points (9,730 pairs, 97 million table cells) takes 9 seconds; one pair with 100 million cells takes 0.35 seconds (CPython 3.13, NumPy 2.5.5, one core).
- `grep -rEil 'dtw_nearest|dtw_lower_bound|\blb_[a-z]+' scikitplot --include=*.py` (tests and vendored code excluded) finds nothing.

## Root cause / current understanding

`_warp` computes one pair at a time, diagonal by diagonal: with short rows the time goes into the NumPy calls, not into the numbers.

## Expected behavior

A faster table with exactly the same numbers, and a function that finds the nearest rows and leaves out those whose lower bound is already too large.

## Affected paths and ownership

- `scikitplot/levenshtein/_dtw.py`

## Constraints and non-goals

No new base dependency; the same definition, errors and limit (`max_cells`); the same numbers as `dtw_distance`, whichever way computes them. A lower bound is right only with the same window and equal lengths.

## Edge cases to cover

- Rows of different length in one table
- Several channels
- Two candidates with the same distance

## Proposed direction

First compute all pairs of rows with equal lengths together in NumPy, which needs no build. Only if that is not enough, a compiled way, with a `backend=` like that of `distance`. The lower bound is a pull request of its own.

## Verification / acceptance criteria

- Equal to `dtw_distance` on random rows, to the last bit
- The search with lower bounds finds the same rows as the search without

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.levenshtein` / `feature`, one bullet, when the change lands.
