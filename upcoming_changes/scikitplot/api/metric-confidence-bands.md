---
title: "api: precision-recall and calibration plots show no confidence bands"
status: open
kind: "other"
area: "scikitplot/api"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "feature"
towncrier_fragment: ""
---

# api: precision-recall and calibration plots show no confidence bands

## Summary

`plot_precision_recall` and `plot_calibration` draw point estimates only. `plot_roc` has `ci`, `n_boot`, `seed` and `groups`, and its draws come from `scikitplot.stats.bootstrap_interval`.

## Why it matters

A curve without its uncertainty overstates differences, especially on small or imbalanced test sets.

## Current evidence

- `grep -l "ci=None" scikitplot/api/metrics/_classification/*.py` finds `_roc_curve.py` and no other plot.
- Already there to build on: `scikitplot.stats.bootstrap_interval`, and `_roc_interval.py` beside the plots, which has the text of the legend, the band and the warnings.

## Root cause / current understanding

Not implemented: the capability was outside the submodule's scope so far.

## Expected behavior

The options of `plot_roc` (`ci=0.95, n_boot=..., seed=..., groups=...`) on both plots, with the same words in the legend and the same warnings.

## Affected paths and ownership

- `scikitplot/api/metrics/`
- `scikitplot/stats`

## Constraints and non-goals

Optional extra, imported lazily; no new base dependency; the same size, time and expansion limits as the existing readers and sources; no network access unless the caller asks for it; the licence of every library and model checked before it becomes a default; deterministic output for the same input and settings.

## Edge cases to cover

- Very small test sets (wide bands)
- Class missing in a resample
- Many classes (cost)
- Precision-recall: precision has no value where nothing is predicted, and the curve goes in steps. A line between two points is wrong there.
- Precision-recall: the share of the class matters. Drawing inside of each class takes that share as known; measure how often the interval then holds the true value.
- Calibration: a bin can be empty in a draw.

## Proposed direction

One plot for each pull request. Move what both need out of `_roc_interval.py`, and leave the numbers of `plot_roc` as they are.

## Verification / acceptance criteria

- Bands are reproducible with the same seed and cover the reference interval

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.api` / `feature`, one bullet, when the change lands.
