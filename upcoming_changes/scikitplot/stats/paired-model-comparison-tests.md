---
title: "stats: the paired model tests are not on the plots, and Cochran's Q has no exact p-value"
status: open
kind: "other"
area: "scikitplot/stats"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.stats"
towncrier_type: "feature"
towncrier_fragment: ""
---

# stats: the paired model tests are not on the plots, and Cochran's Q has no exact p-value

## Summary

PR 1526 added `mcnemar_test`, `cochran_q_test` and `delong_test` to `scikitplot.stats`. Three parts of the first request are open: a plot that shows the result beside the compared curves, an exact p-value for Cochran's Q, and a usage skill.

## Why it matters

Two ROC curves in one figure invite over-reading a small gap. The test exists now, but a reader of the figure sees it only if the author writes it there.

## Current evidence

- `cochran_q_test` has only the chi-square p-value. Its docstring says not to rely on it when the number of samples on which the models disagree, times the number of models, is below about 24.
- `pyproject.toml`, `usage_excluded`, gives as the reason for no usage skill that `scikitplot.stats` declares no `__all__`. It declares one since PR 1134.
- `grep -rEil 'delong|mcnemar|cochran' scikitplot/api --include=*.py` (tests and vendored code excluded) finds nothing.
- Related code exists: `scikitplot/stats/_model_comparison.py`.

## Root cause / current understanding

Left out on purpose (maintainer, 2026-12-27): several open notes under `upcoming_changes/scikitplot/api/` report wrong numbers in the same plots, and a p-value beside a wrong curve would mislead.

## Expected behavior

A plot of two or more ROC curves that writes the areas and the p-value of `delong_test`. `cochran_q_test` with `method="exact"`: the permutation distribution of Q for few samples, with a limit on size and a clear error above it. A usage skill for `scikitplot.stats`, or a true reason in `usage_excluded`.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_roc_curve.py`
- `scikitplot/stats/_model_comparison.py`
- `pyproject.toml` (`usage_excluded`)

## Constraints and non-goals

No new base dependency; deterministic output for the same input; without the new option every plot stays as it is. Not before the open notes about `plot_roc` are solved.

## Edge cases to cover

- Curves of different samples: they are not paired, so there is no test
- More than two curves: how the p-values are corrected
- `delong_test` gives NaN when the areas differ without a variance: the plot says so

## Proposed direction

One pull request for the exact p-value, which needs no plot, and a later one for the plot.

## Verification / acceptance criteria

- The number in the plot is the one that `delong_test` returns
- The exact p-value of Cochran's Q equals a full enumeration with fractions, and for two models the exact p-value of `mcnemar_test`

## Documentation impact

User guide and API reference of `scikitplot.stats` and `scikitplot.api`.

## Release-note promotion

Required: `scikitplot.stats` / `feature`, one bullet, when the change lands.
