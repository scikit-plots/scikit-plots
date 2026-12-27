---
title: "feature_selection: a column that has lost its values is not called drift"
status: open
kind: "bug"
area: "scikitplot/feature_selection"
discovered_during: "Check of pull request 1525 by another chat (2026-12-27); true on main 6e4b161 too"
release_note: "required"
towncrier_section: "scikitplot.feature_selection"
towncrier_type: "fix"
towncrier_fragment: ""
---

# feature_selection: a column that has lost its values is not called drift

## Summary

`ReferenceProfile.drift` calls a feature `insufficient` when fewer than `min_count` values are left. That is so for a small table, and also for thousands of rows in which the column is suddenly empty.

## Why it matters

A broken import empties a column. A job that looks for `status == "drift"` finds nothing. The more values are lost, the quieter the report gets.

## Current evidence

Training: 5,000 rows, no value missing. Later: 4,000 rows.

| Values left | PSI | Status |
|---|---|---|
| 40 | 13.75 | `drift` |
| 29 | none | `insufficient` |
| 0 | none | `insufficient` |

```python
import numpy as np, pandas as pd
from scikitplot.feature_selection import ReferenceProfile

rng = np.random.default_rng(0)
reference = ReferenceProfile.fit(pd.DataFrame({"income": rng.gamma(2, 9, 5000)}))
later = pd.DataFrame({"income": rng.gamma(2, 9, 4000)})
for left in (40, 29, 0):
    print(left, reference.drift(later.where(later.index < left))[["psi", "status"]])
```

## Root cause / current understanding

`drift` counts the values that are not missing and stops below `min_count`, before it looks at the bucket of the missing values. The share of that bucket is known from all rows, so it can be judged.

## Expected behavior

A feature is `drift` when at least `min_count` rows came and the missing share alone reaches the alert threshold.

## Affected paths and ownership

- `scikitplot/feature_selection/_drift.py`: `ReferenceProfile.drift`
- `scikitplot/feature_selection/_drift_plots.py`: `_lost_values` does this for the charts already, and is not needed afterwards
- Owner: `maintenances/feature_selection/MAINTAINING.md`

## Constraints and non-goals

- A table with fewer than `min_count` rows stays `insufficient`.
- A column that was nearly empty in the training stays `insufficient` when few values come.
- Features with enough values keep their result to the last digit.

## Edge cases to cover

- 0, 1 and 29 values left
- Numbers, text and yes/no columns, emptied as `NaN` and as `None`
- A column that was 99% empty in the training, in a table of 40 rows
- The opposite: a column that was empty in the training and is full now

## Proposed direction

Take the PSI of two buckets, missing and not missing, as `_lost_values` does. When it reaches the alert threshold, the status is `drift`. Report the larger one of this PSI and the PSI of all buckets, so that number and status agree: joined buckets give less in theory, but with the floor `epsilon` there are exceptions (0.6% of 200,000 random pairs).

## Verification / acceptance criteria

- The table above: `drift` in all three rows
- The charts show the same order as before

## Documentation impact

The docstring of `ReferenceProfile.drift` (its list of statuses) and `docs/source/user_guide/feature_selection/drift.rst`.

## Release-note promotion

Required: `scikitplot.feature_selection` / `fix`, one bullet, when the change lands.
