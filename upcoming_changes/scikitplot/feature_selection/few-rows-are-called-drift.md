---
title: "feature_selection: with few rows, chance alone is called drift"
status: open
kind: "reliability"
area: "scikitplot/feature_selection"
decision: "From how many rows on may a feature be judged: a higher fixed number, or a number that grows with its buckets (advice: the second, at least 20 rows per bucket)?"
discovered_during: "Drift charts, pull request 1525, on main 6e4b161 (2026-12-27)"
release_note: "required"
towncrier_section: "scikitplot.feature_selection"
towncrier_type: "fix"
towncrier_fragment: ""
---

# feature_selection: with few rows, chance alone is called drift

## Summary

`ReferenceProfile.drift` judges a feature from 30 values on (`DriftPolicy.min_count`). With so few values the PSI is large although nothing has changed, and the status is `warn` or `drift`.

## Why it matters

People who compare small batches, or days with few rows, get an alarm for data that is the same. After some false alarms nobody looks at the true one.

## Current evidence

Reference: 5,000 rows. Later data: the same distribution. The default policy.

| Feature | Rows | `warn` | `drift` |
|---|---|---|---|
| one normal number, 10 buckets, 1,000 runs | 30 | 30.4% | 67.5% |
| | 50 | 60.4% | 28.1% |
| | 100 | 38.3% | 1.3% |
| | 200 | 3.2% | 0.0% |
| | 300 | 0.2% | 0.0% |
| 40 categories, 300 runs | 30 | 0.0% | 100.0% |
| | 100 | 1.0% | 99.0% |
| | 200 | 57.3% | 42.7% |
| | 500 | 23.7% | 0.0% |
| | 1,000 | 0.0% | 0.0% |

To repeat one row of the first table:

```python
import numpy as np, pandas as pd
from scikitplot.feature_selection import ReferenceProfile

rng = np.random.default_rng(0)
reference = ReferenceProfile.fit(pd.DataFrame({"x": rng.normal(size=5000)}))
runs = [reference.drift(pd.DataFrame({"x": rng.normal(size=30)})) for _ in range(1000)]
print(pd.concat(runs)["status"].value_counts(normalize=True))
```

## Root cause / current understanding

Without any drift the PSI is about `(buckets - 1) * (1 / rows of training + 1 / rows of now)`. The thresholds 0.1 and 0.25 do not depend on the number of rows, and `min_count` does not depend on the number of buckets. The measured medians agree: 0.344 for 30 rows (0.30 by the formula), 0.088 for 100 (0.09).

## Expected behavior

With the default policy, data of the same distribution is `stable` or `insufficient` in at least 95% of the runs, for a number and for a feature with many categories.

## Affected paths and ownership

- `scikitplot/feature_selection/_policy.py`: `DriftPolicy.min_count`
- `scikitplot/feature_selection/_drift.py`: `ReferenceProfile.drift`
- Owner: `maintenances/feature_selection/MAINTAINING.md`

## Constraints and non-goals

- The PSI itself and the two thresholds stay as they are.
- An explicit `min_count` in a policy keeps its meaning.

## Edge cases to cover

- A feature with one bucket, and one with 50 categories
- A small training table: its rows count too
- A stored reference whose policy has the old default

## Proposed direction

Judge a feature only from `max(min_count, k * buckets)` values on. With `k = 20` this is 200 rows for 10 buckets (3.2% `warn` above) and 800 for 40 categories. The report says `insufficient` below it.

## Verification / acceptance criteria

- The table above, repeated with fixed seeds: `warn` and `drift` together at most 5% in every row that is judged
- A real shift of one standard deviation is still `drift` at 200 rows

## Documentation impact

`docs/source/user_guide/feature_selection/drift.rst` (its warning gets shorter), the docstrings of `DriftPolicy` and `ReferenceProfile.drift_over_time`.

## Release-note promotion

Required: `scikitplot.feature_selection` / `fix`, one bullet, when the change lands.
