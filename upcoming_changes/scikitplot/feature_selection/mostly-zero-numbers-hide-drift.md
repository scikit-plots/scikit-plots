---
title: "feature_selection: drift of a number that is mostly zero is not seen"
status: open
kind: "bug"
area: "scikitplot/feature_selection"
discovered_during: "Drift charts, pull request 1525, on main 6e4b161 (2026-12-27)"
release_note: "required"
towncrier_section: "scikitplot.feature_selection"
towncrier_type: "fix"
towncrier_fragment: ""
---

# feature_selection: drift of a number that is mostly zero is not seen

## Summary

When more than nine tenths of a number are the same value, such as 0, its reference has one bucket for all values. Whatever comes later falls into it: the PSI is 0 and the status `stable`.

## Why it matters

Such columns are common: claims, refunds, late fees, minutes of a rare service. They can change completely, and the report calls them stable.

## Current evidence

Training: 5,000 rows, a share of zeros, the other amounts log-normal. Later: once with 10% zeros, once with the same zeros and all amounts times 20.

| Zeros in training | Borders kept | Later 10% zeros | Later amounts x 20 |
|---|---|---|---|
| 50% | 6 | 0.858 `drift` | 2.658 `drift` |
| 80% | 2 | 0.734 `drift` | 0.068 `stable` |
| 92% | 1 | 0.000 `stable` | 0.000 `stable` |
| 95% | 1 | 0.000 `stable` | 0.000 `stable` |

```python
import numpy as np, pandas as pd
from scikitplot.feature_selection import ReferenceProfile

rng = np.random.default_rng(0)


def claims(zeros, scale=1):
    amount = rng.lognormal(6, 1, 5000) * scale
    amount[rng.random(5000) < zeros] = 0
    return pd.DataFrame({"claim": amount})


reference = ReferenceProfile.fit(claims(0.95))
print(reference.features[0].cuts)  # (0.0,)
print(reference.drift(claims(0.10))[["psi", "status"]])  # 0.0, stable
```

## Root cause / current understanding

`_fit_reference` takes the 10%, 20%, ... 90% quantiles of all values and merges equal ones. When they are all 0, one border at 0 is left, and values equal to a border go to the upper bucket. So 0 and every amount share a bucket.

## Expected behavior

A value that fills one or more whole quantile steps has a bucket of its own, and the other values are split by their own quantiles. Both cases of the table are `drift`.

## Affected paths and ownership

- `scikitplot/feature_selection/_drift.py`: `_fit_reference`, `FeatureReference.bucket_counts`
- Owner: `maintenances/feature_selection/MAINTAINING.md`

## Constraints and non-goals

- A number without such a value keeps its borders and its PSI to the last digit.
- A stored reference can be read as before (`DRIFT_VERSION`, strict `from_dict`).

## Edge cases to cover

- The frequent value is the smallest, the largest, or in the middle
- Two frequent values
- A constant number
- Infinite and missing values

## Proposed direction

Keep the frequent value `v` between two borders: `v` and the next larger float (`numpy.nextafter`). Then take the quantiles of the values below and above it. The form of the stored reference stays the same.

## Verification / acceptance criteria

- The table above: every cell is `drift`
- The borders of a normal number are the same before and after

## Documentation impact

The module docstring of `_drift.py` ("Buckets by kind") and `docs/source/user_guide/feature_selection/drift.rst`.

## Release-note promotion

Required: `scikitplot.feature_selection` / `fix`, one bullet, when the change lands.
