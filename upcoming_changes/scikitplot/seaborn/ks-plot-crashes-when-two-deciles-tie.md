---
title: "seaborn: the KS plot crashes when two deciles share the largest KS value"
status: open
kind: "bug"
area: "scikitplot/seaborn"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.seaborn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# seaborn: the KS plot crashes when two deciles share the largest KS value

## Summary

`decileplot` with `kind="ks_statistic"`, with `kind="report"` and without `kind` stops with "too many values to unpack" when the largest KS value stands in two deciles.

## Why it matters

It depends on the data alone, so it comes as a surprise: 2 of 60 random samples with 100 rows crashed, none of 30 with 5000 rows. Small groups (`hue`) are hit most.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

import scikitplot.decile.kds as kds
import scikitplot.seaborn as sp

y = [1, 1, 1, 0] + [1, 0] * 7 + [0, 0]
data = pd.DataFrame({"y": y, "score": np.linspace(0.99, 0.01, 20)})
table = sp.decileplot(data, x="y", y="score", kind="df")
print("KS of the deciles:", table.KS.round(1).tolist())
for kind in ("ks_statistic", "report", None):
    try:
        sp.decileplot(data, x="y", y="score", kind=kind)
        print(kind, "works")
    except ValueError as error:
        print(kind, "->", error)
kds.plot_ks_statistic(data.y, data.score)
print("kds.plot_ks_statistic works")
```

It prints:

```text
KS of the deciles: [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 0.0]
ks_statistic -> too many values to unpack (expected 1)
report -> too many values to unpack (expected 1)
None -> too many values to unpack (expected 1)
kds.plot_ks_statistic works
```

The same data work in `scikitplot.decile.kds`.

## Root cause / current understanding

Verified. The mark takes all rows with the largest value (`dt[ks_max == dt.KS]`). With two rows Matplotlib returns two lines, and `(artist,) = ax.plot(...)` takes only one. The first such decile is already known as `ks_decile`.

## Expected behavior

One mark, at the first decile with the largest value, which is the one that the label names.

## Affected paths and ownership

- `scikitplot/seaborn/_decile.py`
- `scikitplot/seaborn/tests/test__decile.py`

## Constraints and non-goals

Data without a tie give the same plot.

## Edge cases to cover

- A tie of all deciles: KS 0 for a score that knows nothing
- Groups (`hue`) where one group has a tie
- KS is NaN because one class is missing

## Proposed direction

Use the one row of `idxmax()` for the mark.

## Verification / acceptance criteria

- The data of this note draw one mark at decile 1, for the three kinds

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.seaborn` / `fix`, one bullet, when the change lands.
