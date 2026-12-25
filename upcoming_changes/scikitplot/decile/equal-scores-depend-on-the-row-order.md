---
title: "decile, seaborn, api: with equal scores the result depends on the order of the rows"
status: open
kind: "bug"
area: "scikitplot/decile"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.decile"
towncrier_type: "fix"
towncrier_fragment: ""
---

# decile, seaborn, api: with equal scores the result depends on the order of the rows

## Summary

When rows have the same score, `kds.decile_table`, `seaborn.decileplot` and `cumulative_gain_curve` give another result for the same data in another order. A model that gives everybody the same score can look perfect or useless.

## Why it matters

Trees, rounded scores and score cards have many equal scores. Data files are often sorted by the target, and then the model looks better or worse than it is.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

import scikitplot.decile.kds as kds
import scikitplot.seaborn as sp
from scikitplot.api._utils._helpers import cumulative_gain_curve

y = np.array([1] * 20 + [0] * 20)
score = np.full(40, 0.5)  # knows nothing
for name, order in (("positives first", y), ("positives last ", y[::-1])):
    table = kds.decile_table(order, score)
    other = sp.decileplot(
        pd.DataFrame({"y": order, "score": score}), x="y", y="score", kind="df"
    )
    print(
        name,
        "| found in the first half: kds",
        table.cum_resp_pct[4],
        "seaborn",
        other.cum_resp_true_pct[4],
        "gain curve",
        100 * float(cumulative_gain_curve(order, score)[1][20]),
        "| KS",
        table.KS.max(),
    )
```

It prints:

```text
positives first | found in the first half: kds 100.0 seaborn 100.0 gain curve 0.0 | KS 100.0
positives last  | found in the first half: kds 0.0 seaborn 0.0 gain curve 100.0 | KS 0.0
```

The right answer is 50% and KS 0 in every row, because the score says nothing.

## Root cause / current understanding

Verified. The rows are sorted by score and then cut into groups. Among equal scores the order of the input decides who comes first. The sort does not promise to keep that order either.

## Expected behavior

The same result for every order of the rows. Rows with equal scores count alike.

## Affected paths and ownership

- `scikitplot/decile/kds/_kds.py`
- `scikitplot/seaborn/_decile.py`
- `scikitplot/api/_utils/_helpers.py`
- `scikitplot/decile/kds/tests/test__kds.py`
- `scikitplot/seaborn/tests/test__decile.py`

## Constraints and non-goals

Data without equal scores give the same tables as before. `modelplotpy` adds a small random number on purpose, with a seed, and says so.

## Edge cases to cover

- All scores equal
- A group of equal scores across the border of two deciles
- Weights in `decileplot`
- Both kinds of sorted input

## Proposed direction

Spread the positives of rows with equal scores evenly over these rows before the groups are cut. Counts of a decile can then be fractions, so say this in the docstring and show it in the plan.

## Verification / acceptance criteria

- A test shuffles data with many equal scores and expects one table
- A test with a constant score expects 50% in the first half and KS 0

## Documentation impact

The docstrings of the two tables: what happens with equal scores.

## Release-note promotion

Required: `scikitplot.decile` / `fix`, one bullet, when the change lands.
