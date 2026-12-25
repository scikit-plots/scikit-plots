---
title: "decile, seaborn: the random column of the decile table ignores how many rows a group has"
status: open
kind: "bug"
area: "scikitplot/decile"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.decile"
towncrier_type: "fix"
towncrier_fragment: ""
---

# decile, seaborn: the random column of the decile table ignores how many rows a group has

## Summary

`cnt_resp_rndm` (in `seaborn.decileplot`: `cnt_resp_rndm_true`) is what a random choice would find in each group. It is the same number for every group, although the groups differ in size when the rows cannot be divided by ten. With fewer than ten rows it does not add up to the number of positives.

## Why it matters

It is the value that the model is compared with. For small data the model looks up to twice as good as it is.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

import scikitplot.decile.kds as kds
import scikitplot.seaborn as sp

for rows in (5, 25):
    y = np.arange(rows) % 2
    score = np.linspace(0.99, 0.01, rows)
    table = kds.decile_table(y, score)
    other = sp.decileplot(
        pd.DataFrame({"y": y, "score": score}), x="y", y="score", kind="df"
    )
    print(
        rows,
        "rows, positives:",
        y.sum(),
        "| rows in each group:",
        table.cnt_cust.astype(int).tolist(),
    )
    print(
        "  random, kds:    ",
        table.cnt_resp_rndm.tolist(),
        "sum",
        round(float(table.cnt_resp_rndm.sum()), 2),
    )
    print(
        "  random, seaborn:",
        other.cnt_resp_rndm_true.tolist(),
        "sum",
        round(float(other.cnt_resp_rndm_true.sum()), 2),
    )
    print(
        "  right:          ",
        (table.cnt_cust * y.mean()).round(2).tolist(),
        "sum",
        round(float((table.cnt_cust * y.mean()).sum()), 2),
    )
```

It prints:

```text
5 rows, positives: 2 | rows in each group: [1, 1, 1, 1, 1]
  random, kds:     [0.2, 0.2, 0.2, 0.2, 0.2] sum 1.0
  random, seaborn: [0.2, 0.2, 0.2, 0.2, 0.2] sum 1.0
  right:           [0.4, 0.4, 0.4, 0.4, 0.4] sum 2.0
25 rows, positives: 12 | rows in each group: [3, 2, 3, 2, 3, 2, 3, 2, 3, 2]
  random, kds:     [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2] sum 12.0
  random, seaborn: [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2] sum 12.0
  right:           [1.44, 0.96, 1.44, 0.96, 1.44, 0.96, 1.44, 0.96, 1.44, 0.96] sum 12.0
```

Right is the number of rows in the group times the share of positives.

## Root cause / current understanding

Verified. Both tables divide the number of positives by the number of deciles.

## Expected behavior

Rows of the group times the share of positives. The column adds up to all positives.

## Affected paths and ownership

- `scikitplot/decile/kds/_kds.py`
- `scikitplot/seaborn/_decile.py`
- `scikitplot/decile/kds/tests/test__kds.py`
- `scikitplot/seaborn/tests/test__decile.py`

## Constraints and non-goals

Nothing changes when the rows can be divided by the number of groups.

## Edge cases to cover

- Fewer rows than groups: the groups are then called 1, 3, 5, 7, 9; decide whether to number them without gaps or to refuse
- Weights in `decileplot`
- `change_deciles` and `n_deciles` other than 10

## Proposed direction

Work it out from the size of each group.

## Verification / acceptance criteria

- A test with 5, 25 and 100 rows compares the column with the formula, in both modules

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.decile` / `fix`, one bullet, when the change lands.
