---
title: "decile: print_labels explains names that the decile table does not have"
status: open
kind: "docs-contract"
area: "scikitplot/decile"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.decile"
towncrier_type: "fix"
towncrier_fragment: ""
---

# decile: print_labels explains names that the decile table does not have

## Summary

`kds.print_labels` explains the columns of the decile table. Three of its names are not in the table, four columns of the table are not explained, and `prob_max` is called the minimum.

## Why it matters

The text is there for people who do not know the table yet. They look for columns that do not exist.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import contextlib
import io

import numpy as np

import scikitplot.decile.kds as kds

out = io.StringIO()
with contextlib.redirect_stdout(out):
    kds.print_labels()
explained = [line.split(":")[0].strip() for line in out.getvalue().splitlines()[2:]]
table = kds.decile_table(np.arange(20) % 2, np.linspace(0.99, 0.01, 20))
print(
    "explained, not in the table:",
    [name for name in explained if name not in table.columns],
)
print(
    "in the table, not explained:",
    [name for name in table.columns if name not in explained],
)
print([line.strip() for line in out.getvalue().splitlines() if "prob_max" in line][0])
```

It prints:

```text
explained, not in the table: ['cnt_events', 'cum_events', 'cum_events_pct']
in the table, not explained: ['decile', 'cnt_cust', 'cum_cust', 'cum_cust_pct']
prob_max         : Minimum probability in a particular decile
```

`resp_rate` is explained with `cnt_cust`, a name that the text itself never explains.

## Root cause / current understanding

Verified. The text is written by hand and was not changed when the columns got other names.

## Expected behavior

One line for each column of the table, in its order, and no other.

## Affected paths and ownership

- `scikitplot/decile/kds/_kds.py`
- `scikitplot/decile/kds/tests/test__kds.py`

## Constraints and non-goals

The columns of the table keep their names. The text of `scikitplot.seaborn` has no wrong names.

## Edge cases to cover

- `feature_infos=True` prints the same text

## Proposed direction

Correct the names and the word, and add the missing column names.

## Verification / acceptance criteria

- A test compares the explained names with the columns of a table

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.decile` / `fix`, one bullet, when the change lands.
