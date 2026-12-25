---
title: "seaborn: a report in one part of a figure erases the other parts"
status: open
kind: "bug"
area: "scikitplot/seaborn"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.seaborn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# seaborn: a report in one part of a figure erases the other parts

## Summary

`decileplot(kind="report")`, which is also the default, and `evalplot(kind="all")` remove everything from the figure of the given `ax`, also the plots that the user has drawn beside it.

## Why it matters

Work of the user is lost without a word. The axes that is returned is no longer part of any figure, so a title set on it is never seen.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scikitplot.seaborn as sp

rng = np.random.default_rng(0)
score = rng.random(600)
y = (rng.random(600) < score).astype(int)
data = pd.DataFrame({"y": y, "score": score, "answer": (score > 0.5).astype(int)})
calls = {
    "decileplot, no kind": lambda ax: sp.decileplot(data, x="y", y="score", ax=ax),
    "decileplot, report ": lambda ax: sp.decileplot(
        data, x="y", y="score", kind="report", ax=ax
    ),
    "evalplot, all      ": lambda ax: sp.evalplot(
        data, x="y", y="answer", kind="all", ax=ax
    ),
}
for name, call in calls.items():
    figure, (left, right) = plt.subplots(1, 2)
    left.plot([1, 2, 3])
    with contextlib.redirect_stdout(io.StringIO()):
        returned = call(right)
    print(
        name,
        "| my left plot is still there:",
        left in figure.axes,
        "| the returned axes is in the figure:",
        returned in figure.axes,
    )
```

It prints:

```text
decileplot, no kind | my left plot is still there: False | the returned axes is in the figure: False
decileplot, report  | my left plot is still there: False | the returned axes is in the figure: False
evalplot, all       | my left plot is still there: False | the returned axes is in the figure: False
```

The left plot has nothing to do with the call.

## Root cause / current understanding

Verified. Both functions need several panels. They clear the whole figure (`fig.clf()`), change its size and fill it with new axes.

## Expected behavior

The panels stand in the place of the given `ax`. Everything else in the figure stays.

## Affected paths and ownership

- `scikitplot/seaborn/_decile.py`
- `scikitplot/seaborn/_confusion_matrix.py`
- `scikitplot/seaborn/tests/test__decile.py`
- `scikitplot/seaborn/tests/test__confusion_matrix.py`

## Constraints and non-goals

Without `ax` the result looks as before.

## Edge cases to cover

- The figure has one plot only: it may still grow
- An `ax` that was placed by hand and is in no grid
- `hue` with a report: today each group erases the one before
- What to return: an axes that is in the figure

## Proposed direction

Divide the place of the given `ax` (`ax.get_subplotspec().subgridspec(2, 2)`, or `inset_axes` when it has none), and resize only a figure that the function has made.

## Verification / acceptance criteria

- A test keeps a neighbour for each of the calls
- The returned axes is part of the figure

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.seaborn` / `fix`, one bullet, when the change lands.
