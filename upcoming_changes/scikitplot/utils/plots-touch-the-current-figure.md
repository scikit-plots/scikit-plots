---
title: "utils, api, seaborn: some plots touch the figure that is current, not the one they were given"
status: open
kind: "bug"
area: "scikitplot/utils"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.utils"
towncrier_type: "fix"
towncrier_fragment: ""
---

# utils, api, seaborn: some plots touch the figure that is current, not the one they were given

## Summary

Three calls work on whatever figure Matplotlib used last. `save_fig=True` saves that figure and not the plot. `decileplot(kind="df")`, which only returns a table, closes it. `plot_feature_importances(ax=...)` puts its legend there.

## Why it matters

With more than one figure or more than one plot side by side, a saved file holds something else, and work that the user has open is lost.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt
import scikitplot.seaborn as sp

X, y = make_classification(300, random_state=0)
model = LogisticRegression().fit(X, y)
p = model.predict_proba(X)

mine, ax = plt.subplots()
plt.figure()  # another figure, still empty, is current now
skplt.metrics.plot_roc(y, p, ax=ax, save_fig=True, save_fig_filename="roc.png")
print(
    "saved file is an empty white page:",
    bool(plt.imread(os.path.join("result_images", "roc.png")).min() == 1),
)

mine, axes = plt.subplots(1, 2)
axes[0].plot([1, 2])
sp.decileplot(pd.DataFrame({"y": y, "score": p[:, 1]}), x="y", y="score", kind="df")
print(
    "after asking for a table, my figure is open:",
    plt.fignum_exists(mine.number),
    "| plots left in it:",
    len(mine.axes),
    "of 2",
)

mine, (left, right) = plt.subplots(1, 2)
skplt.estimators.plot_feature_importances(model, ax=left)
print(
    "legend on my plot:",
    left.get_legend() is not None,
    "| on its neighbour:",
    right.get_legend() is not None,
)
```

It prints:

```text
saved file is an empty white page: True
after asking for a table, my figure is open: False | plots left in it: 0 of 2
legend on my plot: False | on its neighbour: True
```

The figure and the axes are given in the first and the third case. In the second case no plot is asked for.

## Root cause / current understanding

Verified. The functions ask `pyplot` for the current figure although they hold their own: `_plt.savefig(...)` in `save_plot_decorator`, `plt.gca().remove()`, `plt.gcf().clf()`, `plt.clf()` and `plt.close()` at the end of `decileplot`, and `plt.legend(...)` in `plot_feature_importances`.

## Expected behavior

A plot changes, saves and closes only what it was given or what it made itself. Asking for a table touches no figure.

## Affected paths and ownership

- `scikitplot/utils/_matplotlib.py`
- `scikitplot/seaborn/_decile.py`
- `scikitplot/api/estimators/_classifier/_feature_importances.py`
- `scikitplot/utils/tests/test__matplotlib.py`
- `scikitplot/seaborn/tests/test__decile.py`

## Constraints and non-goals

Without `ax` and `fig` everything works as before.

## Edge cases to cover

- Functions that return an axes, a figure, an array of axes or a tuple: find the figure for each
- `decileplot(kind="df")` when no figure is open: none is left behind
- `plt.tight_layout()` in the silhouette, importance and evaluation plots, which also arranges the current figure
- Files saved by `stack`

## Proposed direction

Take the figure from the result or from the `ax` that was given. For the table, return before a figure is made.

## Verification / acceptance criteria

- A test with two open figures for each of the three cases fails on this commit

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.utils` / `fix`, one bullet, when the change lands.
