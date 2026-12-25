---
title: "api: the silhouette plot cuts off the worst points"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the silhouette plot cuts off the worst points

## Summary

The x axis of `plot_silhouette` always begins at -0.1. Silhouette values go down to -1. Everything below -0.1 is not shown.

## Why it matters

Points with a strongly negative value are the ones that lie in the wrong cluster. The plot is made to show them, and it hides them.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_samples

import scikitplot.api as skplt

X = load_iris(return_X_y=True)[0]
clusters = np.random.default_rng(1).integers(0, 3, len(X))
ax = skplt.metrics.plot_silhouette(X, clusters)
values = silhouette_samples(X, clusters)
print("axis begins at", ax.get_xlim()[0], "| smallest value", values.min().round(2))
print("points cut:", int((values < ax.get_xlim()[0]).sum()), "of", len(values))
```

It prints:

```text
axis begins at -0.1 | smallest value -0.21
points cut: 50 of 150
```

A bad clustering, as it is found on the way to a good one.

## Root cause / current understanding

Verified. `ax.set_xlim([-0.1, 1])` and `ax.set_xticks(np.arange(-0.1, 1.0, 0.2))` are fixed numbers. The names of the clusters stand at x = -0.05, inside the data.

## Expected behavior

The axis begins at or below the smallest value.

## Affected paths and ownership

- `scikitplot/api/metrics/_clustering/_silhouette.py`
- `scikitplot/api/metrics/_clustering/tests/test__silhouette.py`

## Constraints and non-goals

A plot whose values are all above -0.1 looks as before. `scikitplot/api/plotters.py` holds an old copy that is marked for removal.

## Edge cases to cover

- All values positive
- Values near -1
- Many clusters: the names stay readable and do not cover the bars

## Proposed direction

Take the left end from the data, and place the names beside the axis.

## Verification / acceptance criteria

- A test with a bad clustering finds every value inside the axis

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
