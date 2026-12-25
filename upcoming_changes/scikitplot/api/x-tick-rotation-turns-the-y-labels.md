---
title: "api: x_tick_rotation of plot_classifier_eval turns the labels of the y axis"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: x_tick_rotation of plot_classifier_eval turns the labels of the y axis

## Summary

`plot_classifier_eval(x_tick_rotation=45)` leaves the labels of the x axis as they are and turns those of the y axis.

## Why it matters

The option exists for long class names that cover each other on the x axis. It does not help there and makes the other axis harder to read.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris

import scikitplot.api as skplt

y = load_iris(return_X_y=True)[1]
ax = skplt.metrics.plot_classifier_eval(y, y, x_tick_rotation=45).axes[1]
print(
    "x labels:",
    ax.get_xticklabels()[0].get_rotation(),
    "degrees | y labels:",
    ax.get_yticklabels()[0].get_rotation(),
    "degrees",
)
```

It prints:

```text
x labels: 0.0 degrees | y labels: 45.0 degrees
```

`plot_confusion_matrix` turns the right labels.

## Root cause / current understanding

Verified. `rotation=x_tick_rotation` stands in the call of `set_yticklabels` and not in the call of `set_xticklabels` above it.

## Expected behavior

The labels of the x axis turn, those of the y axis do not.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_confusion_matrix.py`
- `scikitplot/api/metrics/_classification/tests/test__confusion_matrix.py`

## Constraints and non-goals

Nothing else in the plot changes.

## Edge cases to cover

- `x_tick_rotation=0`, the default
- Long names with 45 and 90 degrees

## Proposed direction

Move the argument to the other call.

## Verification / acceptance criteria

- A test reads the angle of the labels on both axes

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
