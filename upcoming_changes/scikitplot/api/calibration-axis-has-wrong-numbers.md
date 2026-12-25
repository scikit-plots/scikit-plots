---
title: "api: the axes of the calibration plot carry wrong numbers"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the axes of the calibration plot carry wrong numbers

## Summary

Every second number on both axes of `plot_calibration` is wrong: the mark at 0.15 is written as 0.2, 0.45 as 0.5, 0.75 as 0.8 and 1.05 as 1.1.

## Why it matters

The plot is made to compare a promised probability with a seen share, point by point. Whoever reads it at a mark is wrong by 0.05.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
p = LogisticRegression(max_iter=500).fit(X, y).predict_proba(X)
ax = skplt.metrics.plot_calibration(y, [p])
ax.figure.canvas.draw()
for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
    low, high = axis.get_view_interval()
    marks = zip(axis.get_ticklocs(), axis.get_ticklabels())
    print(
        name,
        [
            (round(float(at), 2), text.get_text())
            for at, text in marks
            if low <= at <= high + 1e-9
        ],
    )
```

It prints:

```text
x [(0.0, '0.0'), (0.15, '0.2'), (0.3, '0.3'), (0.45, '0.5'), (0.6, '0.6'), (0.75, '0.8'), (0.9, '0.9'), (1.05, '1.1')]
y [(0.0, '0.0'), (0.15, '0.2'), (0.3, '0.3'), (0.45, '0.5'), (0.6, '0.6'), (0.75, '0.8'), (0.9, '0.9'), (1.05, '1.1')]
```

The first number is where the mark stands, the second is what is written there.

## Root cause / current understanding

Verified. `MaxNLocator(nbins=10)` puts the marks 0.15 apart, and `FormatStrFormatter("%.1f")` writes them with one digit. Without the two formatter lines the numbers were right in a trial. The other plots have the same lines, commented out.

## Expected behavior

Every number equals the place of its mark.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_calibration.py`
- `scikitplot/api/metrics/_classification/tests/test__calibration.py`

## Constraints and non-goals

Only the marks of this plot. The empty plot for two classes is a note of its own (`calibration-plot-is-empty-for-two-classes.md`) and changes the same file, so one goes after the other.

## Edge cases to cover

- A small figure, where Matplotlib chooses fewer marks
- A figure that the user zooms

## Proposed direction

Remove the two formatter lines, or fix the marks at steps of 0.1 or 0.2.

## Verification / acceptance criteria

- A test draws the figure and compares each written number with its place, on both axes and for two figure sizes

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
