---
title: "api: the chance level of the precision-recall plot is always 0.00 or 0.50"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the chance level of the precision-recall plot is always 0.00 or 0.50

## Summary

`plot_precision_recall(plot_chance_level=True)`, the default, says that a model without any skill reaches 0.00. With `class_index=1` it says 0.50. The right value is the share of rows of the class.

## Why it matters

The chance level is what a reader compares the curve with. A line at 0.00 makes every model look good, and a line at 0.50 makes a good model for a rare class look bad.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = make_classification(1000, weights=[0.9, 0.1], random_state=0)
p = LogisticRegression().fit(X, y).predict_proba(X)
for options in ({}, {"class_index": 1}, {"class_index": 0}):
    ax = skplt.metrics.plot_precision_recall(y, p, **options)
    print(
        options,
        [line.get_label() for line in ax.get_lines() if "Chance" in line.get_label()],
    )
print("share of class 1:", y.mean().round(3))
```

It prints:

```text
{} ['Chance level (AP = 0.00)']
{'class_index': 1} ['Chance level (AP = 0.50)']
{'class_index': 0} ['Chance level (AP = 0.50)']
share of class 1: 0.103
```

A model that gives every row the same score reaches exactly this share: scikit-learn's `average_precision_score(y, constant)` equals `y.mean()`.

## Root cause / current understanding

Verified. `class_count = collections.Counter(y_true.ravel())` counts the zeros and ones of all class columns together, so with two classes each stands for one half. It is then asked for `class_index`: `None` is not in it and gives 0, and 0 or 1 give one half.

## Expected behavior

The line stands at the share of rows of the class that is drawn, and its label names that class.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_precision_recall_curve.py`
- `scikitplot/api/metrics/_classification/tests/test__precision_recall_curve.py`

## Constraints and non-goals

The diagonal line in the same plot has another cause (`precision-recall-random-line-is-a-diagonal.md`).

## Edge cases to cover

- Several classes in one plot: one level per drawn class, in its colour, or none
- The micro average: its level is the share of ones in all columns together
- `plot_chance_level=False`

## Proposed direction

Take the mean of the column of each drawn class.

## Verification / acceptance criteria

- A test compares the height of the line with the share of the class, for a rare class and for three classes

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
