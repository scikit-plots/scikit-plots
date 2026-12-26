---
title: "api: the calibration plot is empty for a model with two classes"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the calibration plot is empty for a model with two classes

## Summary

`plot_calibration` draws no curve for a model with two classes, only the diagonal. There is no error, only a line in the log about a "Shape mismatch". With `to_plot_class_index=0` or `None` it draws class 0 upside down. Three classes work.

## Why it matters

Two classes are the most common case, and the docstring promises it. An empty plot looks like a model without data, and the upside-down curve says that a good model is wrong everywhere.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.calibration import calibration_curve
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = make_classification(1000, weights=[0.7, 0.3], flip_y=0.2, random_state=0)
p = LogisticRegression().fit(X, y).predict_proba(X)


def curves(**options):
    ax = skplt.metrics.plot_calibration(y, [p], **options)
    return [
        line.get_ydata().round(2).tolist()
        for line in ax.get_lines()
        if "Clf" in line.get_label()
    ]


print("drawn:        ", curves())
print("right:        ", calibration_curve(y, p[:, 1], n_bins=10)[0].round(2).tolist())
print("class 0 drawn:", curves(to_plot_class_index=0))
print(
    "class 0 right:", calibration_curve(1 - y, p[:, 0], n_bins=10)[0].round(2).tolist()
)
```

It prints:

```text
drawn:         []
right:         [0.08, 0.1, 0.18, 0.29, 0.64, 0.58, 0.74, 0.86, 0.9, 0.92]
class 0 drawn: [[0.92, 0.9, 0.86, 0.74, 0.58, 0.64, 0.29, 0.18, 0.1, 0.08]]
class 0 right: [0.08, 0.1, 0.14, 0.26, 0.42, 0.36, 0.71, 0.82, 0.9, 0.92]
```

The right values come from scikit-learn's `calibration_curve`. The tests in `test__calibration.py` use two classes too and pass, because they only look for a crash.

## Root cause / current understanding

Verified. For two classes `label_binarize` returns one column, but the probabilities have two. The check that sees this only writes to the log; its `raise` is commented out. Then only column 0 exists. The default `to_plot_class_index=1` finds nothing to draw, and column 0 holds the labels of class 1 beside the probabilities of class 0. With two columns for two classes, as `plot_roc` makes them, the right curves were drawn in a trial.

## Expected behavior

The curve of each chosen class equals `calibration_curve` of that class.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_calibration.py`
- `scikitplot/api/metrics/_classification/tests/test__calibration.py`

## Constraints and non-goals

Three classes give the same curves as before. The wrong numbers on the axes of this plot are a note of their own (`calibration-axis-has-wrong-numbers.md`).

## Edge cases to cover

- One column of probabilities; words or `True`/`False` as labels; two models in one plot
- `to_plot_class_index` 0, 1 and `None`; `class_index=2` with three classes (also empty today)
- The names: with `class_index=2`, `class_names` and `to_plot_class_index=None` the curve has the name of the first class today. `_curve_names.py` makes the names for `plot_roc` and `plot_precision_recall`
- `pos_label=0`: with only two columns added, this curve is still upside down
- Two classes but three columns of probabilities: nothing is drawn today, and with only two columns added a wrong curve would be drawn; a clear `ValueError` is better

## Proposed direction

Give two classes two columns before the shapes are compared, and turn the logged mismatch into a `ValueError`.

## Verification / acceptance criteria

- A test reads the drawn line and compares it with `calibration_curve`, for class 0 and class 1; it fails on this commit

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
