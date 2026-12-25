---
title: "api: ROC and precision-recall ignore class_names, and call every class by the number of its column"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: ROC and precision-recall ignore class_names, and call every class by the number of its column

## Summary

`plot_roc` and `plot_precision_recall` take `class_names` and never use it. The legend always says "Class 0", "Class 1". With `class_index=2` the third class is called "Class 1" as well.

## Why it matters

With `class_index` the legend names the wrong class. With names, the reader cannot see which curve belongs to which class.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
p = LogisticRegression(C=0.01, max_iter=500).fit(X, y).predict_proba(X)
names = ["setosa", "versicolor", "virginica"]
for plot in (skplt.metrics.plot_roc, skplt.metrics.plot_precision_recall):
    for options in ({"class_names": names}, {"class_index": 2}):
        ax = plot(y, p, **options)
        print(
            plot.__name__,
            list(options),
            [
                line.get_label()
                for line in ax.get_lines()
                if "Class" in line.get_label()
            ],
        )
```

It prints:

```text
plot_roc ['class_names'] ['Class 0 (area = 1.0000)', 'Class 1 (area = 0.9556)', 'Class 2 (area = 0.9858)']
plot_roc ['class_index'] ['Class 0 (area = 0.9858)', 'Class 1 (area = 0.9858)']
plot_precision_recall ['class_names'] ['Class 0 (area = 1.0000)', 'Class 1 (area = 0.8695)', 'Class 2 (area = 0.9750)']
plot_precision_recall ['class_index'] ['Class 0 (area = 0.9928)', 'Class 1 (area = 0.9750)']
```

`plot_calibration` uses the names.

## Root cause / current understanding

Verified. Both functions set `class_names = classes` when it is missing, and then write `classes[i]`. `classes` is `np.arange(number of columns)`, so it is the number of the column, not the label. After `class_index` has cut out one class there are two columns, "not this class" and "this class", which are called 0 and 1.

## Expected behavior

The legend shows the given name; without names, the label as it stands in `y_true`. With `class_index` it names that class.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_roc_curve.py`
- `scikitplot/api/metrics/_classification/_precision_recall_curve.py`
- `scikitplot/api/metrics/_classification/tests/test__roc_curve.py`
- `scikitplot/api/metrics/_classification/tests/test__precision_recall_curve.py`

## Constraints and non-goals

Colours and curves do not change.

## Edge cases to cover

- Words as labels
- `class_index` together with `class_names`
- Too few names: a clear `ValueError`
- `to_plot_class_index` with some of the classes

## Proposed direction

Write `class_names[i]`, and keep the labels of the classes until the legend is made.

## Verification / acceptance criteria

- A test reads the legend of both plots, with names, with words as labels and with `class_index=2`

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
