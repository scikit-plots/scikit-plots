---
title: "api, decile: when a class is missing in the test data, the labels are compared with the wrong column"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api, decile: when a class is missing in the test data, the labels are compared with the wrong column

## Summary

When the test data lack one of the classes of the model, `plot_roc` and `plot_precision_recall` with `class_index` compare the labels of one class with the probabilities of another, without a word. `kds.decile_table` does the same. Without `class_index` the plots stop with a shape mismatch.

## Why it matters

A small test set or a rare class is enough. A good model is shown as worse than chance: 0.09 in place of 0.91.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import scikitplot.api as skplt
import scikitplot.decile.kds as kds

X, y = load_iris(return_X_y=True)
p = LogisticRegression(C=0.01, max_iter=500).fit(X, y).predict_proba(X)
y, p = y[y != 0], p[y != 0]  # the test data have no row of class 0
ax = skplt.metrics.plot_roc(y, p, class_index=1)
print("drawn:", ax.get_lines()[1].get_label())
print("right:", round(roc_auc_score(y == 1, p[:, 1]), 4))
print(
    "decile table, first row:",
    kds.decile_table(y, p, class_index=1).cnt_resp[0],
    "right:",
    kds.decile_table(y == 1, p[:, 1]).cnt_resp[0],
)
try:
    skplt.metrics.plot_roc(y, p)
except ValueError as error:
    print("without class_index:", error)
```

It prints:

```text
drawn: Class 1 (area = 0.0888)
right: 0.9112
decile table, first row: 1.0 right: 9.0
without class_index: Shape mismatch `y_true` shape (100, 2), `y_probas` shape (100, 3)
```

The right value comes from scikit-learn. The probabilities have three columns, so the missing class can be seen.

## Root cause / current understanding

Verified. `validate_y_true` knows only the classes that are in `y_true`. Here these are 1 and 2. It treats them as two classes and takes the second, class 2, as the positive one. `class_index` is not looked at in this branch. `validate_y_probas` cuts out column 1, which belongs to class 1.

## Expected behavior

`class_index` means the same class for the labels and for the probabilities. When the classes cannot be matched with the columns, a `ValueError` says so.

## Affected paths and ownership

- `scikitplot/api/_utils/validation.py`
- `scikitplot/api/_utils/tests/test_validation.py`

## Constraints and non-goals

Data with all classes give the same plots as before.

## Edge cases to cover

- The first, the middle and the last class is missing
- Only two of three classes are left, and only two of four
- Words as labels: the columns follow the sorted labels of the model, which the plot does not know
- Two classes in the labels and one column of probabilities: works as before

## Proposed direction

Check the labels and the probabilities together. When there are more columns than classes in `y_true`, ask for the labels of the columns (an option such as `labels`), and refuse without them. Never guess.

## Verification / acceptance criteria

- A test for each missing class compares the area with scikit-learn, or expects the clear error
- The decile table is tested in the same way

## Documentation impact

The option in the docstrings, when one is added.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
