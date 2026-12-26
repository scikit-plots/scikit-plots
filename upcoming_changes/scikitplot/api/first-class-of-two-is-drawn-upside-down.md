---
title: "api, decile: with two classes, class_index=0 draws a good model upside down"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "Check of PR 1496, tried again on main 481a8c7 (2026-12-26)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api, decile: with two classes, class_index=0 draws a good model upside down

## Summary

With two classes, `plot_roc` and `plot_precision_recall` with `class_index=0` compare the labels of the second class with the probabilities of the first. `kds.decile_table` does the same, and also with `pos_label=0` alone. Nothing is told.

## Why it matters

A good model is shown as worse than chance: 0.03 in place of 0.97. The legend names both classes, so the picture looks complete.

## Current evidence

Main commit `481a8c7`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import scikitplot.api as skplt
import scikitplot.decile.kds as kds

X, y = load_breast_cancer(return_X_y=True)
X = X[:, :3]
p = LogisticRegression(max_iter=5000).fit(X, y).predict_proba(X)
print("right, class 0:", round(roc_auc_score(y == 0, p[:, 0]), 4))
for number in (0, 1):
    for plot in (skplt.metrics.plot_roc, skplt.metrics.plot_precision_recall):
        lines = plot(y, p, class_index=number).get_lines()
        print(number, plot.__name__, [line.get_label() for line in lines[:2]])
for options in (
    {},
    {"class_index": 0},
    {"pos_label": 0},
    {"pos_label": 0, "class_index": 0},
):
    print("decile table", options, round(kds.decile_table(y, p, **options).KS.max(), 1))
```

It prints:

```text
right, class 0: 0.9728
0 plot_roc ['Class 0 (area = 0.0272)', 'Class 1 (area = 0.0272)']
0 plot_precision_recall ['Class 0 (area = 0.2161)', 'Class 1 (area = 0.4167)']
1 plot_roc ['Class 0 (area = 0.9728)', 'Class 1 (area = 0.9728)']
1 plot_precision_recall ['Class 0 (area = 0.9618)', 'Class 1 (area = 0.9827)']
decile table {} 83.0
decile table {'class_index': 0} 0.0
decile table {'pos_label': 0} 0.0
decile table {'pos_label': 0, 'class_index': 0} 82.7
```

The right value comes from scikit-learn.

## Root cause / current understanding

Verified. With two classes `validate_y_true` looks only at `pos_label` and never at `class_index`. `validate_y_probas` looks only at `class_index`, cuts out that column, and does not know `pos_label`. So each option moves one side of the comparison and not the other.

In a trial for the two plots, taking the second column whenever there are two gave the right curves.

## Expected behavior

- The docstrings of the two plots say that `class_index` is ignored for two classes. Then 0, 1 and nothing give the same picture.
- In the decile table, `pos_label` and `class_index` choose the same class for the labels and for the probabilities.

## Affected paths and ownership

- `scikitplot/api/_utils/validation.py`
- `scikitplot/api/_utils/tests/test_validation.py`

## Constraints and non-goals

- `decile_table(y, p, pos_label=0, class_index=0)` is right today and stays right. The simple repair of the trial breaks it.
- A number outside the table is still refused. The simple repair of the trial broke `test_invalid_class_index`.
- Three and more classes stay as they are. A class that is missing in the test data is a note of its own (`a-missing-class-moves-the-columns.md`) and changes the same file, so one goes after the other.

## Edge cases to cover

- Words as labels, and labels such as 1 and 2 or -1 and 1
- One column of probabilities: it belongs to the positive class, as today
- `pos_label` without `class_index`, and the other way round
- Two classes in the labels, three columns of probabilities

## Proposed direction

Choose the positive class once, for the labels and the probabilities together, and give both functions the same answer.

## Verification / acceptance criteria

- A test compares the areas with scikit-learn for `class_index` 0, 1 and not given
- A test does the same for the decile table with each pair of `pos_label` and `class_index`
- Both fail before the change

## Documentation impact

The docstrings of `decile_table` and its plots say what the two options do with two classes.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
