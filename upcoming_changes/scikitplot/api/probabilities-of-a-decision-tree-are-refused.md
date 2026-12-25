---
title: "api: ROC and precision-recall refuse the probabilities of a decision tree"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: ROC and precision-recall refuse the probabilities of a decision tree

## Summary

`plot_roc` and `plot_precision_recall` stop with an error when all probabilities are 0 or 1. A `DecisionTreeClassifier` with its default settings gives exactly such probabilities.

## Why it matters

A very common first model cannot be plotted, and the message says that its probabilities are not allowed. scikit-learn draws both curves.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import scikitplot.api as skplt

X, X_test, y, y_test = train_test_split(
    *load_breast_cancer(return_X_y=True), random_state=0
)
p = DecisionTreeClassifier(random_state=0).fit(X, y).predict_proba(X_test)
for plot in (skplt.metrics.plot_roc, skplt.metrics.plot_precision_recall):
    try:
        plot(y_test, p)
    except ValueError as error:
        print(plot.__name__, "->", error)
print("scikit-learn: ROC AUC", round(roc_auc_score(y_test, p[:, 1]), 4))
```

It prints:

```text
plot_roc -> `y_probas` should contain continuous values, not binary (0/1) scores.
plot_precision_recall -> `y_probas` should contain continuous values, not binary (0/1) scores.
scikit-learn: ROC AUC 0.8939
```

`p` comes from `predict_proba`, unchanged.

## Root cause / current understanding

Verified. `is_continuous` in `validate_y_probas_bounds` refuses any array whose values are exactly 0 and 1. It is there on purpose: it catches people who pass `predict` in place of `predict_proba`. That mistake gives one column, never one column for each class.

## Expected behavior

A table with one column for each class is accepted, whatever its values are.

## Affected paths and ownership

- `scikitplot/api/_utils/validation.py`
- `scikitplot/api/_utils/tests/test_validation.py`

## Constraints and non-goals

The help for people who pass `predict` stays: one column of only 0 and 1 is still refused, or answered with a warning that names `predict_proba`.

## Edge cases to cover

- One column of 0 and 1
- Two and three columns of 0 and 1
- Decision scores that are 0 and 1 after they were scaled
- `plot_calibration` and `kds.decile_table`, which use the same check

## Proposed direction

Ask the question only for one column.

## Verification / acceptance criteria

- A test plots the tree of this note and compares the area with scikit-learn
- A test keeps the answer for one column of `predict`

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
