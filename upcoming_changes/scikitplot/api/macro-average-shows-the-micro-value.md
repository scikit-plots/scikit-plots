---
title: "api: the macro average of the precision-recall plot shows the value of the micro average"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the macro average of the precision-recall plot shows the value of the micro average

## Summary

With `plot_macro=True`, `plot_precision_recall` writes the micro value beside the macro curve, and it ignores `pr_auc`. The curve itself is made by interpolating over precision, which does not rise steadily, so it is not the mean of the class curves either.

## Why it matters

Macro is asked for when small classes count as much as large ones. The plot gives the other number without a word.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import label_binarize

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
p = LogisticRegression(C=0.01, max_iter=500).fit(X, y).predict_proba(X)
one_hot = label_binarize(y, classes=[0, 1, 2])
for pr_auc in ("average_precision", "pr_auc"):
    ax = skplt.metrics.plot_precision_recall(y, p, plot_macro=True, pr_auc=pr_auc)
    print(
        pr_auc,
        [line.get_label() for line in ax.get_lines() if "average" in line.get_label()],
    )
print("right macro: %.4f" % average_precision_score(one_hot, p, average="macro"))
print("right micro: %.4f" % average_precision_score(one_hot, p, average="micro"))
```

It prints:

```text
average_precision ['micro-average (area = 0.9522)', 'macro-average (area = 0.9522)']
pr_auc ['micro-average (area = 0.9520)', 'macro-average (area = 0.9522)']
right macro: 0.9496
right micro: 0.9522
```

The right values are average precision from scikit-learn.

## Root cause / current understanding

Verified. The label uses `average_precision_score(y_true.ravel(), y_probas.ravel(), average="macro")`. After `ravel()` there is one column, so `average="macro"` has nothing to average and the result is the micro value. The curve uses `np.interp(all_precision, precision_dict[i], recall_dict[i])`; `np.interp` needs rising x values (NumPy calls the result nonsense otherwise), and precision goes up and down.

## Expected behavior

The label shows the mean of the values of the classes, made with the chosen `pr_auc`. The curve is the mean precision of the classes at the same recall.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_precision_recall_curve.py`
- `scikitplot/api/metrics/_classification/tests/test__precision_recall_curve.py`

## Constraints and non-goals

The micro curve and the curves of the classes do not change.

## Edge cases to cover

- Two classes
- `to_plot_class_index` with one class: the average still covers all classes
- `pr_auc="pr_auc"` and `"average_precision"`

## Proposed direction

Average the values that the loop over the classes has already stored, and average the step curves over a common grid of recall.

## Verification / acceptance criteria

- A test compares the label with scikit-learn's macro value
- A test compares the drawn curve with a mean that is worked out by hand for three small classes

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
