---
title: "api: the macro average of the ROC plot is too high, most of all with few rows"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "Work on the confidence band of plot_roc, on main b4e36005 (2026-12-27)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the macro average of the ROC plot is too high, most of all with few rows

## Summary

With `plot_macro=True`, `plot_roc` shows a macro-average area that is larger than the mean of the areas of the classes. The macro curve is too high in the same places.

## Why it matters

Macro is asked for when small classes count as much as large ones, and that is where rows are few. The plot then makes a model look better than it is. The error always goes in the same direction.

## Current evidence

Main commit `b4e36005`, Python 3.13.18, scikit-learn 1.9.1, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
from sklearn.metrics import roc_auc_score

import scikitplot.api as skplt

y = np.array([0, 0, 1, 1, 2, 2])
p = np.array([[6, 1, 3], [3, 5, 2], [2, 6, 2], [4, 3, 3], [1, 2, 7], [5, 4, 1]]) / 10
ax = skplt.metrics.plot_roc(y, p, plot_macro=True)
print([i.get_label() for i in ax.get_lines() if "macro" in i.get_label()])
print("classes:", [float(roc_auc_score(y == k, p[:, k])) for k in range(3)])
print("right macro: %.4f" % roc_auc_score(y, p, multi_class="ovr", average="macro"))
```

It prints:

```text
['macro-average (area = 0.7917)']
classes: [0.75, 0.75, 0.5]
right macro: 0.6667
```

50 random test sets of each size, with three classes of the same size:

| Rows | Too high by, on average | Smallest and largest error |
|---|---|---|
| 30 | 0.0205 | 0.0133 to 0.0300 |
| 100 | 0.0060 | 0.0046 to 0.0076 |
| 300 | 0.0028 | 0.0025 to 0.0032 |
| 3,000 | 0.0003 | 0.0003 to 0.0003 |

The right values are `roc_auc_score(..., multi_class="ovr", average="macro")` from scikit-learn.

## Root cause / current understanding

Verified. A ROC curve goes straight up where a row of the class comes, so it has two heights at that place on the x axis: one before the step and one after it. `np.interp(all_fpr, fpr_dict[i], tpr_dict[i])` returns only the upper one. `auc(all_fpr, mean_tpr)` then joins the upper heights with straight lines, so each step turns into a slope that begins one place too early. The area under these slopes is the error. It is smaller with more rows because the places are closer together.

## Expected behavior

The label shows the mean of the areas of all classes. The macro curve is the mean of the class curves at each place, and its steps stay steps. The area under the drawn curve is the number in the label.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_roc_curve.py`: `plot_roc`, and the same lines in the older `plot_roc_curve`
- `scikitplot/api/metrics/_classification/tests/test__roc_curve.py`
- `scikitplot/api/plotters.py` has a third copy of these lines (see `upcoming_changes/scikitplot/api/two-functions-per-plot.md`)

## Constraints and non-goals

The curves of the classes and the micro curve do not change. The macro average of the precision-recall plot has another cause and its own note, `upcoming_changes/scikitplot/api/macro-average-shows-the-micro-value.md`.

## Edge cases to cover

- Two classes
- `to_plot_class_index` with one class: the average still covers all classes
- Equal scores: the curve of a class is slanted there and has no step
- A class without a row has no curve, so there is no macro average

## Proposed direction

Take both heights at each place: `np.interp` from the left and from the right (the second one on the reversed curve), average each of them over the classes, and draw both at the same x. Tried on 300 random test sets, half of them with equal scores: the area is the mean of the class areas to 1e-15.

## Verification / acceptance criteria

- A test compares the label with scikit-learn's macro value for few rows, with and without equal scores
- A test compares the drawn curve with a mean that is worked out by hand for three small classes
- The area under the drawn line is the number in the label

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
