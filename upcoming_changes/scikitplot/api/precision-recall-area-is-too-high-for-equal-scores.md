---
title: "api: the area of the precision-recall plot is too high when many rows have the same score"
status: open
kind: "bug"
area: "scikitplot/api"
decision: "Which area does plot_precision_recall show without an option: the average precision, as scikit-learn and aucplot, or the trapezoids as today?"
discovered_during: "The check of #1618 by Claude-anchor-4 (2027-01-01)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the area of the precision-recall plot is too high when many rows have the same score

## Summary

`plot_precision_recall` shows the area of `pr_auc="pr_auc"` when nothing else is asked for. For a model that gives every row the same score it says 0.55, and the average precision of scikit-learn is 0.10. `seaborn.aucplot(kind="pr")` says 0.1 for the same data.

## Why it matters

A model with few different scores, such as a small decision tree, looks better than it is. The legend shows the chance level beside the area, so that a model without skill seems to have some.

## Current evidence

Branch of #1618, Python 3.13, NumPy 2.6.0, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with the package installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
from sklearn.metrics import average_precision_score

import scikitplot.api as skplt

y = np.repeat([0, 1], [900, 100])
rng = np.random.default_rng(0)
models = {
    "one score for all rows": np.full(1000, 0.5),
    "three scores, by chance": rng.integers(1, 4, 1000) / 4,
    "no equal scores, by chance": rng.random(1000),
}
for name, score in models.items():
    ax = skplt.metrics.plot_precision_recall(y, np.c_[1 - score, score])
    print(name, "|", ax.get_lines()[1].get_label())
    print("    scikit-learn:", round(float(average_precision_score(y, score)), 4))
```

It prints:

```text
one score for all rows | Class 1 (area = 0.5500, chance = 0.1000)
    scikit-learn: 0.1
three scores, by chance | Class 1 (area = 0.2202, chance = 0.1000)
    scikit-learn: 0.0963
no equal scores, by chance | Class 1 (area = 0.1266, chance = 0.1000)
    scikit-learn: 0.1317
```

With `pr_auc="average_precision"` the first one has an area of 0.1000.

## Root cause / current understanding

Verified. `pr_auc_score` takes `auc(recall, precision)`, which joins the points with slanted lines. The last point of scikit-learn is always (0, 1), so with one score the area is (1 + share) / 2. The curve is drawn in steps, so the number is not even the area of what one sees.

## Expected behavior

Without an option, a model without skill has an area at its chance level.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_precision_recall_curve.py`
- `scikitplot/api/metrics/_classification/tests/test__precision_recall_curve.py`

## Constraints and non-goals

The curves stay as they are. The value of the macro average has another cause (`macro-average-shows-the-micro-value.md`), in the same file.

## Edge cases to cover

- One score for all rows, two scores, and no equal scores
- `pr_auc="pr_auc"`, when somebody asks for it
- The title of the legend, which names the kind of area

## Proposed direction

Make `pr_auc="average_precision"` the default. The red line `Avg. precision` then has the same value as the micro average.

## Verification / acceptance criteria

- A test compares the area in the legend with `average_precision_score` for scores with many ties

## Documentation impact

The docstring of `pr_auc` and of `plot_chance_level`.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
