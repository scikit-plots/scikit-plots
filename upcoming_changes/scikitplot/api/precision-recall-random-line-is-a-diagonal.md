---
title: "api, seaborn: the random line of the precision-recall plots is a falling diagonal"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api, seaborn: the random line of the precision-recall plots is a falling diagonal

## Summary

`plot_precision_recall` and `seaborn.aucplot(kind="pr")` draw a grey line from the upper left to the lower right corner as the line of a model without skill. No such model gives that line. The right one is flat. `aucplot(baseline=True)` changes nothing.

## Why it matters

A curve below the diagonal looks worse than chance, although it can be far better. For a class with 10% of the rows, chance is a flat line at 0.10.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt
import scikitplot.seaborn as sp

X, y = make_classification(1000, weights=[0.9, 0.1], random_state=0)
p = LogisticRegression().fit(X, y).predict_proba(X)
data = pd.DataFrame({"y": y, "score": p[:, 1]})


def straight_lines(ax):
    pairs = [(line.get_xdata(), line.get_ydata()) for line in ax.get_lines()]
    return [
        [(float(a), round(float(b), 2)) for a, b in zip(x, h)]
        for x, h in pairs
        if len(x) == 2
    ]


print(
    "plot_precision_recall:",
    straight_lines(
        skplt.metrics.plot_precision_recall(
            y, p, plot_chance_level=False, ap_score=False
        )
    ),
)
for baseline in (False, True):
    ax = sp.aucplot(
        data,
        x="y",
        y="score",
        kind="pr",
        baseline=baseline,
        ax=matplotlib.pyplot.figure().gca(),
    )
    print(f"aucplot, baseline={baseline}:", straight_lines(ax))
print("right: flat at", y.mean().round(2))
```

It prints:

```text
plot_precision_recall: [[(0.0, 1.0), (1.0, 0.0)]]
aucplot, baseline=False: [[(0.0, 1.0), (1.0, 0.0)]]
aucplot, baseline=True: [[(0.0, 1.0), (1.0, 0.0)]]
right: flat at 0.1
```

Each pair is a point (recall, precision) of the grey line.

## Root cause / current understanding

Verified. The diagonal of the ROC plot was copied and turned: `ax.plot([0, 1], [1, 0])` in both files. In `_auc.py` the right line is there and commented out, and `baseline` is taken and never used.

## Expected behavior

A flat line at the share of positives, or no line.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_precision_recall_curve.py`
- `scikitplot/seaborn/_auc.py`
- `scikitplot/api/metrics/_classification/tests/test__precision_recall_curve.py`
- `scikitplot/seaborn/tests/test__auc.py`

## Constraints and non-goals

The diagonal of the ROC plots is right and stays. The value of the chance level in `plot_precision_recall` has another cause (`precision-recall-chance-level-is-wrong.md`).

## Edge cases to cover

- Weights in `aucplot`: the weighted share
- Groups (`hue`): each group has its own share
- `baseline=False` in `aucplot`: no line

## Proposed direction

Remove the diagonal in both places. In `aucplot` draw the flat line when `baseline` is set.

## Verification / acceptance criteria

- A test finds no line from (0, 1) to (1, 0), and with `baseline=True` a flat line at the share of positives

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
