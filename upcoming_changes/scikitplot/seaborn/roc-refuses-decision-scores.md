---
title: "seaborn: aucplot draws nothing for scores outside 0 to 1"
status: open
kind: "bug"
area: "scikitplot/seaborn"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.seaborn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# seaborn: aucplot draws nothing for scores outside 0 to 1

## Summary

`aucplot` skips the data when a score is below 0 or above 1. The plot stays empty and there is only a warning. ROC and precision-recall need the order of the scores, not probabilities.

## Why it matters

Support vector machines, boosting margins and ranking models give such scores. `scikitplot.api.plot_roc` accepts them, and so does scikit-learn.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import warnings

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

import scikitplot.seaborn as sp

X, y = make_classification(300, random_state=0)
score = LinearSVC(random_state=0).fit(X, y).decision_function(X)
data = pd.DataFrame({"y": y, "score": score})
for kind in ("roc", "pr"):
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        ax = sp.aucplot(
            data, x="y", y="score", kind=kind, ax=matplotlib.pyplot.figure().gca()
        )
    print(
        kind,
        "| curves:",
        len(ax.get_lines()),
        "| warning:",
        [str(w.message) for w in told if "subset" in str(w.message)],
    )
print("scikit-learn: ROC AUC", round(roc_auc_score(y, score), 4))
```

It prints:

```text
roc | curves: 0 | warning: ['Skipping subset {} due to data error: y must be within [0, 1] when allow_probs=True.']
pr | curves: 0 | warning: ['Skipping subset {} due to data error: y must be within [0, 1] when allow_probs=True.']
scikit-learn: ROC AUC 0.9802
```

The warning names `allow_probs`, an option that `aucplot` does not have.

## Root cause / current understanding

Verified. `aucplot` uses the check of `evalplot`, which turns scores into yes or no at a threshold and therefore needs 0 to 1.

## Expected behavior

Any finite score is accepted for both curves.

## Affected paths and ownership

- `scikitplot/seaborn/_auc.py`
- `scikitplot/seaborn/tests/test__auc.py`

## Constraints and non-goals

`evalplot` keeps its check, because it needs a threshold. NaN and infinite scores are still refused.

## Edge cases to cover

- Scores that are all negative
- Groups (`hue`) with different ranges
- A single value for all rows
- `y` holds labels and not scores by mistake

## Proposed direction

Check in `aucplot` only that the scores are finite numbers and that the labels have two classes.

## Verification / acceptance criteria

- A test compares the area for scores of a decision function with scikit-learn, for both kinds

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.seaborn` / `fix`, one bullet, when the change lands.
