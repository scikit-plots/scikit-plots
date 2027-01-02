---
title: "api: one score a hair above 1 moves the whole calibration curve"
status: open
kind: "bug"
area: "scikitplot/api"
decision: "Scores outside 0 to 1 in the calibration plot: stretched as today but told in a warning, or an error?"
discovered_during: "The check of #1629 by Claude-anchor-4 (2027-01-01)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: one score a hair above 1 moves the whole calibration curve

## Summary

When one score is outside 0 to 1, all scores of its column are stretched, so that the lowest is 0 and the highest is 1. A rounding such as 1.0000000000000002 is enough. Nothing is told. When all scores are equal and outside 0 to 1, the curve is one point that is not a number, so the plot is empty.

## Why it matters

The calibration plot shows whether a probability is true. Stretched scores are no probabilities any more, so the curve answers another question.

## Current evidence

Main commit `a59d6556`, Python 3.13, NumPy 2.6.0, scikit-learn 1.10.0, Matplotlib 3.11.2. Three classes, because main draws nothing for two. Run it outside the checkout, with the package installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
from sklearn.calibration import calibration_curve

import scikitplot.api as skplt

rng = np.random.default_rng(0)
p = rng.beta(2, 2, 3000) * 0.8 + 0.1
y = (rng.random(3000) < p).astype(int)
third = np.full(3000, 0.05)


def points(score):
    """Draw class 1 of three, and return its first three points."""
    table = np.column_stack([1 - score, score, third])
    labels = np.where(rows, 2, y)
    line = skplt.metrics.plot_calibration(labels, [table]).get_lines()[0]
    return line.get_xydata()[:3].round(3).tolist()


rows = np.arange(3000) < 50
for top in (1.0, np.nextafter(1, 2), 1.01):
    score = p.copy()
    score[100] = top
    print(f"highest score {float(top)!r}: {points(score)}")
print("all scores 3.0:", points(np.full(3000, 3.0)))
```

It prints the first points of the curve of class 1:

```text
highest score 1.0: [[0.162, 0.168], [0.252, 0.221], [0.352, 0.328]]
highest score 1.0000000000000002: [[0.061, 0.178], [0.152, 0.209], [0.252, 0.314]]
highest score 1.01: [[0.061, 0.176], [0.152, 0.203], [0.252, 0.32]]
all scores 3.0: [[nan, 0.492]]
```

## Root cause / current understanding

Verified. `validate_y_probas_bounds` takes `(score - lowest) / (highest - lowest)` for every column as soon as one value of the table is outside 0 to 1. Equal scores divide 0 by 0. It was made for the scores of `decision_function`.

## Expected behavior

A rounding error changes nothing. Whoever gives scores that are no probabilities is told what happens to them.

## Affected paths and ownership

- `scikitplot/api/_utils/validation.py`
- `scikitplot/api/_utils/tests/test_validation.py`

## Constraints and non-goals

`plot_roc`, `plot_precision_recall` and `scikitplot.decile.kds` use the same function. Their curves of one class depend only on the order of the scores, so they stay as they are. What their averages do was not measured.

## Edge cases to cover

- One step of rounding above 1 and below 0
- Equal scores outside 0 to 1
- The scores of `decision_function`, for two and for three classes
- float32, and a table of whole numbers

## Proposed direction

Cut a rounding off at 0 and 1. Stretch real scores as today, and say so in a warning. Equal scores outside 0 to 1 are a `ValueError`.

## Verification / acceptance criteria

- The curve with 1.0000000000000002 is that with 1.0
- No point of a curve is NaN

## Documentation impact

The docstring of `y_probas_list` in `plot_calibration`.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
