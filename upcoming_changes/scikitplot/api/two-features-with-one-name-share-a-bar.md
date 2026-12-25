---
title: "api: two features with the same name share one bar"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: two features with the same name share one bar

## Summary

`plot_feature_importances` draws features with the same name at the same place, one over the other. The marks of the axis and the legend still count all of them.

## Why it matters

Names repeat after joins and after pipelines that build features. The smaller bar cannot be seen, and the plot looks complete.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np

import scikitplot.api as skplt


class Model:
    feature_importances_ = np.array([0.5, 0.3, 0.2])


ax = skplt.estimators.plot_feature_importances(
    Model(), feature_names=["age", "age", "height"]
)[0]
print(
    "features: 3 | places with a bar:",
    len({round(float(bar.get_x()), 3) for bar in ax.patches}),
)
print(
    "bars:",
    [
        (
            round(float(bar.get_x() + bar.get_width() / 2), 1),
            round(float(bar.get_height()), 1),
        )
        for bar in ax.patches
    ],
)
```

It prints:

```text
features: 3 | places with a bar: 2
bars: [(0.0, 0.5), (0.0, 0.3), (1.0, 0.2)]
```

Each pair is the place and the height of a bar. The first two stand at place 0.

## Root cause / current understanding

Verified. Each bar is drawn with `ax.bar(x=str(col), ...)`. Matplotlib gives equal words one place. The position of the feature is known in the loop (`idx`) and not used.

## Expected behavior

One place for each feature, with its name below, also when a name comes twice.

## Affected paths and ownership

- `scikitplot/api/estimators/_classifier/_feature_importances.py`
- `scikitplot/api/estimators/_classifier/tests/test__feature_importances.py`

## Constraints and non-goals

The order, the colours and the returned names do not change.

## Edge cases to cover

- Both directions (`orientation`)
- Names that are numbers: 1 and "1"
- Fewer or more names than features: today a bare `IndexError`, or nothing at all

## Proposed direction

Draw at `idx` and set the names as labels of the marks. Compare the number of names with the number of features first.

## Verification / acceptance criteria

- A test with repeated names counts the places and reads the labels, for both directions

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
