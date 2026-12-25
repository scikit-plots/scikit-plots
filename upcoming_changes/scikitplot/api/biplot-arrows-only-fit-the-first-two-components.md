---
title: "api: the arrows of the PCA biplot are only right for the first two components"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the arrows of the PCA biplot are only right for the first two components

## Summary

`plot_pca_2d_projection(biplot=True)` stops with an `IndexError` for `dimensions=[0, 2]`. For `[1, 0]` it draws the arrows across the wrong axes, away from their names.

## Why it matters

`dimensions` is a public option for exactly this. With `[1, 0]` nothing warns the reader that arrow and name do not belong together.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
pca = PCA(random_state=0).fit(X)
for dimensions in ([0, 1], [1, 0], [0, 2]):
    try:
        ax = skplt.decomposition.plot_pca_2d_projection(
            pca, X, y, biplot=True, dimensions=dimensions
        )
    except IndexError as error:
        print(dimensions, "IndexError:", error)
        continue
    arrow, name = ax.texts[0], ax.texts[1]
    print(
        dimensions,
        "arrow ends at",
        [round(float(v), 2) for v in arrow.xy],
        "its name stands at",
        [round(float(v) / 1.05, 2) for v in name.get_position()],
    )
```

It prints:

```text
[0, 1] arrow ends at [1.37, 0.9] its name stands at [1.37, 0.9]
[1, 0] arrow ends at [1.37, 0.9] its name stands at [0.9, 1.37]
[0, 2] IndexError: index 2 is out of bounds for axis 1 with size 2
```

The name is written at 1.05 times the end of the arrow, so after the division both must be equal.

## Root cause / current understanding

Verified. `vectors = np.transpose(components[dimensions, :])` has already picked the two components. The arrow then picks again with `vectors_scaled[i, dimensions[0]]`. The name uses columns 0 and 1, which is right.

## Expected behavior

The arrow ends at its name for every pair of components.

## Affected paths and ownership

- `scikitplot/api/decomposition/_projection.py`
- `scikitplot/api/decomposition/tests/test__projection.py`

## Constraints and non-goals

The first two components in their usual order give the same picture as before.

## Edge cases to cover

- `[1, 0]`, `[0, 2]`, `[2, 1]`
- LDA with three and with two classes (one component only)
- `feature_labels` given

## Proposed direction

Use columns 0 and 1 for the arrow as well.

## Verification / acceptance criteria

- A test compares arrow, name and `components_` for three pairs of components

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
