---
title: "api: the PCA variance plot names one component too few"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the PCA variance plot names one component too few

## Summary

`plot_pca_component_variance` marks the last number of components that does *not* reach the target. The docstring promises the smallest number that does.

## Why it matters

People read the number of components to keep from this plot. Whoever follows it keeps less variance than they asked for.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

import scikitplot.api as skplt

pca = PCA(random_state=0).fit(load_iris(return_X_y=True)[0])
print("together:", pca.explained_variance_ratio_.cumsum().round(3).tolist())
for target in (0.75, 0.95, 0.99):
    ax = skplt.decomposition.plot_pca_component_variance(
        pca, target_explained_variance=target
    )
    print(
        target,
        [
            line.get_label().splitlines()[0]
            for line in ax.get_lines()
            if "first" in line.get_label()
        ],
    )
```

It prints:

```text
together: [0.925, 0.978, 0.995, 1.0]
0.75 ['0.00 for first 0 components']
0.95 ['0.92 for first 1 components']
0.99 ['0.98 for first 2 components']
```

0.75 needs 1 component, 0.95 needs 2 and 0.99 needs 3. With the default target of 0.75 the plot answers 0 components.

## Root cause / current understanding

Verified. A 0 is put in front of the ratios, so position k already stands for k components. `np.searchsorted(...) - 1` then takes one away again. Without `- 1` the numbers were right in a trial. The old function in `scikitplot/api/plotters.py` has no `- 1` and is right.

## Expected behavior

The smallest number of components whose sum is at least the target.

## Affected paths and ownership

- `scikitplot/api/decomposition/_components.py`
- `scikitplot/api/decomposition/tests/test__components.py`

## Constraints and non-goals

The bars and the steps do not change.

## Edge cases to cover

- A target that is met exactly
- Target 1.0, where the sum can be 0.9999999999999999
- A target that the kept components do not reach: say so, and mark nothing
- LDA, which uses the same function

## Proposed direction

Remove `- 1` and treat "not reached" as a case of its own.

## Verification / acceptance criteria

- A test reads the label and the place of the mark for targets below, at and above each sum

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
