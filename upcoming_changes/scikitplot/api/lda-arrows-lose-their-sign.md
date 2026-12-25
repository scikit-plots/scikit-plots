---
title: "api: the arrows of the LDA plot lose their sign and point the wrong way"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the arrows of the LDA plot lose their sign and point the wrong way

## Summary

With `biplot=True`, `plot_pca_2d_projection` shows every feature of an LDA model with an arrow to the upper right, also when its weight is negative.

## Why it matters

An arrow says in which direction the rows move when the feature grows. Here petal length pushes to the left and its arrow points to the right.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import scikitplot.api as skplt

iris = load_iris()
lda = LinearDiscriminantAnalysis().fit(iris.data, iris.target)
ax = skplt.decomposition.plot_pca_2d_projection(
    lda, iris.data, iris.target, biplot=True, feature_labels=iris.feature_names
)
names = {text.get_text(): text.get_position() for text in ax.texts if text.get_text()}
for name, weights in zip(iris.feature_names, lda.scalings_):
    print(
        f"{name:18} weights {weights.round(2).tolist()}  arrow {[round(float(v), 2) for v in names[name]]}"
    )
```

It prints:

```text
sepal length (cm)  weights [0.84, -0.02]  arrow [8.76, 1.8]
sepal width (cm)   weights [1.55, -2.19]  arrow [10.45, 0.43]
petal length (cm)  weights [-2.22, 0.94]  arrow [1.52, 2.42]
petal width (cm)   weights [-2.84, -2.87]  arrow [0.07, 0.0]
```

Each arrow must have the signs of its two weights. None of the four has them.

## Root cause / current understanding

Verified. For LDA the weights are pressed into 0 to 1 first: `(components - min) / (max - min)`. The smallest weight becomes 0 and all others become positive. For PCA this step does not exist, and its arrows are right.

## Expected behavior

The arrow has the direction of the weights. Only its length is scaled.

## Affected paths and ownership

- `scikitplot/api/decomposition/_projection.py`
- `scikitplot/api/decomposition/tests/test__projection.py`

## Constraints and non-goals

PCA does not change. The wrong index of the arrows is a note of its own (`biplot-arrows-only-fit-the-first-two-components.md`) and changes the same lines.

## Edge cases to cover

- All weights negative
- A weight of 0
- Two classes: one component

## Proposed direction

Divide by the largest absolute weight, which keeps the sign.

## Verification / acceptance criteria

- A test compares the signs of the arrows with the signs of `scalings_`

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
