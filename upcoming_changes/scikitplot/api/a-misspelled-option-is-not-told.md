---
title: "api: a misspelled option of a plot is taken without a word"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: a misspelled option of a plot is taken without a word

## Summary

Twelve plot functions of `scikitplot.api` accept any keyword and ignore the ones they do not know.

## Why it matters

`plot_roc(..., clas_index=1)` draws the plot for all classes, and the user believes that the option worked. The result is a wrong conclusion, not an error.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import contextlib
import io
import warnings

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=500).fit(X, y)
p, pca = model.predict_proba(X), PCA().fit(X)
calls = {
    "plot_calibration": (y, [p]),
    "plot_classifier_eval": (y, y),
    "plot_confusion_matrix": (y, y),
    "plot_elbow": (KMeans(random_state=0), X),
    "plot_feature_importances": (model,),
    "plot_learning_curve": (model, X, y),
    "plot_pca_2d_projection": (pca, X, y),
    "plot_pca_component_variance": (pca,),
    "plot_precision_recall": (y, p),
    "plot_residuals_distribution": (X[:, 0], X[:, 1]),
    "plot_roc": (y, p),
    "plot_silhouette": (X, y),
}
silent = []
for name, data in calls.items():
    with warnings.catch_warnings(record=True) as told, contextlib.redirect_stdout(
        io.StringIO()
    ):
        warnings.simplefilter("always")
        getattr(skplt, name)(*data, no_such_option=1)
    if not any("no_such_option" in str(warning.message) for warning in told):
        silent.append(name)
print(len(silent), "of", len(calls), "say nothing")
```

It prints:

```text
12 of 12 say nothing
```

`kds.decile_table` already warns: "decile_table ignores ['...']: it has no such option". The plots of `scikitplot.seaborn` raise an error.

## Root cause / current understanding

Verified. Each function ends with `**kwargs`, because the decorators for the figure and for saving pass their options through it (`fig`, `ax`, `figsize`, `save_fig`, ...). Nobody compares what is left with the names that are known.

## Expected behavior

An unknown keyword is told, with the names that are close to it.

## Affected paths and ownership

- `scikitplot/api/_utils/validation.py`
- `scikitplot/api/_utils/tests/test_validation.py`

## Constraints and non-goals

The options of the decorators stay as they are, also those that `get_path` reads (`file_path`, `subfolder`, `ext`, `overwrite`, `add_timestamp`, `verbose`).

## Edge cases to cover

- `plot_calibration` documents `multi_class` and does not have it
- Functions of `scikitplot.decile` that use the same decorator
- Options that Matplotlib gets through a dictionary, such as `text_kws`

## Proposed direction

One check in `validate_plotting_kwargs_decorator`, which knows the signature of the function. A warning first, as in `decile_table`; an error can follow in a later release.

## Verification / acceptance criteria

- A test passes one unknown keyword to every public plot and expects the message
- A test passes every documented option and expects none

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
