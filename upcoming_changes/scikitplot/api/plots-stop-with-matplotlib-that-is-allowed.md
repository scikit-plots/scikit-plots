---
title: "api: plots stop with a TypeError on Matplotlib versions that are allowed"
status: open
decision: "Raise the lowest Matplotlib version from 3.4 to 3.7, or repair the plots for the old versions?"
kind: "compatibility"
area: "scikitplot/api"
discovered_during: "Check of PR 1496, tried again on main 481a8c7 (2026-12-26)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: plots stop with a TypeError on Matplotlib versions that are allowed

## Summary

`pyproject.toml` allows Matplotlib from 3.4 on. With 3.4 and 3.5 six plots of `scikitplot.api` stop with a `TypeError`, with 3.6 one still does. The first version that draws them all is 3.7.

## Why it matters

The installer accepts the old version, and then `plot_roc`, the first plot of most users, does not work. The message names an option that the user did not give.

## Current evidence

Main commit `481a8c7`: the Python files of main, laid over the installed release 0.4.0.post11 (its compiled parts), with Python 3.9 and scikit-learn 1.0.2.

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
model = RandomForestClassifier(random_state=0).fit(X, y)
p, pca = model.predict_proba(X), PCA().fit(X)
print("Matplotlib", matplotlib.__version__)
for name, plot in {
    "plot_roc": lambda: skplt.metrics.plot_roc(y, p),
    "plot_precision_recall": lambda: skplt.metrics.plot_precision_recall(y, p),
    "plot_calibration": lambda: skplt.metrics.plot_calibration(y, [p]),
    "plot_pca_component_variance": lambda: (
        skplt.decomposition.plot_pca_component_variance(pca)
    ),
    "plot_pca_2d_projection": lambda: skplt.decomposition.plot_pca_2d_projection(
        pca, X, y
    ),
    "plot_feature_importances": lambda: skplt.estimators.plot_feature_importances(
        model
    ),
}.items():
    try:
        plot()
        print("drawn", name)
    except TypeError as error:
        print("stops", name, "|", error)
```

With Matplotlib 3.4.3 it prints the text below. With 3.5.3 the six lines are the same.

```text
Matplotlib 3.4.3
stops plot_roc | __init__() got an unexpected keyword argument 'alignment'
stops plot_precision_recall | __init__() got an unexpected keyword argument 'alignment'
stops plot_calibration | __init__() got an unexpected keyword argument 'alignment'
stops plot_pca_component_variance | __init__() got an unexpected keyword argument 'alignment'
stops plot_pca_2d_projection | __init__() got an unexpected keyword argument 'alignment'
stops plot_feature_importances | unsupported operand type(s) for %: 'function' and 'float'
```

| Matplotlib | Plots that stop, of these six |
|---|---|
| 3.4.3 | 6 |
| 3.5.3 | 6 |
| 3.6.3 | 1, `plot_feature_importances` |
| 3.7.5 | 0 |
| 3.11.2 (Python 3.12, scikit-learn 1.10.0) | 0 |

## Root cause / current understanding

Verified. `legend(alignment=...)` is new in Matplotlib 3.6, and a function as `fmt` of `bar_label` is new in 3.7. The plots use both, the declared floor was not raised, and no check runs with the oldest version that is allowed.

## Expected behavior

Every version that is allowed draws the plots.

## Affected paths and ownership

- `pyproject.toml`
- `requirements/default.txt`
- `docker/env_uv/` (the same line in its `pyproject.toml` files)

If the old versions stay allowed, the plots change in place of these: `_projection.py`, `_components.py`, `_residuals.py`, `_precision_recall_curve.py`, `_calibration.py`, `_roc_curve.py` and `_feature_importances.py` under `scikitplot/api/`.

## Constraints and non-goals

- Python 3.8 stays supported. Matplotlib 3.7.5 is the last version for it, so a floor of 3.7 shuts out no Python version.
- The exception for 3.6.1 falls away when the floor is above it.
- The floor of scikit-learn is a note of its own (`scikit-learn-floor-and-prerelease.md`).

## Edge cases to cover

- `scikitplot.seaborn` cannot be imported before Matplotlib 3.8, for another reason (`import-needs-matplotlib-3-8.md`). Without that reason `aucplot` and `decileplot` were drawn with 3.4.3, and so were `kds.report` and `kds.plot_lift`
- Files that are made from `pyproject.toml`, such as the lists for conda, name the same floor

## Proposed direction

Raise the floor to 3.7. It is one line in each file, and Matplotlib 3.7 is from February 2023.

## Verification / acceptance criteria

- The script draws all six plots with the oldest version that is allowed
- A check fails when the files name different floors

## Documentation impact

The page about the installation, if it names the versions.

## Release-note promotion

Required, one bullet, when the change lands.
