---
title: "api: all classes of one model have the same colour in the calibration plot"
status: open
kind: "bug"
area: "scikitplot/api"
decision: "With several classes and several models in one calibration plot: does the colour show the class and the kind of line the model, or the other way round?"
discovered_during: "#1629, the calibration plot for two classes (2027-01-01)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: all classes of one model have the same colour in the calibration plot

## Summary

`plot_calibration(to_plot_class_index=None)` draws one curve for each class, all in the same colour and with the same marker. The legend names them, but nobody can tell which line is which class.

## Why it matters

The plot is made to compare curves. With two or more classes of one model it cannot be read.

## Current evidence

Main commit `a59d6556`, Python 3.13, NumPy 2.6.0, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with the package installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.colors import to_hex

import scikitplot.api as skplt

rng = np.random.default_rng(0)
p = rng.dirichlet([1, 1, 1], 600)
y = (rng.random(600)[:, None] > p.cumsum(axis=1)).sum(axis=1)
ax = skplt.metrics.plot_calibration(y, [p], to_plot_class_index=None)
for line in ax.get_lines()[:-1]:
    print(line.get_label(), to_hex(line.get_color()), line.get_marker())
```

It prints:

```text
Class 0, Clf_1 #000004 s
Class 1, Clf_1 #000004 s
Class 2, Clf_1 #000004 s
```

## Root cause / current understanding

Verified. The colour is `cmap(j / number of models)`, and `j` counts only the models. The class has no part in it.

## Expected behavior

Each curve can be told from every other one, also without colours.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_calibration.py`
- `scikitplot/api/metrics/_classification/tests/test__calibration.py`

## Constraints and non-goals

One class with several models keeps its colours. The points of the curves do not change.

## Edge cases to cover

- One model with several classes, several models with one class, and several of both
- `class_index`, which draws "Not NAME" and "Class NAME"
- More curves than there are kinds of lines
- `cmap` as a name and as a colormap

## Proposed direction

The colour shows the class when there is one model, and the model when there is one class. With several of both, the kind of line shows the model.

## Verification / acceptance criteria

- A test finds no two curves with the same colour, kind of line and marker

## Documentation impact

The docstring of `cmap`.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
