---
title: "api: the poisson and tweedie checks of residuals are empty without a word"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the poisson and tweedie checks of residuals are empty without a word

## Summary

`plot_residuals_distribution` with `dist_type="poisson"` or `"tweedie"` shows empty Q-Q panels when the mean of the residuals is not above 0. That is the case for about half of all models.

## Why it matters

The reader sees an empty panel under a title such as "Fitted Poisson" and gets no reason.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import contextlib
import io

import numpy as np

import scikitplot.api as skplt

rng = np.random.default_rng(0)
y = rng.normal(10, 1, 300)
for name, shift in (("a little too high", 0.2), ("a little too low", -0.2)):
    predicted = y + shift + rng.normal(0, 1, 300)
    for kind in ("poisson", "tweedie", "normal"):
        with contextlib.redirect_stdout(io.StringIO()):
            figure = skplt.metrics.plot_residuals_distribution(
                y, predicted, dist_type=kind
            )
        x = np.asarray(figure.axes[1].get_lines()[0].get_xdata(), dtype=float)
        print(
            f"model {name}, {kind}: {int(np.isfinite(x).sum())} of {len(x)} points can be drawn"
        )
```

It prints:

```text
model a little too high, poisson: 0 of 300 points can be drawn
model a little too high, tweedie: 0 of 300 points can be drawn
model a little too high, normal: 300 of 300 points can be drawn
model a little too low, poisson: 300 of 300 points can be drawn
model a little too low, tweedie: 300 of 300 points can be drawn
model a little too low, normal: 300 of 300 points can be drawn
```

The residuals are `y - predicted`. A good model has a mean near 0, on either side.

## Root cause / current understanding

Verified. Both panels take the mean of the residuals as the mean of a Poisson or Tweedie distribution. These describe values from 0 up and need a mean above 0. With a negative one SciPy returns only NaN, and Matplotlib draws nothing. The gamma and lognormal panels move the residuals above 0 first; these two do not.

## Expected behavior

Either points that can be read, or a clear error that says why this distribution does not fit residuals.

## Affected paths and ownership

- `scikitplot/api/metrics/_regression/_residuals.py`
- `scikitplot/api/metrics/_regression/tests/test__residuals.py`

## Constraints and non-goals

Do not move the residuals in silence: a moved Poisson variable is no longer one.

## Edge cases to cover

- A mean of exactly 0
- Residuals that are whole numbers and residuals that are not
- `var_power` 0, 1 and 2

## Proposed direction

Smallest honest repair: a `ValueError` with the mean and the reason. Counts are better checked with the values and predictions themselves (for example randomised quantile residuals), which would be a new ability with a note of its own.

## Verification / acceptance criteria

- A test with a negative mean expects the clear error
- A test with a positive mean finds no NaN

## Documentation impact

The docstring names what each distribution needs.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
