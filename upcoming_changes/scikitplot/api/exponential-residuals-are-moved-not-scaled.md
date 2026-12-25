---
title: "api: the exponential check of residuals moves the distribution in place of scaling it"
status: open
kind: "bug"
area: "scikitplot/api"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the exponential check of residuals moves the distribution in place of scaling it

## Summary

`plot_residuals_distribution(dist_type="exponential")` compares the residuals with an exponential distribution that begins at their mean and has scale 1. The title says that it was fitted.

## Why it matters

The Q-Q plot answers whether residuals follow the fitted distribution. Its x axis is wrong here, so the answer cannot be read, also when the residuals are exactly exponential.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import contextlib
import io

import numpy as np
from scipy import stats

import scikitplot.api as skplt

residuals = np.random.default_rng(0).exponential(5, 2000)
with contextlib.redirect_stdout(io.StringIO()):
    figure = skplt.metrics.plot_residuals_distribution(
        residuals, np.zeros(2000), dist_type="exponential"
    )
for panel, scale in ((1, residuals.mean()), (2, 1)):
    x = figure.axes[panel].get_lines()[0].get_xdata()
    right = stats.probplot(residuals, dist=stats.expon, sparams=(0, scale), fit=False)[
        0
    ]
    print(
        figure.axes[panel].get_title().splitlines()[0],
        "| drawn from",
        x[0].round(2),
        "to",
        x[-1].round(2),
        "| right from",
        right[0].round(2),
        "to",
        right[-1].round(2),
    )
```

It prints:

```text
Q-Q Plot: Fitted Exponential | drawn from 5.06 to 13.03 | right from 0.0 to 40.32
Q-Q Plot: Standard Exponential | drawn from 1.0 to 8.97 | right from 0.0 to 7.97
```

`scipy.stats.expon` with `loc=0` and the mean as `scale` gives the right values.

## Root cause / current understanding

Verified. `sparams=(scale,)` is passed on as `expon.ppf(q, scale)`. The first parameter of `expon` is `loc`, not `scale`. The panel "Standard Exponential" has the same mistake with `sparams=(1,)`.

## Expected behavior

`sparams=(0, scale)` for the fitted panel and `(0, 1)` for the standard one.

## Affected paths and ownership

- `scikitplot/api/metrics/_regression/_residuals.py`
- `scikitplot/api/metrics/_regression/tests/test__residuals.py`

## Constraints and non-goals

The other distributions do not change. Empty panels for poisson and tweedie have another cause (`poisson-and-tweedie-residuals-are-empty.md`).

## Edge cases to cover

- Residuals with a negative mean: an exponential distribution cannot be fitted, say so
- The title calls the scale lambda, but lambda is one divided by the scale

## Proposed direction

Name both parameters, as the gamma and the lognormal panel do.

## Verification / acceptance criteria

- A test compares the x values of both panels with `scipy.stats.expon`

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
