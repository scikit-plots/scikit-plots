---
title: "seaborn: with groups, the legend shows only the last one"
status: open
kind: "bug"
area: "scikitplot/seaborn"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.seaborn"
towncrier_type: "fix"
towncrier_fragment: ""
---

# seaborn: with groups, the legend shows only the last one

## Summary

`aucplot` and `decileplot` with `hue` draw a curve for each group, but the legend lists only the last group. In `decileplot` it does not even name it.

## Why it matters

The groups are drawn to be compared. Nobody can tell which curve is which, and only one area can be read.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

import scikitplot.seaborn as sp

rng = np.random.default_rng(0)
score = rng.random(600)
data = pd.DataFrame(
    {
        "y": (rng.random(600) < score).astype(int),
        "score": score,
        "city": np.repeat(["Ankara", "Berlin", "Cairo"], 200),
    }
)
for plot, kind in (
    (sp.aucplot, "roc"),
    (sp.aucplot, "pr"),
    (sp.decileplot, "cumulative_lift"),
    (sp.decileplot, "cumulative_gain"),
):
    ax = plot(
        data,
        x="y",
        y="score",
        kind=kind,
        hue="city",
        ax=matplotlib.pyplot.figure().gca(),
    )
    texts = [text.get_text() for text in ax.get_legend().get_texts()]
    print(
        plot.__name__,
        kind,
        "| lines:",
        len(ax.get_lines()),
        "| entries:",
        len(texts),
        "| cities named:",
        [c for c in ("Ankara", "Berlin", "Cairo") if any(c in t for t in texts)],
    )
```

It prints:

```text
aucplot roc | lines: 6 | entries: 1 | cities named: ['Cairo']
aucplot pr | lines: 6 | entries: 1 | cities named: ['Cairo']
decileplot cumulative_lift | lines: 9 | entries: 4 | cities named: []
decileplot cumulative_gain | lines: 9 | entries: 4 | cities named: []
```

Three cities are in the data and all three are drawn.

## Root cause / current understanding

Verified. Each group calls `ax.legend(handles, labels)` with its own lines only, and the second call replaces the first. `decileplot` also does not pass the name of the group to the functions that draw.

## Expected behavior

One legend with one entry for each group, named, and one entry for each line of comparison.

## Affected paths and ownership

- `scikitplot/seaborn/_auc.py`
- `scikitplot/seaborn/_decile.py`
- `scikitplot/seaborn/tests/test__auc.py`
- `scikitplot/seaborn/tests/test__decile.py`

## Constraints and non-goals

Without `hue` the legend stays as it is.

## Edge cases to cover

- One group is left out because it has one class only
- `legend=False`
- `hue_order` and numbers as groups
- The panels of `kind="report"`

## Proposed direction

Collect the entries of all groups and make the legend once, after the loop.

## Verification / acceptance criteria

- A test reads the legend of both functions for three groups

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.seaborn` / `fix`, one bullet, when the change lands.
