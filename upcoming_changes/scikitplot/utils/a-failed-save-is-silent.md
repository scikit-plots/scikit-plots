---
title: "utils: a plot that could not be saved is not told"
status: open
kind: "reliability"
area: "scikitplot/utils"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.utils"
towncrier_type: "fix"
towncrier_fragment: ""
---

# utils: a plot that could not be saved is not told

## Summary

When the folder for the file cannot be made, `save_fig=True` saves nothing and says nothing. No error, no warning, no log line.

## Why it matters

A long run ends well and the pictures are missing. On a full or read-only disk this is the normal case.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import contextlib
import io
import logging
import os
import warnings

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = make_classification(300, random_state=0)
p = LogisticRegression().fit(X, y).predict_proba(X)
with open("result_images", "w") as file:
    file.write("a file stands where the folder should be")
out, log = io.StringIO(), io.StringIO()
logging.getLogger("scikitplot").addHandler(logging.StreamHandler(log))
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(
    out
), warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    skplt.metrics.plot_roc(y, p, save_fig=True, save_fig_filename="roc.png")
print("folder made:", os.path.isdir("result_images"))
print(
    "printed or logged:",
    [
        line
        for line in (out.getvalue() + log.getvalue()).splitlines()
        if "sav" in line.lower()
    ],
)
print(
    "warned:",
    [
        str(w.message)
        for w in told
        if "sav" in str(w.message).lower() or "result_images" in str(w.message)
    ],
)
```

It prints:

```text
folder made: False
printed or logged: []
warned: []
```

An error in `savefig` itself is printed, but the call still ends as if all was well.

## Root cause / current understanding

Verified. `save_plot_decorator` ends with `except Exception: pass` around the making of the path, the saving and the showing.

## Expected behavior

An asked-for file that was not written raises the error, or warns with the path and the reason.

## Affected paths and ownership

- `scikitplot/utils/_matplotlib.py`
- `scikitplot/utils/tests/test__matplotlib.py`

## Constraints and non-goals

The plot itself is still returned when only the saving failed. A window that cannot be shown stays quiet.

## Edge cases to cover

- A folder without the right to write
- A type that cannot be written
- `show_fig=True` without a display

## Proposed direction

Keep the three steps apart. Let the error of the saving through, or turn it into a warning. Use the logger, not `print`.

## Verification / acceptance criteria

- A test with a file in place of the folder expects the message

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.utils` / `fix`, one bullet, when the change lands.
