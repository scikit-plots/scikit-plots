---
title: "utils: a plot is not saved where and as what the user asks"
status: open
kind: "bug"
area: "scikitplot/utils"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.utils"
towncrier_type: "fix"
towncrier_fragment: ""
---

# utils: a plot is not saved where and as what the user asks

## Summary

The docstring of `save_fig_filename` says "Specify the path and filetype to save the plot". A path is turned into one long file name inside `result_images`, and every type becomes PNG.

## Why it matters

The file is not where the user looks for it. A PDF or SVG for print is a PNG with another name.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import os

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = make_classification(300, random_state=0)
p = LogisticRegression().fit(X, y).predict_proba(X)
os.mkdir("plots")


def files():
    return {
        os.path.join(folder, name)
        for folder, _, names in os.walk(".")
        for name in names
        if name.startswith(("roc", "plots"))
    }


for asked in ("plots/roc.pdf", "roc.pdf", "roc.jpeg", "roc.svg", "roc.PNG"):
    before = files()
    skplt.metrics.plot_roc(y, p, save_fig=True, save_fig_filename=asked)
    for saved in files() - before:
        with open(saved, "rb") as file:
            print(
                asked,
                "->",
                saved,
                "| content:",
                "PNG" if file.read(4)[1:] == b"PNG" else "other",
            )
```

It prints:

```text
plots/roc.pdf -> ./result_images/plots_roc.pdf.png | content: PNG
roc.pdf -> ./result_images/roc.pdf.png | content: PNG
roc.jpeg -> ./result_images/roc.jpeg.png | content: PNG
roc.svg -> ./result_images/roc.svg.png | content: PNG
roc.PNG -> ./result_images/roc.PNG.png | content: PNG
```

The folder `plots` exists and stays empty.

## Root cause / current understanding

Verified. `get_path` replaces every `/` in the name by `_` (`_filename_sanitizer`), and always puts the folder `result_images` in front. It sets `ext = ext or ".png"` before it looks at the name, so the type in the name never counts.

## Expected behavior

A name with a folder is saved in that folder. The type in the name decides the format. A name without a folder goes to `result_images`, as today.

## Affected paths and ownership

- `scikitplot/utils/_path.py`
- `scikitplot/utils/tests/test__path.py`

## Constraints and non-goals

`get_path` is used by other parts too; its options `file_path`, `subfolder` and `ext` stay.

## Edge cases to cover

- An absolute path, `~`, and a folder that does not exist yet
- Windows paths
- A type that Matplotlib does not know: a clear error
- `ext` and a different type in the name
- Characters that a file name must not have are still replaced in the last part of the path

## Proposed direction

Split folder and name first, and clean only the name. Let the type in the name win over the default, and ask Matplotlib which types it can write.

## Verification / acceptance criteria

- A test saves to a given folder as PDF, SVG and PNG and reads the first bytes of each file

## Documentation impact

The text of `save_fig_filename`, if the rule becomes another one.

## Release-note promotion

Required: `scikitplot.utils` / `fix`, one bullet, when the change lands.
