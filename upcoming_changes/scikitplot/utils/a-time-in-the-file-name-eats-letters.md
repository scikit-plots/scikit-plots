---
title: "utils: add_timestamp removes letters from the end of the file name"
status: open
kind: "bug"
area: "scikitplot/utils"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.utils"
towncrier_type: "fix"
towncrier_fragment: ""
---

# utils: add_timestamp removes letters from the end of the file name

## Summary

With `add_timestamp=True`, `get_path` cuts every letter p, n and g and every dot from the end of the name, not only the ending `.png`.

## Why it matters

Files get names that nobody chose. Two different names can become one, such as `map.png` and `man.png`.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
import os

from scikitplot.utils._path import get_path

for name in ("mapping.png", "spring.png", "map.png", "man.png", "roc.png"):
    saved = os.path.basename(get_path(filename=name, add_timestamp=True))
    print(name, "->", saved.split("_2")[0] + "_<time>.png")
```

It prints:

```text
mapping.png -> mappi_<time>.png
spring.png -> spri_<time>.png
map.png -> ma_<time>.png
man.png -> ma_<time>.png
roc.png -> roc_<time>.png
```

Only names that do not end in one of these letters stay whole.

## Root cause / current understanding

Verified. `filename.rstrip(ext)` takes `ext` as a set of letters, not as an ending.

## Expected behavior

`mapping_<time>.png`.

## Affected paths and ownership

- `scikitplot/utils/_path.py`
- `scikitplot/utils/tests/test__path.py`

## Constraints and non-goals

Names without a time do not change. The wrong type of a saved file is a note of its own (`a-given-save-path-is-not-kept.md`) and changes the same function.

## Edge cases to cover

- `ngp.png`, where nothing is left today
- `.pdf` and `.jpeg`
- A name that holds the ending twice

## Proposed direction

Cut `len(ext)` characters after `endswith(ext)`. `str.removesuffix` needs Python 3.9, and the package still supports 3.8.

## Verification / acceptance criteria

- A test saves names that end in each letter of each ending

## Documentation impact

none

## Release-note promotion

Required: `scikitplot.utils` / `fix`, one bullet, when the change lands.
