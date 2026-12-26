---
title: "annoy: a search with NaN or infinity is answered, although the documentation says it is checked"
status: open
kind: "bug"
area: "scikitplot/annoy"
discovered_during: "Work on the import of scikitplot.annoy (#1503), on main f5f9045 (2026-12-26)"
release_note: "required"
towncrier_section: "scikitplot.annoy"
towncrier_type: "fix"
towncrier_fragment: ""
---

# annoy: a search with NaN or infinity is answered, although the documentation says it is checked

## Summary

`Index.kneighbors`, `kneighbors_graph`, `query_by_vector` and `query_vectors_by_vector` take `ensure_all_finite=True` by default. The documentation calls it an "input validation option forwarded to scikit-learn", where `True` refuses NaN and infinity. Nothing is forwarded and nothing is refused: the search returns neighbours that mean nothing.

## Why it matters

With `angular`, the default metric, the distances for a query with NaN look normal (1.4142 for every neighbour). Nobody sees that the answer is worthless. `add_items` of the same index refuses the same values, so a user expects it here too.

## Current evidence

Main commit `f5f9045`, Python 3.13, NumPy 2.4.6, scikit-learn 1.10.0. Run it outside the checkout, with this main installed:

```python
import numpy as np

from scikitplot.annoy import Index

rows = np.random.default_rng(0).random((100, 3), dtype="float32")
index = Index(3, "angular")
index.set_seed(1)
index.add_items(rows)
index.build(10, n_jobs=1)

for bad in (float("nan"), float("inf")):
    query = [0.5, bad, 0.5]
    print(bad, index.query_by_vector(query, 3, include_distances=True))
    print(bad, index.kneighbors([query], n_neighbors=3, output_type="item"))
    try:
        Index(3, "angular").add_items([query])
    except ValueError as error:
        print(bad, "add_items:", error)
```

It prints:

```text
nan (array([3, 4, 5]), array([1.4142135, 1.4142135, 1.4142135], dtype=float32))
nan (array([[3, 4, 5]]), array([[1.4142135, 1.4142135, 1.4142135]], dtype=float32))
nan add_items: X contains NaN or infinite values (ensure_all_finite=True).
inf (array([ 3,  5, 14]), array([nan, nan, nan], dtype=float32))
inf (array([[ 3,  5, 14]]), array([[nan, nan, nan]], dtype=float32))
inf add_items: X contains NaN or infinite values (ensure_all_finite=True).
```

`euclidean`, `manhattan` and `dot` answer too, there with `nan` or `inf` as distances.

## Root cause / current understanding

Verified. In `scikitplot/annoy/_mixins/_vectors.py` the calls of `_vectors_validate_1d` and `_vectors_validate_2d` are commented out in `query_by_item`, `query_by_vector` and `kneighbors`. The parameters `ensure_all_finite` and `copy` are handed from method to method and never used. Nothing else calls the two functions; `_validate_query_matrix`, which they use, has tests and works.

Not known: why the calls were taken out. In `query_by_item` the commented call names a `vector` that does not exist there.

## Expected behavior

- `True` (the default): a query with NaN or infinity ends with a `ValueError` that says so.
- `"allow-nan"`: NaN goes through, infinity does not.
- `False`: no check, as today.
- A finite query gives the same answer as today, bit for bit.

## Affected paths and ownership

- `scikitplot/annoy/_mixins/_vectors.py`
- `scikitplot/annoy/_mixins/tests/test__vectors.py`
- `scikitplot/annoy/_mixins/tests/test_mixins.py`

## Constraints and non-goals

- Building and searching must work where scikit-learn is not installed, and must not load it. The maintainer asked for this in #1503, and `scikitplot/annoy/tests/test___init__.py` tests it from there on. Switching the old calls on again would break it, because they need scikit-learn.
- #1503 changes the same file. Begin after it is merged.
- `get_nns_by_vector`, the function of the compiled index, is not part of this.

## Edge cases to cover

- One bad row among many good ones in `kneighbors`
- One query as a flat list, as a row, and as a DataFrame
- A query of the wrong length: today a `RuntimeError` ("Backend get_nns_by_vector failed.") that does not name the lengths; the unused functions name them
- Whole numbers, and `float64` values that become infinite as `float32`
- `query_by_item`, which has `ensure_all_finite` but no vector to check

## Proposed direction

`_ensure_all_finite` in `scikitplot/annoy/_mixins/_ndarray.py` does this check for `add_items` with NumPy alone. Use it for the queries too, once for each call, before the loop over the rows. Then decide whether the functions that need scikit-learn still have a use.

## Verification / acceptance criteria

- The script above ends with a `ValueError` for both values, for `query_by_vector` and for `kneighbors`
- A test for each of the four methods and each of the three values of `ensure_all_finite`
- `scikitplot/annoy/tests/test___init__.py` still passes
- Finite queries give the same results before and after

## Documentation impact

The docstrings of the query methods: "forwarded to scikit-learn" is not true today, and will not be when NumPy does the check.

## Release-note promotion

Required: `scikitplot.annoy` / `fix`, one bullet. It says that such a query is refused now.
