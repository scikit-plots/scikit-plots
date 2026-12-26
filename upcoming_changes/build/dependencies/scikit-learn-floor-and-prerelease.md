---
title: "The scikit-learn requirement opts into pre-releases and names a floor that cannot run"
status: open
kind: "packaging"
area: "build/dependencies"
decision: "Which is the oldest scikit-learn that we promise: 1.6, 1.4.2 or 1.3.0?"
discovered_during: "PR 1084: CI of PR 1070 installed scikit-learn 1.10.0rc1 (2026-12-04)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "other"
towncrier_fragment: ""
---

# The scikit-learn requirement opts into pre-releases and names a floor that cannot run

## Summary

`pyproject.toml` and `requirements/default.txt` declare
`scikit-learn>=1.3.0rc1` (also the conda recipe, the Pipfiles and the uv
projects under `docker/`). A specifier that names a pre-release lets the
installer choose pre-releases of that package, so every install, CI's and
users', gets scikit-learn release candidates. And 1.3 is not a version the
package can run with.

## Why it matters

CI of PR 1070 installed scikit-learn 1.10.0rc1 and the plugin build failed
(PR 1084 removes the private imports that broke). Users get release
candidates without asking for them, and the declared floor promises
compatibility that does not exist.

## Current evidence

- CI job 143254064717 (2026-12-02): `Downloading
  scikit_learn-1.10.0rc1-cp312-...whl` under `scikit-learn>=1.3.0rc1`.
- Root declares `numpy>=2.0.0`. `libs/_tools/registry.py` (measured, Python
  3.10, NumPy 2.0.0): scikit-learn 1.3.0rc1 and 1.3.0 install and fail to
  import; 1.3.2 to 1.4.1 are refused (they require `numpy<2.0`); 1.4.2 is
  the oldest that imports.
- `scikitplot.preprocessing` imports `validate_data` from
  `sklearn.utils.validation`, public since scikit-learn 1.6: with 1.4.2 it
  fails to import (PR 1084, measured with NumPy 2.5.5).
- PR 1084, measured: `scikitplot.preprocessing`, `scikitplot.impute` and
  `scikitplot.utils._encode` / `_array_api` import and pass their tests with
  scikit-learn 1.6.1, 1.9.1 and 1.10.0rc1.
- The NumPy-floor lanes (PR 1100) resolve, with each Python's oldest NumPy,
  scikit-learn 1.3.2 on 3.8, 1.6.1 on 3.9 and 3.10, 1.7.2 on 3.11 and 1.9.1
  on 3.12 to 3.14. Tests that expect newer scikit-learn behaviour are
  deselected per lane in `tools/maint_tools/numpy_floor_lanes.json`, naming
  this note: `utils/tests/test__validation.py::test_check_array_allow_nd_errors`
  (the 1.8+ message) on 3.10,
  `utils/tests/test__tags.py::test_tags_no_sklearn_tags_concrete_implementation`
  (1.8+ tag checks) on 3.10 and 3.11, and
  `feature_selection/tests/test_fs_lineage.py::test_target_encoder_multiclass_blocks`
  (multiclass `TargetEncoder`, 1.4) on 3.8. Choosing a floor decides
  whether these tests get a version skip or the floor moves above them.

## Root cause / current understanding

The floor was written as a release candidate and was not raised when the
NumPy floor moved to 2.0 or when newer scikit-learn API was adopted.

## Expected behavior

A floor without a pre-release suffix, at the oldest scikit-learn every
module imports and passes its tests with, and a CI job at that floor.

## Affected paths and ownership

- `pyproject.toml`, `requirements/default.txt`,
  `.conda-forge-recipes/recipes/scikit-plots/meta.yaml`,
  `docker/env_pipenv/**/Pipfile*`, `docker/env_uv/**/pyproject.toml` and
  their `uv.lock`; `libs/_tools/registry.py` (`lowest_constraints`).
- Owner: `maintenances/_repo/`

## Constraints and non-goals

No upper bound without a reason; no pre-release suffix in a floor.

## Edge cases to cover

The lowest-version CI run (`libs/_tools`), Python 3.10 to 3.15 wheels of the
chosen version, the conda recipe.

## Proposed direction

A decision of the maintainer: (a) `scikit-learn>=1.6` (the oldest PR 1084
measured for every module it touched; other modules not measured); (b)
`>=1.4.2` (the oldest that imports with NumPy 2) with
`scikitplot.preprocessing` raising a clear error below 1.6; (c) only drop
the `rc1` suffix (`>=1.3.0`), keeping a floor that does not run.

## Verification / acceptance criteria

`pip install scikit-plots` on a clean environment chooses no release
candidate; the lowest-version CI run passes at the new floor.

## Documentation impact

Installation page (supported versions).

## Release-note promotion

Required: packaging change.
