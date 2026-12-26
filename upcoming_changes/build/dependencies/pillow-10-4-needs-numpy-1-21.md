---
title: "On Python 3.8, Pillow 10.4.0 makes matplotlib fail to import with NumPy 1.20"
status: open
kind: "compatibility"
area: "build/dependencies"
decision: "On Python 3.8: refuse only Pillow 10.4.0, or ask for NumPy 1.21 or newer?"
discovered_during: "NumPy-floor stand-in lanes (2026-12-05, PR 1100)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "fix"
towncrier_fragment: ""
---

# On Python 3.8, Pillow 10.4.0 makes matplotlib fail to import with NumPy 1.20

## Summary

On Python 3.8 with NumPy 1.20, the oldest NumPy scikit-plots declares there
(`numpy>=1.20,!=1.24.0; python_version < "3.9"`), a default install resolves
Pillow 10.4.0, and `import matplotlib` then raises
`AttributeError: module 'numpy.typing' has no attribute 'NDArray'`. Every
part of scikit-plots that imports matplotlib fails.

## Why it matters

The declared Python 3.8 floor and the declared NumPy floor are both reachable
by an ordinary `pip install`, and together they cannot import the library.

## Current evidence

- `PIL/_typing.py` (10.4.0) line 10: `NumpyArray = npt.NDArray[Any]` inside
  `try: ... except ImportError`; NumPy 1.20 has `numpy.typing` but not
  `NDArray` (1.21), so the `AttributeError` is not caught.
- Python 3.8.20, NumPy 1.20.0, matplotlib 3.7.5: `import matplotlib.pyplot`
  works with Pillow 10.0.1, 10.1.0, 10.2.0 and 10.3.0, and fails with 10.4.0.
- Pillow 11 handles it but needs Python 3.9; 10.4.0 is the newest on 3.8, so
  it is what a resolver picks there.
- The NumPy-floor lanes pin `pillow!=10.4.0` on the 3.8 lane
  (`tools/maint_tools/numpy_floor_lanes.json`), with this note as the reason.

## Root cause / current understanding

Verified: Pillow 10.4.0 guards a NumPy 1.21 name with the wrong exception.
scikit-plots declares no Pillow bound for Python 3.8.

## Expected behavior

A default install on each supported Python, at the declared NumPy floor,
imports scikit-plots.

## Affected paths and ownership

`pyproject.toml` (dependencies: `pillow>=6.2.0`, the NumPy markers);
`_repo` maintenance (Rule 174).

## Constraints and non-goals

No exact pins in the library's requirements; ranges only. This does not
decide the Python 3.8 floor itself
(`upcoming_changes/build/python-floor/runtime-code-needs-newer-python-than-declared.md`).

## Edge cases to cover

- Python 3.8 with NumPy 1.20.x (fails) and 1.21+ (works with 10.4.0).
- Python 3.9+ (Pillow 11+ resolves; unaffected).

## Proposed direction

The maintainer's choice, both ranges:

- `pillow!=10.4.0; python_version < "3.9"`: keeps the NumPy 1.20 floor on
  3.8 (10.3.0 resolves).
- or raise the NumPy floor on Python 3.8 to `>=1.21`.

Dropping Python 3.8 (the floor decision) would remove both.

## Verification / acceptance criteria

On Python 3.8 with NumPy 1.20.0 and no Pillow pin, a fresh install of the
declared requirements imports `matplotlib.pyplot` and `scikitplot`; the
3.8 lane passes after `pillow!=10.4.0` is removed from the lane file.

## Documentation impact

The install page's supported-versions table, if it lists Pillow.

## Release-note promotion

Required when `pyproject.toml` changes: section `compatibility`, type `fix`.
