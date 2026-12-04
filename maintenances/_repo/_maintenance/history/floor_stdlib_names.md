## Task: newer standard-library names at import time (2026-12-05, PR 1090)

### Context
- Maintainer: old NumPy (1.23 to 1.26) and the declared Python floor are
  supported. Lanes run for that on stand-ins: CPython 3.8 (NumPy 1.24.4),
  3.9 (1.26.4), 3.10 (1.23.5), 3.11 (1.26.4), 3.13 (2.4.6).
- On 3.10, `scikitplot.utils` did not import: `utils/_time.py` imported
  `typing.Self` (3.11) at import time. `sweep_static.py`'s floor categories
  did not cover such imports.

### Done
- `sweep_static.py` category `floor-stdlib-name`: table `STDLIB_SINCE`
  (module -> name -> version), `--stdlib-since FILE.json` to extend or
  override; imports under `TYPE_CHECKING`, in a `try` that catches
  `ImportError`, inside a function, or behind `sys.version_info` gates that
  cover the name are not findings. Tests on 3.8 and 3.13; 7/7 mutations killed.
- Fixed the seven places the category found that do not need 3.10 for other
  reasons, and `_utils/decorators.py` (`since=list[str]` default value; future
  annotations); `preprocessing` test expected NumPy 2's scalar repr.
- CI (`pr_check_sweep_static.yml`): `--floor 3.10 --fail-on floor-stdlib-name`.

### Results Review
- Imports of the fixed modules: fail on main on 3.8, 3.9, 3.10; ok on the
  branch. `mlflow` suite 656 passed on 3.8 to 3.13 (one failure everywhere,
  pre-existing). `_utils` suite +1 test; `preprocessing` 190 passed on NumPy
  1.23.5, 1.26.4, 2.4.6 and 2.5.5.
- Remaining below 3.10: see the ledger note `build/python-floor/...`.
