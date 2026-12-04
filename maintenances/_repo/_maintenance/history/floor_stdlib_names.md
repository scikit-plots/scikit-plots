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

## Task: NumPy names from NumPy 1.20 to the newest, statically (2026-12-05, PR 1095)

### Context
- Rule 174 (PR 1093): code runs on the oldest NumPy each Python can install
  and on the newest. Its behaviour half is the stand-in lanes; this is the
  name half, so a new unguarded name cannot come back.

### Done
- `sweep_static.py`: categories `numpy-floor-name` (table `NUMPY_SINCE`,
  `--numpy-floor X.Y`, default 1.20) and `numpy-removed-name` (table
  `NUMPY_REMOVED`, NEP 52 and later); `--numpy-names FILE.json` extends or
  overrides both. A name counts wherever it runs (function bodies too),
  through any alias of numpy or its submodules, and `from numpy[.sub] import`.
  Guards: `hasattr(...)`, `try` catching `AttributeError`, and NumPy version
  tests (`np_version >= parse_version("1.25.0")`,
  `np.lib.NumpyVersion(np.__version__) >= "1.25.0"`, a tuple bound): a `>= X`
  body may use names added by X, a `< X` body names removed in X.
- CI holds both at zero (`pr_check_sweep_static.yml`); Rule 174 names the gate.

### Results Review
- main eff121a: 0 findings in both categories (the three `numpy.exceptions`
  imports and the `np.long` uses are gated or guarded); before the gate
  support, those three imports were reported.
- Tests: `NumpyNameTests` (names, aliases, submodules, guards, gates, floor,
  table file) on 3.8 and 3.13; 10/10 mutations of the new logic killed.
