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

## Task: argparse help texts render on every Python (2026-12-05, PR 1097)

### Context
- The NumPy-floor stand-in lanes ran `scikitplot.datasets` on Python 3.14:
  8 tests failed with "badly formed help string". argparse `%`-formats each
  help text with the action's fields; Python 3.14 checks this when the
  argument is added, older Pythons fail (or print the action's dict) only
  when `--help` is shown.

### Done
- `_data_export.py`: the two bare `%` in help texts are `%%`;
  `TestBuildParser.test_help_renders`.
- `sweep_static.py`: category `argparse-help-percent` (literal `help=` or
  `usage=` of `add_argument`, `add_parser`, `ArgumentParser`, f-string
  pieces included; safe forms are `%%` and `%(name)s`-style). CI holds it at
  zero.

### Results Review
- Before: 2 findings (the two help texts); after: 0. `datasets` stand-in
  suite: 275 passed on 3.10, 3.13 and 3.14 (3.14 had 8 failures on main).
- `ArgparsePercentTests` on 3.8, 3.13, 3.14, including that every form the
  rule reports breaks or garbles argparse's help; 6/6 mutations killed.

## Task: numpy.typing.NDArray, and annotations that never run (2026-12-05, PR 1098)

### Context
- The NumPy-floor stand-in lanes failed `corpus` and `mcp` on Python 3.9
  with NumPy 1.20: `corpus/_embeddings/_embedding.py` built
  `Callable[..., npt.NDArray[np.float32]]` at import; `NDArray` is NumPy 1.21.
  `numpy-floor-name` (PR 1095) did not know the name.

### Done
- `_embedding.py`: `import numpy.typing as npt` and `EmbedFn` are under
  `if TYPE_CHECKING:` (with `list[str]`): every use is an annotation, and
  annotations there are strings nothing evaluates.
- `sweep_static.py`: `typing.NDArray` (1.21) in `NUMPY_SINCE`. NumPy names in
  annotations count only where Python evaluates them: argument and return
  annotations not under `from __future__ import annotations`, module- and
  class-level variable annotations likewise; a local variable annotation
  never. Values of annotated assignments always count.

### Results Review
- Sweep: the one new finding is that alias; every other finding identical
  to main (544 of them). After the fix: 0 at the 1.20 floor.
- `corpus` 2350 passed and `mcp` 306 passed on 3.9 (NumPy 1.20.0) and 3.13.
- `NumpyAnnotationTests` on 3.8, 3.13, 3.14; 7/7 mutations killed.

## Task: examples that need a TYPE_CHECKING-only name (2026-12-05, PR 1105)

### Context
- Rule 175 batch 2 (PR 1104): moving `cleanprompt` imports under
  `if TYPE_CHECKING:` broke `_render.restoration_note`'s doctest
  (`NameError: RestorationResult`) on every lane; `_app.SessionStore`'s
  example had the same reliance on `Vault` but is not collected by the suite.
  Doctests run with the module's globals, and ruff does not read them, so the
  ratchet's later batches can repeat this unseen.

### Done
- `sweep_static.py` category `doctest-type-checking-name`: in a module,
  class or function docstring, a `>>>` example (with its `...` lines,
  parsed) that loads a name the module binds only under a top-level
  `if TYPE_CHECKING:` (or `typing.TYPE_CHECKING`; an `else` branch or any
  other top-level binding shows the name), unless an earlier example in the
  docstring binds it. Reported at the example's first line.
- CI holds it at zero (`pr_check_sweep_static.yml`).

### Results Review
- main: 0. Batch 2's tree with its two example fixes reverted: exactly those
  two (`_app.py:117 Vault`, `_render.py:226 RestorationResult`).
- `DoctestHiddenNameTests` on 3.8, 3.13, 3.15; 9/9 mutations killed.

## Task: Rule 176, the simple package init by default (2026-12-05, PR 1109)

### Context
- PR 1108 review: the maintainer chose the simple form for
  `scikitplot._brand` (`from . import _banner, _logo`, star imports,
  `__all__ += ...`) over a lazy `__getattr__`, and asked that it be the rule
  for every main submodule, lazy loading only where performance or memory
  need it.

### Done
- Rule 176 (`module_submodule_actual_mock_patch.md`, category Imports).
- `tools/maint_tools/lazy_package_inits.json`: the 11 package inits that
  resolve names in a module `__getattr__`, each with its kind (`import-cost`,
  `memory`, `optional-dependency`, `guard`, `delegation`) and why: the
  top-level package, `_env`, `_ipymagic` (import cost); `cleanprompt`, `mcp`
  and four `_externals/_sphinx_ext` packages (optional dependency: extras,
  pydantic, Sphinx); `impute` (guard); `logging` (delegation to the standard
  library).
- `sweep_static.py` category `lazy-package-init` (`load_lazy_inits`,
  `--lazy-inits`, default the checkout's policy file): a lazy package init
  without an entry, and a stale entry. CI holds it at zero.

### Results Review
- main: 0 findings with the policy (11 without it).
- `LazyPackageInitTests` on 3.8, 3.13, 3.15; 9/9 mutations killed.
