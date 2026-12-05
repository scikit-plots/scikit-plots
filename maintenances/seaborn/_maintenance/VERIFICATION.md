# Verification

## Static lane

Run the maintenance checker/reviewer and mutation tests. The static gate owns inventory (from `MAINTENANCE.json`), public symbols, plane separation, relative scikitplot imports, the four behaviour rules (AST: no `_default_color`, resolver without `__name__`; `modelplot` reads `feature_importances_` from `x_estimator`; weights forwarded and deciles assigned by `_assign_deciles`; `palette`/`hue_order`/`hue_norm` forwarded), evidence hashes, and fresh-chat continuity.

## Runtime lanes

Use a stand-in: `python tools/maint_tools/submodule_check.py standin seaborn DEST --with-auto`. seaborn must be installed (see SBN-VENDOR-001); for lanes without pip, install it once with `pip install --no-deps --target DIR seaborn==0.13.2` and add `DIR` to `PYTHONPATH`.

2026-12-05: 182 tests pass on Python 3.10-3.15 (matplotlib 3.8.4-3.11.2, scikit-learn 1.6.1-1.9.1, pandas 2.0.3-3.1.2, NumPy 1.21.2-2.5.2): `evidence/native-tests.log`. The wrapped-`Axes.plot` case that failed 48 tests in the review is a test (`tests/test__utils.py`).

## Real data and negative probes

`tools/probe_plots.py --root STANDIN --json` on `main` and on the branch, then `--compare`: wrapped `Axes.plot` for every plotter, the decile table on the breast cancer dataset with and without weights, `palette`/`hue_order`, and what `modelplot` draws. `evidence/probe-plots.log`.

## Mutations

`python tools/maint_tools/submodule_check.py mutate tools/maint_tools/mutations/seaborn.json`: 13/13 killed (`evidence/mutations.log`).

## Release lane

Release stays blocked on SBN-VENDOR-001 (vendored fallback) and on complete-package and platform evidence.
