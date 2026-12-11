## Task: vendored copies - upgrade evidence and array-api-compat 1.16 (2026-12-04, PR 1087)

### Context
- `tools/Makefile` vendors array-api-compat (`aac`), array-api-extra (`aae`),
  NumCpp (`numcpp`), seaborn (`sns`) and astropy (`ast`) with
  `tools/maint_tools/vendor_repo.sh`; `verify_vendor.py` checks each
  `vendor.lock.json`. Upgrading each to upstream's latest release (or default
  head where no newer release exists) is done one target per pull request.

### Findings on main a812e89
- Every lock fails `verify_vendor.py`. Corrected in PR 1092: two causes,
  not one. The hash embedded the absolute folder the lock was made in (and
  the locale's sort order), so `array_api_extra` and `_seaborn` matched only
  when hashed as `/work/...`; `array_api_compat`, `_numcpp` and `_astropy`
  had also changed after locking (whitespace hooks, line endings, edits).
- `vendor_check.py repro`: `aac` and `aae` give back the tree but for noise;
  `numcpp` drops an added `__init__.py` and two comments whose non-UTF-8 bytes
  were blanked; `ast` drops a hand-edited docstring in `stats/funcs.py` and
  `units/__init__.py`; `sns` rewrites 92 `seaborn.` imports the committed copy
  does not have (maintainer: re-lock the patched copy).
- Upstream floors: array-api-compat >= 1.12 and array-api-extra >= 0.7.1
  already need Python 3.10 at run time (`typing.TypeAlias`, `typing.Self`),
  so `scikitplot.utils._array_api` cannot import on 3.8 or 3.9 on main either
  (ledger note `build/python-floor/...`); the vendored trees parse at 3.8.

### Done
- `tools/maint_tools/vendor_check.py` (`upstream`, `repro`, `floor`), tests on
  3.8 and 3.13.
- `make aac` at 1.16 (`src/` layout: `--nested-folder` and `--src-subdir`),
  whitespace hooks, `--update-hash`: the lock verifies.

### Results Review
- Stand-in `utils` and `preprocessing` suites, main vs branch, identical on
  scikit-learn 1.6.1, 1.9.1, 1.10.0rc1 and 1.8.0 (free-threaded 3.13t), and
  with `SCIPY_ARRAY_API=1` and array-api-strict (1696 passed).
- Complete build (CPython 3.13, scikit-learn 1.9.1), `_lib`, `cexperimental`,
  `utils`, `preprocessing`, `externals`: 1393 passed (1842 strict), as main.

### Open
- `vendor_repo.sh` writes absolute local paths into each vendored `README.md`
  (made relative by hand here).
- `utils/tests/test__array_api.py::test_median[*-numpy-None-None]` fails with
  `SCIPY_ARRAY_API=1` on main: it expects scikit-learn's bundled namespace,
  `_array_api` returns the vendored one (since PR 1084).
- Next targets: `aae` v0.11.5 (measured with compat 1.16: suites unchanged,
  one more test runs), `numcpp` Version_2.18.0, `ast` v8.0.3, `sns` main.

## Task: array-api-extra 0.11.5 (2026-12-04, PR 1088)

### Done
- `make aae` at v0.11.5 (upstream moved its private modules: `_delegation.py`,
  `_lib/_utils/`, `testing.py` became `_agnostic/`, `_lib/_compat.py`,
  `testing/`; the `_array_api_compat_vendor` hook is kept), whitespace hooks,
  `--update-hash`: the lock verifies; `LICENSE` unchanged upstream.
- Of the `xpx.<name>` calls in scikitplot, 13 named functions absent from
  0.7.1 (`nan_to_num`, `nanmax`, `nanmean`, `nanmin`, `nansum`, `angle`,
  `one_hot`, `diag_indices`, `searchsorted`, `tril_indices`, `triu_indices`,
  `unravel_index`, `testing`); none is absent from 0.11.5.

### Results Review
- Stand-ins built by `submodule_check.py standin --with-auto` on main 9573f3f
  vs branch, `utils` and `preprocessing`: identical on scikit-learn 1.6.1,
  1.9.1, 1.10.0rc1, 1.8.0 (3.13t) and with `SCIPY_ARRAY_API=1` and
  array-api-strict (utils 1553 passed). `mutations/utils_encode.json`: 9/9
  killed.
- Complete build (CPython 3.13, scikit-learn 1.9.1) with compat 1.16 and extra
  0.11.5 on main a812e89: `_lib`, `cexperimental`, `utils`, `preprocessing`,
  `externals` 1393 passed (1842 strict), as before; `tests/test_public_api.py`
  same two failures before and after (optional dependency `httpx` missing).

## Task: one portable tree hash for every lock (2026-12-05, PR 1092)

### Context
- `vendor_repo.sh` hashed `find <dir> ... | sort | sha256sum`: the output
  holds each file's path as given (absolute after `--move-to`) and `sort`
  follows the locale, so a lock verified only in the folder and locale it
  was made in. Proved on main a812e89: with `/work` linked to the checkout,
  the `array_api_extra` and `_seaborn` locks match; under the real path none
  does. The locks of PRs 1087 to 1089 verified only under the sandbox path.

### Done
- `vendor_check.tree_hash` (mode `sha256-tree-v1`): POSIX relative paths in
  byte order, each file's SHA-256 with text content as git stores it (CRLF
  and lone CR as LF), `vendor.lock.json`, the README, `.gitignore`,
  `__pycache__` and `*.pyc` left out. `vendor_repo.sh` (every mode) and
  `verify_vendor.py` both use it; `verify_vendor.py` reports a lock in an
  older mode as such. `vendor_check.py hash DIR` prints it.
- Re-hashed the locks whose trees are proved to be what was locked:
  `array_api_compat`, `array_api_extra`, `_numcpp` (target output, PRs 1087
  to 1089) and `_seaborn` (matched its lock under `/work`). `_astropy` and
  `sphinx_llm` match neither way: they keep their old lock until their
  upgrades.

### Results Review
- `verify_vendor.py scikitplot`: 4 of 6 pass (the two above fail, as old
  mode). A copy of a tree in another folder hashes the same; `vendor_repo.sh
  --check` agrees; `vendor_check.py repro numcpp` still gives noise only.
- Tests: `TreeHashTests` and `LockHashTests` (folder, CRLF checkout,
  `__pycache__`, generated files, content, names, binary CR bytes; an old
  mode lock refused, then accepted after `--update-hash`), 3.8 and 3.13.

## Task: NumPy 1.20/1.21 through array-api-compat; patches as files (2026-12-05, PR 1093)

### Context
- Maintainer: NumPy >= 1.20 stays supported, whatever the requirements
  declare. Each Python's oldest NumPy wheel, measured with `uv pip install
  --only-binary :all:`: 3.8 and 3.9 1.20.0, 3.10 1.21.2, 3.11 1.23.2, 3.12
  1.26.0, 3.13 2.1.0, 3.14 2.3.2.
- On NumPy 1.21.2 (Python 3.10) `preprocessing` failed 14 tests and
  `utils` 116, all `AttributeError: module 'numpy' has no attribute
  '_CopyMode'`: array-api-compat (1.12 and 1.16, declared `numpy>=1.22`)
  uses it in `numpy.asarray`.

### Done
- `tools/submodules/patches/array_api_compat/0001-numpy-before-1.22.patch`:
  without `_CopyMode`, `asarray` uses `np.asarray` (copy only if needed on
  every NumPy) and checks "never copy" by hand, raising as NumPy 2 does.
- `vendor_check.py patch DIR PATCHDIR [--check]`: applies a copy's patches
  in name order with `git apply`, outside any enclosing repository
  (`GIT_CEILING_DIRECTORIES`: inside one, `git apply` from a subfolder skips
  the paths silently and exits 0), and confirms each is then in the tree.
  `tidy` also strips trailing whitespace (the third text hook).
- `make aac`: vendor, patch, tidy, re-hash; `.gitignore` keeps
  `tools/submodules/patches/**/*.patch`. Rule 174 (portability).

### Results Review
- Stand-ins, main 0fa73b6 vs branch: NumPy 1.21.2 `preprocessing` 14 failed
  -> 190 passed, `utils` 116 failed -> 3 failed (scikit-learn 1.6.1
  messages and tags, as main with that scikit-learn); NumPy 1.23.2, 1.26.0,
  2.1.0 and 2.4.6 unchanged but for two new tests. Python 3.9 with NumPy
  1.20.0: still not importable (array-api-compat needs Python 3.10).
- `test_vendored_numpy_asarray_copy_modes` runs the patched branch on any
  NumPy; a committed patch must reverse-apply to its tree (test).

2026-12-06 (PR 1120): `vendor_check.py selfimports` finds absolute imports of a vendored copy's own upstream (lazy and TYPE_CHECKING included) in every tree with a `vendor.lock.json`. It caught all 92 in the vendored seaborn on the previous main; the one deliberate site (astropy `utils/data.py`, inside a guarded `try`) is listed in `ACKNOWLEDGED_SELF_IMPORTS` with its reason, and the list only shrinks. `tests/test_vendor_check.py` runs it on the repository, so CI fails on a new site. A tree whose import name differs from its folder sets `import_name` in its lock.

2026-12-06 (PR 1121): every vendored target reproduces its committed tree (`vendor_check.py repro`: 0 content changes for aac, aae, numcpp, seaborn, visualkeras, ast, sllm; before, ast lost 2 files and sllm 5 plus a deleted `tests/`). astropy and sphinx_llm moved to the v2 rewriter with per-file patches; `vendor_check.py patch` reads `remove.txt` (upstream paths not shipped, checked to exist, removed before the patches). `selfimports` also reports literal module names given to `setup_extension`, `import_module`, `__import__` and `find_spec` (sphinx_llm's `setup_extension("sphinx_llm.summary")` loaded the installed package), keeps checkout-relative paths under `--root`, and ends each Python vendoring target. `ACKNOWLEDGED_SELF_IMPORTS` is empty: astropy's `utils/data.py` override imports `astropy.config.paths` relatively (it had imported the installed astropy as a side effect, in a `try` that always fails in the copy, which ships no `config`). Open: that module still fails to import (`NameError: astropy_iers_data`) and nothing imports it.

2026-12-06 (PR 1124): the open item above is closed. astropy's `utils/data.py` override caught the `ImportError` of its own imports (`try: ... except Exception: pass`), which always fails in the copy (no `config` package, no `astropy-iers-data`), and died later at import with `NameError: astropy_iers_data`; `utils.misc.find_api_page`, which imports it, failed the same way. It now raises one `ImportError` naming what is missing (chained to the original). Test `tests/test_bundled_data_module.py` (an override, so `make ast` ships it): fails on main with the `NameError`, passes on 3.12, 3.13, 3.15, skips on 3.10, where the copy's `utils` package does not import at all (`typing.Self`, Python 3.11+; unchanged).

2026-12-11 (PR 1134): the bundled astropy copy imports on Python 3.8-3.10 (it needed 3.11 and NumPy 1.21). `scikitplot.stats` re-exported it under `suppress(ImportError)`, so on 3.8-3.10 its 32 names were silently absent; `test_stats_api.py` skipped the same failure. Blockers, found by importing on each lane with the copy's two extensions built for it: annotation-only `typing.Self`, `typing.TypeAlias`, `types.EllipsisType`, `numpy.typing.NDArray` (11 imports, 10 files; `fix_submodule_import_v2.py --guard-typing` moves them under `TYPE_CHECKING`, table `FLOOR_TYPING_NAMES`); `importlib.metadata.packages_distributions` (3.10, imported in its one fallback), `str.removeprefix` (3.9, a slice) and `future_keyword_only(since=list[str])` (a default value; `since: list[str]` as in `scikitplot._utils.decorators`): patches `utils/{introspection,decorators,compat/optional_deps}.patch`. Meson read the copy's version as the 8th quoted token of `vendor.lock.json` (the URL if the keys were reordered); now keyed. `vendor_check.py floor` also reports runtime imports of `FLOOR_TYPING_NAMES` (the parse check accepts them), `make ast` runs it, and a test checks the committed copy. Evidence: astropy `stats` suite 207 passed, 32 failed, 6 skipped on 3.8 (NumPy 1.20.0), 3.10 (1.21.2) and 3.13 (2.1.0), the same 32 on each: the copy has no unit constants (`u.m`, `u.deg`: 12) and 20 `sigmaclippedstats` cases raise `TypeError` in `isfinite`; independent of this change, not addressed. `vendor_check.py repro ast`: 0 content changes. Known, unchanged: `array_api_compat` and `array_api_extra` use `ParamSpec` at runtime (Python 3.10; optional, imported under `try`); `floor` reports them.

2026-12-11: `scikitplot/_build_utils/_meson_features` (numpy/meson `mesonbuild/modules/features`, `main-numpymeson-1.11` at 136c5f5) becomes a vendored copy with a lock, target `mf`, patches `tools/submodules/patches/meson_features/` and overrides `tools/submodules/vendored_meson_features/` (`COPYING`, Apache-2.0: the nested move keeps only the module folder). No import rewriting: the module's relative imports resolve inside `mesonbuild` once `install_meson_features.py` copies it there. `vendor_check.py repro mf`: 0 content changes. Details: `maintenances/_build_utils/_maintenance/HISTORY.md`.

2026-12-11: `meson_cpu/` (NumPy's CPU feature definitions for `import('features')`) and `scikitplot/_core/src/_simd/checks/` (the feature-test C sources they compile) are vendored copies from one numpy commit (`main` at adce933), target `cpu`. Both were already NumPy's current files: after `tidy`, the check sources are identical and `meson_cpu/` differs only by scikit-plots' changes, now seven patches (`numpy/_core` paths as `scikitplot/_core`, a typo, `main_config.h` installed into `scikitplot/config`). For these targets `tidy` runs before the patches, so the patches hold no whitespace. `meson_cpu/README.md` is scikit-plots' documentation (override), so the provenance file is `VENDOR.md`: the lock now records a non-default name (`"readme"`, written only when it is not README.md, so the other locks keep their bytes), `vendor_repo.sh --update-hash` and `verify_vendor.py` read it, and `repro` counts `VENDOR.md` as generated. `make cpu` over the committed tree changed no tracked file; `repro cpu`: 0 content changes; `verify_vendor.py`: 10 of 10.
