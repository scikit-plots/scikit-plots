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
