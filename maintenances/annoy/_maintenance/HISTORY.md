# History

Historical A00-A21 campaign material and the previously-live maintenance files
are retained under `history/`. They may explain why code exists, but they do not
establish current build/test status.

## 2026-12-26 - the import loads NumPy and the compiled index only (#1503)

- `_mixins/_vectors.py` imported scikit-learn at its top, so every
  `import scikitplot.annoy` loaded it, SciPy and, with scikit-learn 1.3.2 and
  1.5.2, pandas. The ledger note named `scikitplot.utils` and `_lib` as the
  cause; the import chain showed that neither is imported by the index.
- `_sklearn_validation()` imports it at the first call and keeps the result.
  `_raise_if_not_built` imports `NotFittedError` when it raises it. Both name
  scikit-learn and how to get it where it is missing; the type and the `name`
  of the error stay those of the cause.
- Measured after NumPy, 15 runs each, the middle one, on an installed Meson
  build, Python 3.13, NumPy 2.4.6 and scikit-learn 1.10: 250 ms and 42 MiB
  before, 48 ms and 9 MiB now.
- Seen, not changed here: no query calls `_validate_query_matrix`; its calls
  are commented out. So scikit-learn is needed today only for the error of an
  index that is not built. `tests/test___init__.py` checks in fresh
  interpreters what the import and an ordinary use load.

## 2026-11-29 - records refreshed after ten runtime changes

Ten pull requests changed the runtime after the records were last refreshed
at 9b92c266 (#836 to #909, most titled "doc"): `_threads.py`, bundle
directories in `_mixins/_io.py`, pickling and vector mixins, and
`annoylib.pyx.in`, with about 1,800 added test lines. The records were
never refreshed, so `check_trackers.py` reported them stale.

Verified before the refresh: on CPython 3.12 (GIL) and on CPython 3.13.14
free-threaded with the GIL disabled, `scikitplot.annoy` gives 804 passed,
2 skipped, 1 xfailed, and `scikitplot.cexternals._annoy` gives 13 passed.
The GIL stays disabled after import. The Tempita helper that the 2026-09-12
log found missing is present, and the build generates both templates, so
`template_generation`, `cython_extension`, `native_backend_compat` and
`module_tests` are GREEN. `missing-generator.log` stays as the record of the
earlier state. The C++ tests under `cexternals/_annoy/tests` were not run,
and `cross_platform` stays UNAVAILABLE (no Windows or macOS run), so
release remains BLOCKED on that gate.

## 2026-11-06 — unused metadata-routing mixin removed

- `_mixins/_meta.py` defined `MetadataRoutingMixin` (`get_metadata_routing`,
  `build_metadata_router`), used and exported nowhere, whose fallbacks built an
  owner-less scikit-learn `MetadataRequest` or `MetadataRouter` on `TypeError`
  instead of failing. Removed with its stub entry (pre-1.0, never reachable
  from the public API, so no release note). `test_mixins.py` now checks that
  `_meta.__all__` names only defined objects and matches the stub's classes.
- `check_trackers.py` was already `maintenance=FAIL` before this change
  (stale runtime fingerprints and inventory in `EVIDENCE.json` and
  `TRACKER.json`); not refreshed here.

## 2026-09-28 — verified through the MCP hybrid round (observation)

- With the supplied `scikitplot/externals` build and a scratch root shim for
  `__version__`/`get_config` (not shipped), annoy + cexternals give 650 passed.
  `test_repr_html` fails only under the shim's `display="text"` and passes with
  `"diagram"`. `test_fd_sentinel` needs `scikitplot._testing`, which the
  archive does not contain.
- Several tests write index files next to themselves (`HERE =
  dirname(__file__)`), as upstream Annoy does. `tests/.gitignore` covers
  `tests/`, but `_annoy/tests/` had none, so `on_disk.ann` from
  `test_dtype_index_combinations.py` was left untracked in a checkout. Added
  `_annoy/tests/.gitignore` (`*.ann`). Open: a read-only install cannot run these
  tests; moving the writes to `tmp_path` needs care, because `HERE` also locates
  the shipped fixtures `test.tree` and `test64.tree`.

The 2026-09-12 re-review replaced the old checker because it resolved
`maintenances/annoy` as if it were the runtime package and then searched `/` for
shared headers. The new checker discovers the wide repository explicitly and
models the dual compiled architecture.
