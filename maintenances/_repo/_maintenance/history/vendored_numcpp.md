## Task: NumCpp 2.18.0, a reproducible `numcpp` target (2026-12-04, PR 1089)

### Context
- Next target after `aac` (PR 1087) and `aae` (PR 1088); see
  `vendored_copies.md`. Pinned: commit 3bbce083 (2.16.0); latest release
  Version_2.18.0 (ffbb1638).
- `vendor_check.py repro numcpp` on main: the target dropped the empty
  `_numcpp/__init__.py` (installed as a package) and two comments whose
  non-UTF-8 bytes had been blanked by hand; its lock never verified, because
  NumCpp ships CRLF files (182 in 2.18.0) and git stores LF, so a hash taken
  before the commit cannot match a checkout.

### Done
- `vendor_repo.sh -L/--lf-line-endings`: CRLF and lone CR to LF in every text
  file (a file with a NUL byte is left alone; `.git` skipped), in the full
  flow, `--update-hash` and maintenance-only mode; ignored under `--check`.
  Tests: `tools/maint_tools/tests/test_vendor_repo.py` (fail on main's script).
- `vendor_check.py tidy DIR`: the two text rules this repository's hooks
  enforce (U+FFFD becomes a space; one final newline). 2.18.0 carries U+FFFD
  where main had blanked the bytes by hand: same text now, by the target.
- `numcpp` target: `Version_2.18.0`, `-L`, then the empty `__init__.py`, `tidy`
  and `--update-hash`. 2.18.0 has no `develop/` folder:
  `--src-subdirs include` only, and `scikitplot/meson.build` loses the
  `_numcpp_develop_*` definitions (every use was commented out; meson refuses
  an include directory that does not exist).

### Results Review
- `verify_vendor.py`: passes. `vendor_check.py repro numcpp` on the branch's
  commit: noise only (exit 0).
- Complete build (CPython 3.13, scikit-learn 1.9.1): `scikitplot.nc._version`
  reports NumCpp 2.16.0 on main and 2.18.0 on the branch; `scikitplot.nc` and
  `scikitplot.cexternals` suites 383 passed, 28 skipped on both, and the same
  32 tests fail on both (`_astropy/stats`: biweight, circstats, funcs,
  sigma_clipping; for the astropy round).
