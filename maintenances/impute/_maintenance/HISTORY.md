## 2026-12-05 - records refreshed after PR 1063 and PR 1084

- PR 1063 fixed IMP-ANN-001 (in-tree Annoy import catches ImportError only) and
  IMP-OPT-001 (unused pandas import removed); PR 1084 made `_base.py` use
  `scikitplot.utils._fixes._mode`. Neither refreshed these records, so the
  fingerprint drifted and the contract tests, which assumed the findings
  were still in the tree, failed.
- Re-verified `direct_base_common`: `test__base.py` + `test_common.py`, 47
  passed on CPython 3.10 (scikit-learn 1.6.1), 3.13 and 3.15.0b4 (1.9.1),
  stand-in parent (`evidence/direct-base-common.log`, commands recorded).
- `structural_runtime` now logs the checker's runtime verdict
  (`evidence/structural-runtime.log`): PASS, no findings. Its old log was
  `contract-review.json`, the checker's whole report, which includes this
  gate's own hash and so could never be current; the report is still
  regenerated alongside.
- Contract tests rewritten to plant IMP-ANN-001 and IMP-OPT-001 in a copy; the
  `--update` and foreign-cwd tests run on a copy (the old one ran `--update`
  on the checkout). REVIEW marks both fixed; IMP-BASE-001 stays open.

# History

First dedicated impute maintenance campaign created 2026-09-12. No inherited impute maintenance scaffold existed.

2026-12-04: PR 1084, scikit-learn 1.10. `_base.py` imported `_mode` from `sklearn.utils.fixes` without a fallback; scikit-learn 1.10.0rc1 removes it, so `scikitplot.impute` failed to import. It now uses `scikitplot.utils._fixes._mode`, the same function (compared with scikit-learn 1.9.1's source). Measured (stand-in, Python 3.12): `import scikitplot.impute._base` fails on main with 1.10.0rc1 and works here on 1.6.1, 1.9.1 and 1.10.0rc1; the non-Annoy impute tests give the same results on both trees (the 102 failures are the stand-in's missing compiled `scikitplot.annoy`). New test: `_base._mode is _fixes._mode`. Found by a static scan of every private scikit-learn import in `scikitplot` against the 1.6.1, 1.9.1 and 1.10.0rc1 wheels: no other unguarded import is missing in that range. Tracker: fingerprint drift is pre-existing on main; not blessed.
