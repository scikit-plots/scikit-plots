# History

First dedicated impute maintenance campaign created 2026-09-12. No inherited impute maintenance scaffold existed.

2026-12-04: PR 1084, scikit-learn 1.10. `_base.py` imported `_mode` from `sklearn.utils.fixes` without a fallback; scikit-learn 1.10.0rc1 removes it, so `scikitplot.impute` failed to import. It now uses `scikitplot.utils._fixes._mode`, the same function (compared with scikit-learn 1.9.1's source). Measured (stand-in, Python 3.12): `import scikitplot.impute._base` fails on main with 1.10.0rc1 and works here on 1.6.1, 1.9.1 and 1.10.0rc1; the non-Annoy impute tests give the same results on both trees (the 102 failures are the stand-in's missing compiled `scikitplot.annoy`). New test: `_base._mode is _fixes._mode`. Found by a static scan of every private scikit-learn import in `scikitplot` against the 1.6.1, 1.9.1 and 1.10.0rc1 wheels: no other unguarded import is missing in that range. Tracker: fingerprint drift is pre-existing on main; not blessed.
