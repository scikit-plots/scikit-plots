# Verification

Use these lanes independently:

1. `python -B maintenances/logging/_maintenance/check_trackers.py --json`
2. `python -B -m pytest maintenances/logging/_maintenance/tests -q -p no:cacheprovider`
3. Native focused suite: `python -B -m pytest scikitplot/logging/tests/test__logging.py -q`
4. CLI interoperability: the focused suite in a stand-in that also contains `scikitplot._cli`, so the CLI handler test runs instead of skipping.
5. Public package probes for `__all__`, `getLogger`/`getLevelName`, `dir()`, and import safety.
6. Direct probes for ERR/ENV/HDL/CLI/CALL/ATTR/FMT findings: `tools/probe_runtime.py`.
7. Complete package aliases, processes, notebooks, redirected streams, and platform matrix.

A stand-in PASS for lane 4 cannot replace lane 3. A test suite that asserts defective behavior cannot close its corresponding finding.
