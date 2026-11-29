# History

The previous LIVE_V1 tracker set is preserved under
`history/legacy_live_2026-09-12/`.  It contains useful historical findings and
ADRs, but its executable gate resolved the maintenance directory as though it
were `scikitplot/cython`, producing false inventory drift.  Current status is
defined by `MAINTENANCE.json`, `REVIEW.json`, the live contract tools, and
current evidence.

## 2026-11-29 - records refreshed; probe battery green under one exit rule

The records described the 2026-09-12 partial archive. Four runtime changes
since (#847, #849, #863, #867) left the fingerprint stale, and the checker's
`--update` could never repair it: the drift it repairs was itself one of the
errors that made it refuse. It now refuses only for other errors.

Verified: the suite in the complete checkout gives 1304 passed, 8 skipped on
CPython 3.12 and on CPython 3.13t with the GIL disabled. On 3.13t one test
had failed because it asserted that the host is a standard GIL build; it now
gives the capabilities explicitly. All 29 probes under `_templates/probe/`
run in one loop and exit 0. To get there:

- `probe_res001_budget.py` had been changed (#867) to sleep 0 s against a
  0.01 s deadline, so it could not observe a timeout and always failed. It
  sleeps 1 s against 0.05 s again.
- The repro scripts disagreed on exit codes: `repro_con001.py` exited 1 when
  fixed, `repro_tpl001.py` ended in a traceback when fixed, and four others
  exited 0 whatever they found. Every script now exits 0 when the fixed
  behaviour holds and 1 when the defect is present; the README says so.

The hygiene check now counts only tracked files in a git checkout
(CYTHON-HYG-001), and the three tests that asserted the 2026-09-12 state
(runtime FAIL from bytecode) hold the current contract. The maintenance log
runs the pytest-style contract suite with `python -m pytest`; as a script it
had executed nothing.
