## Task: tools/maint_tools tests run in CI (2026-12-05, PR 1103)

### Context
- No workflow ran `tools/maint_tools/tests` as a suite (two workflows ran
  one file each). Run on main 637d056: 2 failed of 385.
  - `test_cli_policy`: `ruff_ratchet.py` (PR 1099) has a top-level
    `if TYPE_CHECKING:`, which the policy counted as import-time work.
  - `test_run_measured::test_the_peak_is_this_runs_own`: passed alone and
    failed in the full session. Cause, measured: a child's `ru_maxrss` starts
    at the resident size of the process it forks from and survives `exec`;
    `python -c pass` read 15.9 MiB from a small caller and 216.1 MiB from one
    holding 200 MiB. From the command line the caller is small, so recorded
    evidence was raised by at most the caller's size (about 16-20 MiB).
- The 20 `maintenances/*/_maintenance/tests` suites: 14 fail on main, each
  against its recorded inventory or evidence (`tracked_files changed`,
  `evidence run ... stale`, contract `FAIL`/`BLOCKED`): _brand, _build_utils,
  annoy, corpus, datasets, impute, logging, mcp, memmap, mlflow,
  preprocessing, random, seaborn, visualkeras. They need their area records
  refreshed (pending task), not code changes.

### Done
- `run_measured.py`: on POSIX the command forks from a launcher
  (`python -I -S -c _LAUNCHER`) that reaps it and writes its wait status and
  `ru_maxrss` to a pipe; a missing program is refused before starting
  (`FileNotFoundError`, as before); a timed-out run has no peak (the
  launcher ends with it). Windows unchanged.
- `test_cli_policy.py`: `if TYPE_CHECKING:` holding only imports, without
  `else`, is allowed (Rule 175); any other top-level `if` is not.
- `.github/workflows/pr_check_maint_tools.yml`: the suite on every pull
  request, Python 3.8 (ubuntu-24.04) and 3.13, with pytest and ruff only.

### Results Review
- `python -c pass` from a small and from a 200 MiB caller: 11.3 MiB both.
  New test `test_a_large_caller_does_not_raise_the_peak`.
- `tools/maint_tools/tests` in fresh environments (pytest, ruff only): 3.8
  389 passed, 10 skipped; 3.13 390 passed, 9 skipped.
- 7/7 mutations killed (launcher bypassed, missing program, status ignored,
  no process group on timeout; policy: `else` allowed, any body, any `if`).
