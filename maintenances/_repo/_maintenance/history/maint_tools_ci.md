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

## 2026-12-06 (PR 1122): job `areas`

The workflow's header had deferred the area checks "until each area's records
are refreshed". After `cexternals/_annoy` was refreshed (it had failed on main
since PR 1070, unseen), all 22 live areas pass, so the deferral ends.
`area_evidence.py check` runs every live area's `check_trackers.py` (areas:
folders with a `MAINTENANCE.json` outside `history/`; three archived checkers
under `history/` no longer apply and are skipped) and fails on a non-zero exit,
a timeout or a missing checker. The checkers need only the standard library
(verified with `python -S`); 22 run in 13 s. On main it reports
`cexternals/_annoy`; on the branch, 22 of 22 pass. Tests: `CheckAllTests`
(3 cases) in `test_area_evidence.py`, on 3.8 and 3.13.

## 2027-01-02: every area with one command, and a faster check

A change of comments only, a rule renamed by Ruff, made the records of 12 areas
stale. Four of them (`cleanprompt`, `datasets`, `levenshtein`, `logging`) were
refused by `area_evidence.py refresh`, because their `EVIDENCE.json` keeps
`lanes`; their fingerprints were set by hand with each area's own function.
Now the tool lets such an area record its fingerprint itself
(`check_trackers.py --update`, which `levenshtein` did not have yet), and
`refresh --stale` does this for every area that does not pass.

A fingerprint still counts comments. Leaving them out would save this step, but
a record would then say "reviewed" about text that nobody reviewed.

`check` ran the 22 checkers one after another. They run side by side now:
8.5 s before, 4.3 to 5.1 s after, on two processors. Tests: `LanesTests`,
`RefreshStaleTests` and two cases of `CheckAllTests`; 14 deliberate mistakes in
`mutations/maint_area_evidence_stale.json`.
