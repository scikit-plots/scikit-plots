---
title: "cibuildwheel before-test hides failures to install the test requirements"
status: blocked
kind: "reliability"
area: "build/release"
decision: "Do the tests of a wheel install only what they use, or everything as today?"
discovered_during: "pyproject.toml cibuildwheel review (PR 1167 follow-up)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# cibuildwheel before-test hides failures to install the test requirements

## Summary

`[tool.cibuildwheel] before-test` installs `requirements/test.txt`, falls back
to `requirements/test_nogil.txt`, and if both fail only prints a
failure message, so the step always succeeds. The unused alternative
`tools/wheels/setup_test_deps.py` ends in `except: pass` and hides failures
the same way.

## Why it matters

The wheel's test command (`tools/wheels/cibw_test_command.sh`) never runs
pytest: it imports the package, checks the license and runs
`check_cpu_isa.py binary`. So every wheel job spends time installing a large
test set it does not use, and an install failure is invisible. If pytest is
ever added to the test command, a missing test dependency would surface as a
confusing import error instead of an install error.

## Current evidence

- `pyproject.toml`, `[tool.cibuildwheel] before-test`: chain ending in
  `|| echo` of a failure message.
- `tools/wheels/cibw_test_command.sh`: no pytest call.
- `tools/wheels/setup_test_deps.py`: picks the file by free-threaded Python,
  then `except: pass`.

## Root cause / current understanding

The fallback was added so wheels for interpreters without wheels of some test
packages (PyPy, prerelease CPython, free-threaded) still build; making it fail
loudly without trimming the list could break those rows.

## Expected behavior

`before-test` installs what the test command needs and fails visibly when that
install fails, on every matrix row.

## Affected paths and ownership

- `pyproject.toml` (`[tool.cibuildwheel] before-test`)
- `tools/wheels/setup_test_deps.py`, `tools/wheels/cibw_test_command.sh`
- `pyproject.toml` is an input of `cexternals/_annoy`'s evidence digest.

## Constraints and non-goals

- Maintainer decision needed between:
  (a) install only what `cibw_test_command.sh` uses, and fail visibly; or
  (b) keep the full install, choose the file deterministically
  (`sysconfig.get_config_var('Py_GIL_DISABLED')`), and fail visibly.
- Re-record `cexternals/_annoy`'s evidence in the same pull request.
- Keep the old chain as commented legacy.

## Edge cases to cover

PyPy, cp315 prerelease, cp314t free-threaded, musllinux, win_arm64, Pyodide
(has its own `before-test`).

## Proposed direction

Decide (a) or (b); implement in one place (`setup_test_deps.py` with
`check=True`, or a direct `pip install -r`), and run the full `[wheel build]`
matrix before merge.

## Verification / acceptance criteria

- A `[wheel build]` run with every row green.
- A deliberate bad requirement in a branch fails the step on one row.
- `area_evidence.py check` reports `cexternals/_annoy` PASS.

## Documentation impact

none

## Release-note promotion

Not required (CI behaviour only).

Blocked on: the maintainer's choice between (a) and (b), and an annoy
evidence refresh in the same pull request.
