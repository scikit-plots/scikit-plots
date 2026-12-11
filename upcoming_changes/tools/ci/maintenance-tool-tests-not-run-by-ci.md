---
title: "Two maintenance test folders take over a minute each in CI"
status: open
kind: "performance"
area: "tools"
discovered_during: "Real-life probe on main cba9383 (2026-11-24)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# Two maintenance test folders take over a minute each in CI

## Summary

Every `maintenances/**/_maintenance/tests` folder now runs on each pull
request and push to `main`, one matrix job per folder
(`.github/workflows/pr_check_records.yml`, job `area-tests`). The part of
this note still open is speed: the note asked for under a minute, and two
folders take about two minutes each, so the job's wall time is set by them.

## Why it matters

The matrix finishes when its slowest job does; every pull request waits
about two and a half minutes for maintenance checks that are otherwise done
in under a minute.

## Current evidence

Python 3.13, only pytest installed, `-c /dev/null`, no bytecode, two folders
at a time on a two-core machine:

- `maintenances/cleanprompt/_maintenance/tests`: 105 tests, 142 s
- `maintenances/_build_utils/_maintenance/tests`: 51 tests, 105 s
- next: `_repo` 53 s, `datasets` 50 s, `visualkeras` 42 s, `cython` 38 s;
  the other 15 folders take under 35 s each.

## Root cause / current understanding

Not measured yet. Find the slowest tests of each folder with
`--durations=10` and see whether they rerun a subprocess, a whole-tree scan
or a build-free import of a large module that a fixture could share.

## Expected behavior

Every maintenance test folder finishes in under a minute in CI, with the same
tests and the same coverage.

## Affected paths and ownership

- `maintenances/cleanprompt/_maintenance/tests`
- `maintenances/_build_utils/_maintenance/tests`

## Constraints and non-goals

No test is deleted or skipped to gain time; shared setup moves into a fixture
of wider scope, or a repeated whole-tree scan is done once.

## Edge cases to cover

- A test that is slow only on the first run (a cache it fills)

## Proposed direction

Profile with `--durations=10`, then share the slow setup.

## Verification / acceptance criteria

- Both folders under 60 s on Python 3.13 with only pytest installed, the same
  number of tests passing.

## Documentation impact

none

## Release-note promotion

Not required (no shipped behaviour changes).
