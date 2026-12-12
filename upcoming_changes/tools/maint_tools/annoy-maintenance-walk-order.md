---
title: "Three cexternals/_annoy maintenance scripts depend on the file system's listing order"
status: blocked
kind: "reliability"
area: "maintenances/cexternals/_annoy"
discovered_during: "check_records.py walk-order check (PR 1154)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# Three cexternals/_annoy maintenance scripts depend on the file system's listing order

## Summary

`check_records.py` (check `walk-order`) requires every maintenance script to
sort its directory walks. Every other area was fixed; these three files are
listed in `_WALK_ORDER_PENDING` instead, because any edit to a `.py` file
under `maintenances/cexternals/_annoy/_maintenance/` changes the input digest
of the area's recorded native evidence (Meson build with run-time dispatch,
downstream runtime), which cannot be re-recorded without a native build.

## Why it matters

`hygiene` and `walk` report the first symlink or generated artifact they meet
in directory order, and `handoff_checks` reads the checkpoint notes in
directory order, so the same tree can give a different first error on
another machine.

## Current evidence

`python -B maintenances/_repo/_maintenance/tools/check_records.py` lists, as
pending:

- `maintenances/cexternals/_annoy/_maintenance/maintenance.py`: two `os.walk`
  loops (one sorts `dirs` but not the file names) and one `glob`
- `maintenances/cexternals/_annoy/_maintenance/tests/test_contract.py`: two
  `rglob` (dict comprehensions compared for equality; harmless, but the rule
  has no exceptions)
- `maintenances/cexternals/_annoy/_maintenance/tools/bench_kernels.py`: one
  `iterdir`

## Expected behavior

Each walk sorted (`sorted(...)`; an `os.walk` loop starts with
`dirs.sort()` and `files.sort()`), the three entries removed from
`_WALK_ORDER_PENDING`, and the area's evidence re-recorded in the same pull
request.

## Affected paths and ownership

- `maintenances/cexternals/_annoy/_maintenance/maintenance.py`
- `maintenances/cexternals/_annoy/_maintenance/tests/test_contract.py`
- `maintenances/cexternals/_annoy/_maintenance/tools/bench_kernels.py`
- `maintenances/_repo/_maintenance/tools/check_records.py` (`_WALK_ORDER_PENDING`)

## Constraints and non-goals

Never edit `EVIDENCE.json`'s digest by hand: re-record the gates.

## Edge cases to cover

- `walk` already sorts `dirs`; add `names.sort()` without sorting `dirs`
  twice.

## Proposed direction

Do it with the next change that re-records the area's native evidence.
Since PR 1164, `tools/maint_tools/area_evidence.py refresh cexternals/_annoy`
re-records this area's evidence (its `input_digest` layout) without typing a
digest, so the remaining blocker is only that a maintainer runs it. Two other
notes wait for the same refresh and can share it:
`upcoming_changes/build/release/sdist-version-py-installed-twice.md` and
`upcoming_changes/build/release/wheel-before-test-hides-install-failures.md`.

## Verification / acceptance criteria

- `check_records.py` passes with `_WALK_ORDER_PENDING` empty.
- `tools/maint_tools/area_evidence.py check` reports `cexternals/_annoy` PASS.

## Documentation impact

none

## Release-note promotion

Not required (maintenance tooling).
