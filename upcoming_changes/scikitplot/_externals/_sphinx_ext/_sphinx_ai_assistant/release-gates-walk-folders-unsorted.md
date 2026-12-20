---
title: "_sphinx_ai_assistant: release gates and their tests walk folders in file-system order"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "PR 1240: the release tooling moved under maintenances/, where check_records.py's walk-order rule applies"
release_note: "not-required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: release gates and their tests walk folders in file-system order

## Summary

13 release-gate modules under
`maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/`
and 12 of their test modules iterate `iterdir()`, `rglob()` or `os.walk()`
results in the order the file system returns them.

## Why it matters

A gate that hashes, lists or picks "the first" file in that order can give a
different result for the same tree on another machine or file system. For a
release gate that is a reproducibility defect in the evidence it produces.

## Current evidence

- `python -B maintenances/_repo/_maintenance/tools/check_records.py`, check
  `walk-order`: 42 findings in 25 files, all recorded in
  `_WALK_ORDER_PENDING` with this note.
- They were not reported before PR 1240 because the rule covers only
  `maintenances/`, and the tooling lived under `scikitplot/` until then.

## Root cause / current understanding

The gates were written without a determinism rule for directory walks. The
move did not change their code (by design: no gate logic changes in a move).

## Expected behavior

Every walk is sorted (`sorted(...)`, or `dirs.sort(); files.sort()` inside
`os.walk`), and `_WALK_ORDER_PENDING` loses these entries.

## Affected paths and ownership

- `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/*.py`
- `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/_maintenance/tests/security/*.py`
- `maintenances/_repo/_maintenance/tools/check_records.py` (`_WALK_ORDER_PENDING`)

## Constraints and non-goals

- Sort only; change no other gate logic.
- A digest or report whose order changes must be found by the gate tests and
  explained in the pull request.

## Verification / acceptance criteria

- `check_records.py` passes with none of these files in `_WALK_ORDER_PENDING`.
- The maintenance tests and every gate mutation spec pass unchanged.
