---
title: "orient.py reports no next id for corpus findings"
status: open
kind: "reliability"
area: "tools/maint_tools"
discovered_during: "Session start from the 2026-11-23 handoff"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# orient.py reports no next id for corpus findings

## Summary

`python -B maintenances/_repo/_maintenance/tools/orient.py` lists no
`corpus` area under "areas with findings", although corpus findings run to
CX-55. The stale pull request number this note also covered is fixed: the
template line reads `auto`, and a fixed number is checked against the
merged commit subjects and the highest known number (`pr_checks`).

## Why it matters

`.claude/init` tells every session to start from `orient.py`. A session
has to search the ledger by hand for the next CX id (risk of reusing one).

## Current evidence

- `maintenances/corpus/REVIEW.json` has no `findings` key (keys:
  `schema_version`, `subsystem`, `lanes`, `release_gates`); CX ids exist
  only in `maintenances/corpus/todo/todo.md`, its history and
  `upcoming_changes/` notes. `orient.py` counts ids from `REVIEW.json` only.
- A free scan for `WORD-NN` tokens is not an option: the records also hold
  `UTF-8`, `SHA-256`, round labels (`R6-`) and lesson ids of other areas.
- The corpus contract check rejects nothing extra in `MAINTENANCE.json`,
  and its fingerprint covers only `scikitplot/corpus`.

## Expected behavior

`orient.py` reports the next free id for every series, wherever the area
records it.

## Affected paths and ownership

`maintenances/_repo/_maintenance/tools/orient.py`,
`maintenances/corpus/MAINTENANCE.json`. Owner: `maintenances/_repo`.

## Constraints and non-goals

Generators must not import the installed package (lesson CI-12).

## Edge cases to cover

Ids found in both `REVIEW.json` and notes (take the maximum); a series
declared by two areas; a malformed declaration; padding kept as written.

## Proposed direction

An area declares its id series in `MAINTENANCE.json`
(`"finding_id_series": ["CX-"]`); `orient.py` counts those prefixes only,
in every Markdown record under `maintenances/` and `upcoming_changes/`.

## Verification / acceptance criteria

`orient.py` prints for `corpus` the id after the highest one recorded
(the highest on `main` at eace4b2 is CX-55); tests for each edge case.
Write no future id in a record: a declared series counts it as used.

## Documentation impact

None beyond `orient.py`'s docstring.

## Release-note promotion

Not required (maintenance tooling).
