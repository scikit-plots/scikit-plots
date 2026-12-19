---
title: "_sphinx_ai_assistant: nine release-gate commands compute a result and discard it"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main 306d67b4 (2026-12-19)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: nine release-gate commands compute a result and discard it

## Summary

In nine `security/` gates the command-line `main()` assigns the verification result (`result`, `out`, `verified`) and never uses it: the operator sees only a `logger.info("... completed")` line. Two non-CLI functions also compute a value they never use (`probe` in `preserve_archive_merkle_rebridge.py`, `expected_view_sha` in `witness_archive_health.py`).

## Why it matters

A release operator cannot see, keep or pipe what the gate verified; and an unused `expected_view_sha` may be a check that was meant to compare and does not.

## Current evidence

- `ruff check --isolated --select F841` on `_hf_spaces_proxy/security/` reports the nine `main()` sites and the two helpers, on main after PR 1211.
- `verify_archive_merkle_transparency.main` assigns `anchor_merkle_transparency(...)`, which returns the verified history summary, then logs only `Archive Merkle transparency %s completed`.
- Checked by hand: each of the eleven assignments and the value each `main()` returns (`0`, after one log line).

## Root cause / current understanding

The files arrived with the results unused (PR 980); no test checks a gate's standard output.

## Expected behavior

Each gate writes its result as one canonical JSON document on standard output (logs stay on standard error), and each helper either uses its computed value in a check or does not compute it.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/`

## Constraints and non-goals

Gates must stay fail-closed; standard output becomes a contract, so document it in each guide.

## Edge cases to cover

- A gate whose result holds no secret but large paths
- A result that is not JSON-serializable
- `expected_view_sha` deciding a real check: decide from the guide what it must equal

## Proposed direction

Read each `expected_view_sha` and `probe` against its guide first (a missing check is a security fix); then make `main()` print the result with `json.dumps(..., sort_keys=True)` and test it.

## Verification / acceptance criteria

- `ruff --select F841` clean on `security/`
- A test per gate reads its JSON result from standard output

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
