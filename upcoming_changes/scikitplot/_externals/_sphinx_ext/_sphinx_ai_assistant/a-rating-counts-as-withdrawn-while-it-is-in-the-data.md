---
title: "_sphinx_ai_assistant: a merged rating counts as withdrawn while its file is still in the data"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "pull request #1557"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: a merged rating counts as withdrawn while its file is still in the data

## Summary

A reader withdraws a merged rating, and the repository cannot remove its file at that moment. The service still answers `withdrawn` and notes the rating as withdrawn. A second try does nothing.

## Why it matters

The text stays in the training data, and nobody can remove it with the receipt any more.

## Current evidence

`main` at `b4e36005`. The real routes with the ledger in memory; the stand-in for the repository answers `{"hf-primary": "degraded"}` to `remove_current_view`.

1. `DELETE /v1/feedback/review/{id}`: 202, `status: withdrawn`, `currentViewRemoval: {"hf-primary": "degraded"}`.
2. The same `DELETE` again: 200, `withdrawn`. The repository is not asked a second time.

## Root cause / current understanding

Verified: `withdraw_feedback_review` in `_server.py` calls `mark_withdrawn` whatever `remove_current_view` answered. For a contribution, `_withdraw_merged` stops when the first repository says `degraded`; its route answers 503 and the receipt stays (read, not run).

## Expected behavior

As for a contribution: 503, the receipt stays, and the next try asks the repository again.

## Affected paths and ownership

- `_hf_spaces_proxy/_space/_server.py`: `withdraw_feedback_review`

## Constraints and non-goals

Since #1557 the page tells the reader when the text could not be removed, and to ask the maintainers. That stays right for a mirror that fails.

## Edge cases to cover

- only a mirror fails
- the file is gone already
- the second try works

## Proposed direction

Use the way of the contributions: state `withdrawal_uncertain` until the first repository has confirmed.

## Verification / acceptance criteria

A test: `degraded` gives 503 and keeps the receipt, and the next `DELETE` asks the repository again and gives 202.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
