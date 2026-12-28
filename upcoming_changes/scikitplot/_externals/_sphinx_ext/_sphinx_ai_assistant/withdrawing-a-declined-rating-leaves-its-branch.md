---
title: "_sphinx_ai_assistant: withdrawing a declined rating leaves its text on the review branch"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "pull request #1557"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: withdrawing a declined rating leaves its text on the review branch

## Summary

A maintainer closes the review of a rating without a merge. The reader then withdraws the rating. The service deletes its own copy and answers `withdrawn`, but does not ask the repository to remove the review branch, where the text is too.

## Why it matters

The reader is told that the rating is withdrawn, and its question and answer can still be read in the public repository.

## Current evidence

`main` at `b4e36005`. The real routes with the ledger in memory and the stand-in for the repository from `tests/_hf_spaces_proxy/_space/_cases/server/review_changes.py`. How often did `DELETE` ask the repository to close the review and remove its branch?

| Review | Rating | Contribution |
|---|---|---|
| open | 1 | 1 |
| closed without a merge | **0** | 1 |

Not tried with a real repository. When the maintainer has deleted the branch while closing, nothing is left there.

## Root cause / current understanding

Verified: `withdraw_feedback_review` in `_server.py` calls `close_feedback_review`, which also removes the branch, only when the review is neither `closed` nor `rejected`. The same route for contributions always asks.

## Expected behavior

A withdrawal of a declined rating removes its branch, as for a contribution. When the repository cannot do it, the answer says so and the receipt stays.

## Affected paths and ownership

- `_hf_spaces_proxy/_space/_server.py`: `withdraw_feedback_review`
- `_hf_spaces_proxy/_space/_utils/_storage.py`: `close_feedback_review`

## Constraints and non-goals

The page needs no change: since #1557 it offers the withdrawal of a declined rating.

## Edge cases to cover

- the branch is gone already
- the repository does not answer: 503, and the receipt stays
- GitHub and Hugging Face

## Proposed direction

Do for ratings what `_withdraw_pending` does for contributions.

## Verification / acceptance criteria

A test like the table above: closed without a merge, `DELETE`, one request to remove the branch.

## Documentation impact

none

## Release-note promotion

One fragment, type `fix`.
