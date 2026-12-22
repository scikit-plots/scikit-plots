---
title: "docs_stack_status: the main documentation is not reported"
status: open
kind: "reliability"
area: "tools/maint_tools"
discovered_during: "audit of the docs stack (2026-12-22)"
release_note: "not-required"
towncrier_section: "tools.maint_tools"
towncrier_type: "other"
towncrier_fragment: ""
---

# docs_stack_status: the main documentation is not reported

## Summary

`tools/maint_tools/docs_stack_status.py` compares the Space, the template and learn with `main`.
The main documentation (https://scikit-plots.github.io/dev/) is a fourth consumer and is missing.
It is published only when a maintainer starts the CircleCI pipeline by hand with
`run_docs_build: true`, so it falls behind without anybody noticing.

## Current evidence

On 2026-12-22 the published pages were built from `a49dcf8` of 12 December, more than 100 commits
behind `main`. Readers therefore still met defects that had been repaired days before.

## Expected behavior

The status has a row for the main documentation: the commit it was built from, how far it is
behind for the extension paths and `docs/source/conf.py`, and the button that rebuilds it. The
commit is read from the published site or from the commit message of the `gh-pages` branch.

## Edge cases to cover

The branch or the message is missing; a build of a release instead of `dev`; a commit that is no
longer in the history.

## Verification / acceptance criteria

The row shows the right commit against a recorded answer, and "unknown" with its reason when the
answer cannot be read.
