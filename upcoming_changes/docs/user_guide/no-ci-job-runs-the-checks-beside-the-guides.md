---
title: "docs/user_guide: no CI job runs the checks beside the guides"
status: open
kind: "reliability"
area: "docs/source/user_guide"
discovered_during: "review of the docs stack (December 2026)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# docs/user_guide: no CI job runs the checks beside the guides

## Summary

Beside 21 user guides lies a test file that checks that every page is linked, every name exists and every package has a guide. No CI job runs them.

## Why it matters

A guide can fall behind the code, or break, and nobody hears of it.

## Current evidence

- `git ls-files 'docs/source/user_guide/**/test_*.py'`: 21 files. `git grep user_guide .github/workflows`: nothing.
- `pytest.ini` leaves `docs` out (`norecursedirs`).
- Run by hand on 2026-12-23, the guide of the Sphinx extensions failed in three of five checks: `_sphinx_rawfiles` has no page.

## Root cause / current understanding

Verified: the files were written to be run by hand.

## Expected behavior

A pull request that breaks a guide is red.

## Affected paths and ownership

- the workflow *Maintenance helpers*
- `docs/source/user_guide/_externals/_sphinx_ext/`: a page for `_sphinx_rawfiles`

## Constraints and non-goals

`_sphinx_rawfiles` stays: its removal was put off by the maintainer (`DESIGN.md`, 2026-12-24). So it needs a page.

## Edge cases to cover

Checks that need the built package skip themselves where it is not built, and do not stop the ones that only read text.

## Proposed direction

#1406 had a working step for it, about three seconds for all files. It also removed `_sphinx_rawfiles`, and was closed when that was put off. Take the step without the removal.

## Verification / acceptance criteria

The step fails when a page is taken out of an index, and passes on `main`.

## Release-note promotion

None.
