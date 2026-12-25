---
title: "_sphinx_ai_assistant: nobody can tell which commit the service runs"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of the check before sending and of #1466 (2026-12-25)"
release_note: "not-required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: nobody can tell which commit the service runs

## Summary

The guide for the tests asks to compare `source_commit` in the answer of `GET /health` with the commit that was deployed. The service does not send it.

## Why it matters

After a deploy the check "is the repair live?" cannot be made. A fault that is repaired on `main` and still seen on a site is looked for in the wrong place.

## Current evidence

- `git grep source_commit`: only `maintenances/_externals/_sphinx_ext/_notes/UI_TESTING.md`, the table of the live checks, and tools that have nothing to do with the service.
- `health` in `_hf_spaces_proxy/_space/_server.py` answers `status` and `version`. The version is written by hand.
- `ci_hf_space_deploy.yml` waits until `/health` answers. It does not look at what answers, so an old copy that still runs passes.

## Root cause / current understanding

Verified: the deploy does not hand the commit to the service.

## Expected behavior

`/health` names the commit, and the deploy is done when the new one answers.

## Affected paths and ownership

- `_hf_spaces_proxy/_space/_server.py`: `health`
- `.github/workflows/ci_hf_space_deploy.yml`
- `UI_TESTING.md`

## Constraints and non-goals

The repository is public, so its commit is no secret. No other detail of the service becomes public.

## Edge cases to cover

A service that was started by hand has no commit and says so.

## Proposed direction

The deploy writes the commit into a file that it uploads with the code. `health` reads it once at the start.

## Verification / acceptance criteria

A test of `health` with and without the file. The deploy fails when the old commit answers until the time is over.

## Release-note promotion

None.
