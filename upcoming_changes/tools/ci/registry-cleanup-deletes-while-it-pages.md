---
title: "The Quay and Docker Hub cleanup delete tags while they page through the list"
status: open
kind: "reliability"
area: "tools/ci"
decision: ""
discovered_during: "the GHCR cleanup that left 57 of 157 versions"
release_note: "required"
towncrier_section: "tools.ci"
towncrier_type: "fix"
towncrier_fragment: ""
---

# The Quay and Docker Hub cleanup delete tags while they page through the list

## Summary

Both steps of `ci_docker_registry_cleaner.yml` read one page of 100 tags,
delete from it, and then ask for the next page by its number. The list is
shorter by then, so the tags that moved forward are never looked at.

## Why it matters

With more than 100 tags, a purge or a routine cleanup leaves old tags and
still reports success. There are about 45 tags now, so nothing is skipped yet.

## Current evidence

- Quay: `QPAGE` goes up after the deletions of the page before.
- Docker Hub: `NEXT_URL` is the `next` link, read before the deletions of that
  page and followed after them.
- GHCR had the same order of work. The purge of 2026-12-31 (run 52893112425)
  deleted the 100 versions of page 1, found page 2 empty, and ended green with
  0 errors.
- Read from the code for Quay and Docker Hub; not seen there in a real run.

## Root cause / current understanding

A page is a position in a list, and the deletions change the positions.

## Expected behavior

All pages are read first. Only then is anything deleted.

## Affected paths and ownership

- `.github/workflows/ci_docker_registry_cleaner.yml`, steps
  `cleanup_dockerhub` and `cleanup_quay`

## Constraints and non-goals

Which tags are kept does not change. A dry run still deletes nothing.

## Edge cases to cover

0, 100, 101 and more than 200 tags; a page that cannot be read (nothing is
deleted); a tag that is pushed while the list is read.

## Proposed direction

As in the step `cleanup_ghcr`: collect all pages, then decide, then delete.
`.github/scripts/tests/test_docker_registry_cleaner_ghcr.py` shows how to run
a step against a fake `curl`.

## Verification / acceptance criteria

A test with more than 100 tags for each of the two steps fails before and
passes after the change.

## Documentation impact

none

## Release-note promotion

A `fix` fragment in `tools.ci`.
