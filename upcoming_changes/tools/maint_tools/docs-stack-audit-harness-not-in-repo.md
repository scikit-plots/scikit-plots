---
title: "The real-browser audit of the docs stack is not in the repository"
status: open
kind: "reliability"
area: "tools/maint_tools"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "not-required"
towncrier_section: "tools.maint_tools"
towncrier_type: "other"
towncrier_fragment: ""
---

# The real-browser audit of the docs stack is not in the repository

## Summary

The findings of 2026-12-22 came from scripts in a scratch folder: a crawl of every page at
four sizes with axe-core, and flows that use the nine studios, the Assistant and Feedback
against the real proxy and a fake provider. Engineering Rule 173 asks for such helpers in the
repository. They found data loss and dead ends that 3,000 unit tests did not.

## Expected behavior

`tools/maint_tools/docs_stack_audit.py` (`crawl`, `studios`, `assistant`, `feedback`, `--json`)
builds the sites, starts the proxy with a fake provider and a fake GitHub, and prints the
findings. It is run weekly and on request by a workflow, not on every pull request.

## Constraints and non-goals

- **The proxy must have no route to the internet.** On 2026-12-22 the scratch version's
  feedback service tried to create a branch on the real GitHub (refused with 403, nothing was
  written). The helper sets an unusable outbound proxy and a fake GitHub address and checks both
  before it starts.
- No provider key, no paid request.
- Playwright and axe-core are pinned development tools of the workflow, not dependencies.

## Edge cases to cover

A fake provider for each failure: retired model, no credit, cut reply, reasoning only, slow.

## Verification / acceptance criteria

Run on commit `975fb8e1` it reports the findings listed in the notes discovered during this
audit.
