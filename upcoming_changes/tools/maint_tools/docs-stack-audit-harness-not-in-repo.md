---
title: "The page-by-page crawl of the docs stack is not in the repository"
status: open
kind: "reliability"
area: "tools/maint_tools"
discovered_during: "page-by-page audit of the docs stack in a real browser (2026-12-22)"
release_note: "not-required"
towncrier_section: "tools.maint_tools"
towncrier_type: "other"
towncrier_fragment: ""
---

# The page-by-page crawl of the docs stack is not in the repository

## Summary

`tools/maint_tools/docs_stack_ui.py` performs what readers do, on the pages its cases name. The
other half of the audit of 2026-12-22 is still missing: a crawl that opens **every** page of the
three built sites at four sizes (360, 768, 1280 and 1920 px), with light and dark colours, and
reports script errors, broken links and pictures, parts outside the window, and what axe-core
finds.

## Expected behavior

`docs_stack_ui.py crawl --html OUT [--json]` uses the same built sites and the same stack. Findings
are grouped by cause, because one theme problem appears on every page. The weekly workflow runs it.

## Constraints and non-goals

- axe-core is a pinned development tool of the workflow, not a dependency and not vendored.
- Findings that exist today are listed once, and the list only shrinks.

## Verification / acceptance criteria

It reports the contrast, target and heading findings of `accessibility-of-learn-pages.md`.
