---
title: "corpus: only Markdown, reST and Office files know the chapters of their text"
status: open
kind: "other"
area: "scikitplot/corpus"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "feature"
towncrier_fragment: ""
---

# corpus: only Markdown, reST and Office files know the chapters of their text

## Summary

Since pull request 1553, `SectionRetriever` walks through the sections of documents whose pieces have a `heading_path`, by rule, and each hit names its way. Open are: `HTMLReader` gives a heading as a piece of its own and the text below it does not know it; the PDF and ALTO readers give no headings; no model that chooses the sections is included, only the place for one (`choose`).

## Why it matters

Web pages, PDF reports and scanned books can be long, and for them the walk has no way and falls back to the search by words. By rule, the walk finds the right section about as often as the search by words when the answer is short and less often when it is longer (30 questions, the same amount of text, the table is in the user guide), so a model has to show that it is worth its cost.

## Current evidence

- `grep -rEil 'heading_path' scikitplot/corpus/_readers/_html.py --include=*.py` (tests and vendored code excluded) finds nothing.
- `grep -rEil 'heading_path' scikitplot/corpus/_readers/_pdf.py --include=*.py` (tests and vendored code excluded) finds nothing.

## Root cause / current understanding

The readers yield one piece for each element or page and keep no open headings. For `choose`, no model was tried.

## Expected behavior

HTML, PDF outlines and ALTO record `heading_path`, `heading_starts` and `section_level` as `StructureChunker` does, so the walk works without a change. A chooser that asks a model, with a limit for its calls, is measured with `section_walk_benchmark.py` against the rule and against the search by words.

## Affected paths and ownership

- `scikitplot/corpus/_readers/_html.py`
- `scikitplot/corpus/_readers/_pdf.py`
- `scikitplot/corpus/_readers/_alto.py`

## Constraints and non-goals

Optional extra, imported lazily; no new base dependency; the same size, time and expansion limits as the existing readers and sources; no network access unless the caller asks for it; the licence of every library and model checked before it becomes a default; deterministic output for the same input and settings.

## Edge cases to cover

- A page whose headings stand in menus and footers
- A PDF whose outline points to pages, not to places in the text
- `OfficeReader` records no `heading_starts`, so two neighbouring sections with the same title are one

## Proposed direction

HTML first: keep the open headings while the page is read, as `OfficeReader._sections` does. Each format is a pull request of its own.

## Verification / acceptance criteria

- The text below an `h2` of a web page has the titles of its `h1` and `h2` as `heading_path`
- A chooser with a model finds more of the 30 questions than the rule with the same amount of text, or it is not added

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.corpus` / `feature`, one bullet, when the change lands.
