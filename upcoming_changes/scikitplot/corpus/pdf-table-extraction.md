---
title: "corpus: PDF tables without lines between their columns, and scanned ones, are read as running text"
status: open
kind: "other"
area: "scikitplot/corpus"
discovered_during: "Capability review against current practice, gap probed on main cba9383 (2026-11-24)"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "feature"
towncrier_fragment: ""
---

# corpus: PDF tables without lines between their columns, and scanned ones, are read as running text

## Summary

Since pull request 1551, `PDFReader(tables="lines")` and `"auto"` give a table with drawn lines, or with shaded cells, as a chunk of its own with its header, row numbers and places. Open are: tables whose columns are parted by white space alone (most scientific papers, web pages with lines between the rows only, zebra rows); scanned pages, whose OCR text has no cells; and a merged cell at the side of a table without an outer frame, which is not seen.

## Why it matters

Papers and many reports set their tables without upright lines. In those a number still loses its row and column header.

## Current evidence

- Related code exists: `scikitplot/corpus/_readers/_pdf.py`.
- `python -B maintenances/corpus/_maintenance/tools/pdf_table_check.py programs` finds no table in the styles `row lines only`, `no lines` and `no upright lines`, whichever program draws them.

## Root cause / current understanding

`find_tables` (`_readers/_pdf_tables.py`) takes the columns from lines and shaded cells only. With white space alone, a table, a page set in columns, a list of references and a form look alike, so a rule for them needs measurements of its own.

## Expected behavior

A further value of `tables` that also finds columns by the white space that runs through several rows, with the same chunks as `"lines"`. For scanned pages, the lines of the picture and the words of the OCR engine with their places go the same way.

## Affected paths and ownership

- `scikitplot/corpus/_readers/_pdf_tables.py`
- `scikitplot/corpus/_readers/_pdf.py`
- `scikitplot/corpus/_readers/_image.py` (places of the OCR words)

## Constraints and non-goals

Optional extra, imported lazily; no new base dependency; the same size, time and expansion limits as the existing readers and sources; no network access unless the caller asks for it; the licence of every library and model checked before it becomes a default; deterministic output for the same input and settings.

## Edge cases to cover

- Text in two or three columns, contents pages, lists of references and forms: they must stay text
- Numbers set at their decimal point, so the cells of one column begin at different places
- Wrapped cells, whose lines look like rows
- A header with groups of columns, each over a short line of its own

## Proposed direction

Begin with tables that have a level line above and below them, as LaTeX `booktabs` draws: the lines say where the table is, and only its columns must be found. Measure with `pdf_table_check.py` (three styles of `programs` have no upright lines, and their answer is `none` today) and with real pages that hold no table.

## Verification / acceptance criteria

- The styles `no upright lines` and `row lines only` of `pdf_table_check.py programs` are read right
- Pages without a table give the same text as before

## Documentation impact

User guide and API reference of the submodule; its usage skill.

## Release-note promotion

Required: `scikitplot.corpus` / `feature`, one bullet, when the change lands.
