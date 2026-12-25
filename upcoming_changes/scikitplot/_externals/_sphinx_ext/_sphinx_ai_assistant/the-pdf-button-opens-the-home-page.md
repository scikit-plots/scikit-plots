---
title: "_sphinx_ai_assistant: 'Open the prepared PDF' opens the home page"
status: open
kind: "bug"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "review of the check before sending and of #1466 (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: 'Open the prepared PDF' opens the home page

## Summary

On the main site and on Learn the PDF button promises "Open the prepared PDF in a new tab" and opens the home page of the site.

## Why it matters

A reader who wants to keep a page gets nothing, and does not learn that **Print** would do it.

## Current evidence

- `docs/source/conf.py` here, and `docs/source/conf.py` in `learn`: `ai_assistant_pdf_export_url = f"{html_baseurl}"`.
- A small site with this line, Chrome, 2026-12-25: the button opens `https://docs.example.org/en/latest/`.
- Neither site builds a PDF. Learn's `.readthedocs.yaml` has `formats: []`.

## Root cause / current understanding

Verified: `_resolvePdfTarget` takes a configured address before it looks for a PDF of the site, and nothing checks that the address leads to one.

## Expected behavior

Without a PDF the button prints the page. An address that is the site itself is told at build time.

## Affected paths and ownership

- `docs/source/conf.py` here and in `learn`: the line goes
- `__init__.py` of the extension: one warning
- `_example_conf.py`, when it shows such a line

## Constraints and non-goals

An address with a placeholder, or without `.pdf` at its end (Read the Docs has `/_/downloads/en/latest/pdf/`), stays allowed.

## Edge cases to cover

`html_baseurl` with and without a slash at its end, and empty.

## Proposed direction

First the two lines, which repair both sites. Then the warning.

## Verification / acceptance criteria

A browser case on the test site `main`: without a PDF the button says that it prints, and prints.

## Release-note promotion

One fragment, type `fix`.
