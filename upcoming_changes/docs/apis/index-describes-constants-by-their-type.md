---
title: "The API index describes constants with the text of their Python type"
status: open
kind: "docs-contract"
area: "docs/source/_sphinx_ext/sklearn_ext/autoshortsummary.py"
discovered_during: "Search for dead links of the API reference, main e66d794f (2026-12-22)"
release_note: "required"
towncrier_section: "documentation"
towncrier_type: "fix"
towncrier_fragment: ""
---

# The API index describes constants with the text of their Python type

## Summary

In the table of `apis/index.html` at least 42 constants and type aliases carry the first line of `int`, `tuple`, `frozenset`, `list` or `float` as their description.

## Why it matters

The description column is what the search of the table reads. `scikitplot.logging.DEBUG` says "int([x]) -> integer", `scikitplot.stats.gaussian_fwhm_to_sigma` "Convert a string or number to a floating point number, if possible.": wrong for the reader, and the real words cannot be found.

## Current evidence

- Pages built from main `e66d794f` with Sphinx 9.1.1: 21 rows "int([x])", 12 "Built-in immutable sequence.", 5 "frozenset()", 2 "Built-in mutable sequence.", 2 "Convert a string or number …"; the live index of the same commit shows the same.
- `scikitplot/corpus/_types.py` has a `#:` comment for each alias, for example "Zero-based character offset within a source document."; neither the index nor the page of `CharOffset` shows it.

## Root cause / current understanding

An instance has no docstring of its own, so `getdoc` returns that of its type. The `#:` comment is only found in the module that defines the name; the public name is a re-export, and autodoc looks in the re-exporting module.

## Expected behavior

The index and the page show the `#:` comment of the definition. A constant without one shows its value or nothing, never the text of its type.

## Affected paths and ownership

- `docs/source/_sphinx_ext/sklearn_ext/autoshortsummary.py`
- `docs/source/_sphinx_ext/skplt_ext/autodoc_extension.py`

## Constraints and non-goals

An instance with a docstring of its own (`scikitplot.stats.tweedie`) keeps it.

## Edge cases to cover

- A re-export over two modules, a renamed re-export, a constant defined in a loop or compiled module

## Proposed direction

Resolve the definition by following the imports in the source (`_static_coverage.py` reads them already), take the comment with `sphinx.pycode.ModuleAnalyzer`, and drop a docstring that is the type's.

## Verification / acceptance criteria

- No row of the built index starts with the docstring of a built-in type
- `CharOffset` shows its own comment on the index and on its page

## Documentation impact

The index and the pages of constants.

## Release-note promotion

Required: readers see it.
