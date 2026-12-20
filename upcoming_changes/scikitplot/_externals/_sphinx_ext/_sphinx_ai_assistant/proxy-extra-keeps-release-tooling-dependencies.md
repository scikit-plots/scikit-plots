---
title: "_sphinx_ai_assistant: the proxy extra still installs what only the release tooling needed"
status: open
kind: "packaging"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "PR 1240: the release tooling left the shipped proxy folder"
release_note: "required"
towncrier_section: "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
towncrier_type: "other"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the proxy extra still installs what only the release tooling needed

## Summary

`scikit-plots-sphinx-ext[proxy]` (`libs/_tools/registry.py`) lists
`cryptography` and `tomli; python_version < "3.11"`, with the comment "The
release tooling reads TOML". Since PR 1240 the release tooling is not in the
distribution, and no shipped module imports either package.

## Why it matters

Every install of the extra pulls in a package it does not use.

## Current evidence

- `grep -rlnE "^\s*(import|from) (cryptography|tomllib|tomli)\b" scikitplot/_externals/_sphinx_ext`
  outside `tests/`: no match.
- Runtime tests still import `cryptography` (for example
  `tests/_integration/test_chat_authority.py`), and
  `tests/_optional.py:OPTIONAL_IMPORTS` must equal the extras' import names
  (`tests/_architecture/test_optional_imports.py`).

## Root cause / current understanding

The extra was written while the gates shipped with the library.

## Expected behavior

The `proxy` extra lists only what the shipped proxy imports; `cryptography`
stays a test requirement (`test_requires`), and `OPTIONAL_IMPORTS` treats a
test-only package the way the tests that use it expect.

## Constraints and non-goals

- Removing a package from a published extra is a packaging change: say so in
  the release note.

## Verification / acceptance criteria

- `python -m libs._tools check` passes; `test_optional_imports.py` passes.
- An install of the extra without `cryptography` imports every shipped module.
