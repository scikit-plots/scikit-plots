---
title: "_sphinx_ai_assistant: 42 shipped test modules fail collection when the proxy's dependencies are absent"
status: open
kind: "packaging"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: 42 shipped test modules fail collection when the proxy's dependencies are absent

## Summary

On an installed wheel without the HF Spaces proxy's own dependencies, `pytest --pyargs scikitplot._externals._sphinx_ext._sphinx_ai_assistant -o addopts=''` reports 42 collection errors (`ModuleNotFoundError`: `cryptography` 15, `fastapi` 14, `httpx` 9, `starlette` 2, `yaml` 1, `bs4` 1). In a checkout, `test__storage.py::test_b44_hf_factory_is_restored_after_scoped_call` fails without `huggingface_hub` instead of skipping.

## Why it matters

A user running the shipped tests sees dozens of errors for an optional server they do not run, and real failures hide among them.

## Current evidence

- Wheel built from main before PR 1176, collected with `pytest --pyargs ... -o addopts=''`: 49 errors, 7 of them the `RuntimeError` fixed by PR 1176, 42 `ModuleNotFoundError`.
- No extra in `pyproject.toml` installs `fastapi`, `httpx` or `cryptography` for the proxy; it pins them in `_hf_spaces_proxy/requirements.lock`.
- Checked by hand: the counts above, from a wheel built in this environment.

## Root cause / current understanding

Test modules import the proxy's third-party dependencies at module level without a skip when they are missing.

## Expected behavior

Without those dependencies the modules skip with a reason naming the missing package; with them, every test runs as today.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/`

## Constraints and non-goals

In a checkout CI with the proxy's lock installed, no test may start skipping; a skip must be visible in `-rs` output.

## Edge cases to cover

- Only some of the dependencies installed
- The docs checkout
- A dependency present but broken at import

## Proposed direction

One helper in `tests/_paths.py` (or a conftest hook) that turns a missing proxy dependency into a module-level skip, used at each such import; CI keeps a lane with the lock installed and asserts zero skips there.

## Verification / acceptance criteria

- The wheel collection above gives 0 errors
- The checkout suite with the proxy lock installed reports no new skips

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
