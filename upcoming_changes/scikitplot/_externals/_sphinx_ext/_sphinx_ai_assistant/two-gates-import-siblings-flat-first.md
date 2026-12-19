---
title: "_sphinx_ai_assistant: two release gates still import their siblings flat first, and the sweep misses that form"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Verify-then-reread fix in the release gates, checked on main 0fb37ef1 (2026-12-19)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "fix"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: two release gates still import their siblings flat first, and the sweep misses that form

## Summary

`security/rebridge_archive_merkle_authority.py` and `security/govern_archive_merkle_log_authority.py` try `import continue_archive_merkle_authority as run166` (and siblings) first and fall back to `from . import ...` on `ImportError`. PR 1211 removed the relative-first fallbacks from every other gate; this reversed form survived because `sweep_static.py --fail-on import-fallback-by-exception` does not recognize it.

## Why it matters

Where the `security/` folder is on `sys.path` (a test run, a shell in that folder, a stray `PYTHONPATH`), the flat import succeeds, and the sibling gate loads a second time under a top-level name with its own module state and its own error class: an `except run166.SomeError` then misses the error the package copy raises.

## Current evidence

- `grep -n "except ImportError:  # canonical package import" scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/*.py` lists the two files.
- `python -B tools/maint_tools/sweep_static.py --list import-fallback-by-exception` lists no site in `security/`.

## Root cause / current understanding

The sweep's pattern matches a relative import retried absolute, not an absolute import retried relative.

## Expected behavior

Both gates import their siblings with `from . import ...` only, and the sweep flags a fallback in either order.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/`
- `tools/maint_tools/sweep_static.py`

## Constraints and non-goals

The gates run only through `gate.py`, so the relative import always resolves; no flat mode is kept.

## Edge cases to cover

- A sweep fixture with the reversed form, and one with `ModuleNotFoundError`
- The import policy counts after the sweep learns the form

## Proposed direction

Teach the sweep the reversed form (with a fixture), then replace both blocks with relative imports and lower the policy.

## Verification / acceptance criteria

- `sweep_static.py --fail-on import-fallback-by-exception` passes and its new fixture fails on the old pattern
- The two gates' tests pass

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `fix`, one bullet, when the change lands.
