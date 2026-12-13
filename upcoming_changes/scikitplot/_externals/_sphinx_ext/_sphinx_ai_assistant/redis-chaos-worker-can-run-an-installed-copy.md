---
title: "_sphinx_ai_assistant: the Redis chaos test's workers can run an installed copy instead of the code under test"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: the Redis chaos test's workers can run an installed copy instead of the code under test

## Summary

`tests/_hf_spaces_proxy/ci/test_run_redis_chaos.py` starts its workers as `python -m <module> --worker-reserve ...` with the checkout prepended to `PYTHONPATH`. Where `scikitplot` is also installed, nothing checks that the worker imported the checkout's module: without that `PYTHONPATH` entry the worker silently runs the installed copy, and the test still passes.

## Why it matters

The live-cluster race test can report green for code it never ran.

## Current evidence

- PR 1178: the mutation 'redis chaos worker started without the checkout on PYTHONPATH' survived when run with an interpreter that has `scikitplot` installed.
- Checked by hand: `_worker_command` and `_reserve_worker` in the test module; the worker's JSON has no file identity.

## Root cause / current understanding

The worker reports only its result, not which file it loaded.

## Expected behavior

The test fails when a worker runs a different file than the parent's module.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/tests/_hf_spaces_proxy/ci/test_run_redis_chaos.py`

## Constraints and non-goals

Keep the worker protocol small; no new dependency.

## Edge cases to cover

- An editable install
- A regular install of the same version
- No install at all (checkout only)

## Proposed direction

Have the worker include `__file__` (resolved) in its JSON line and assert it equals the parent's `Path(__file__).resolve()`.

## Verification / acceptance criteria

- The PYTHONPATH mutation from PR 1178 is killed
- The live cluster test still passes with `redis-server` present

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
