---
title: "_sphinx_ext/_sphinx_ai_assistant: broad exception handlers that do nothing (5 places)"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Package sweep, tools/maint_tools/sweep_static.py on main cba9383 (2026-11-24)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# _sphinx_ext/_sphinx_ai_assistant: broad exception handlers that do nothing (5 places)

## Summary

In the AI assistant proxy, 5 handlers still catch `Exception` and only `pass`, with no log line and no `# noqa` recording a decision. The other 11 (best-effort cleanup while an error unwinds) log the exception type since PR 1179; `tests/_architecture/test_silent_exception_handlers.py` lists the 5 and fails on any new one.

## Why it matters

Every failure inside those blocks, including bugs (`TypeError`, `KeyError`) and resource errors, disappears; the caller sees a partial result and nobody can tell why.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list silent-broad-except` (main ac76198), unacknowledged findings (line numbers as of that commit):
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_utils/_storage.py:2443`: `except Exception:  # ruff: ignore[blind-except]`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_utils/_storage.py:2544`: `except Exception:  # ruff: ignore[blind-except]`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/continue_recovered_trust.py:394`: `except Exception:  # ruff: ignore[blind-except]`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/probe_redis_authority.py:87`: `except Exception:  # ruff: ignore[blind-except]`
- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/security/verify_native_status_provenance.py:342`: `except Exception:  # ruff: ignore[blind-except, try-except-in-loop]`

## Root cause / current understanding

The 5 left are not cleanup: each catches every error around one expected failure and falls through to a fail-closed outcome. The two `_storage.py` read-backs expect a decode or shape error (the write error is raised after them anyway); `continue_recovered_trust.py` expects an unsupported key type, `probe_redis_authority.py` an ACL denial, and `verify_native_status_provenance.py` a signature mismatch on a candidate issuer. Catching `Exception` there also hides real faults, such as a broken `cryptography` install reported as an unsupported algorithm.

## Expected behavior

Each handler names the exceptions it expects; an unexpected one propagates or is logged at debug level with the operation and path; a deliberate best-effort catch carries `# noqa: BLE001` with the reason.

## Affected paths and ownership

- `scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant`

## Constraints and non-goals

Keep best-effort clean-up best effort (it must not mask the original error); only narrow and log.

## Edge cases to cover

- Clean-up during an exception already being raised
- Permission errors on read-only files
- Interpreter shutdown

## Proposed direction

Name the expected exception at each of the 5 sites (one pull request: a catch broader than its failure), and lower `_KEPT` in `tests/_architecture/test_silent_exception_handlers.py` to the `# noqa: BLE001` entries.

## Verification / acceptance criteria

- `sweep_static.py --list silent-broad-except` prints nothing unacknowledged for the area

## Documentation impact

none

## Release-note promotion

Not required (no shipped behaviour changes).
