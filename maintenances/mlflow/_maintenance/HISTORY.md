# History

First dedicated `scikitplot.mlflow` maintenance/skill onboarding on 2026-09-12. No inherited mlflow maintenance scaffold was present in the supplied wide archive.

## 2026-12-05 — findings resolved

- MLF-SEC-001: `session()` and `spawn_server()` now enforce the active `SecurityPolicy` through `_security._enforce_active_policy` before any side effect; `session()` also checks URIs resolved from the environment, and `allow_spawn_server` is honoured. New kept probe `tools/probe_security.py` (8/8 hostile rejected, 2/2 benign pass; 8 RED on the previous main).
- MLF-OPT-001: one `_compat._import_yaml` helper replaces three `except Exception` blocks.
- MLF-TYP-001: `_session.pyi` imports from `._facade`.
- MLF-TEST-001: `TestRunDemo` no longer sleeps; the SDK-free suite runs in about 1 s.
- `check_contract.py` now requires an AST call to `_enforce_active_policy` in `_session.py` and `_server.py`; contract tests rewritten for a clean live tree (mutations act on a copy).
- Typing (found once mypy 2.4.1 was available): MLF-TYP-002 (stubs typed context managers as `Iterator`, misplaced `session_from_*`, missing `__all__`, non-dataclass `MlflowHandle`) and MLF-TYP-003 (`importlib.util` and `Popen` kwargs) resolved; checker enforces stub/runtime parity by AST; `tests/data/typing_usage.py.in` is the documented-usage fixture.
- Real MLflow 3.18: `probe_security.py --live` runs a managed server end to end under `DEFAULT_SECURITY_POLICY`.
- MLF-SEC-002 (pre-merge review): env-file variables now get the `extra_env` checks under an active policy; probe case `ld-preload-in-env-file` (9 hostile cases).

## 2026-12-06: scoped security policy (PR 1127)

- MLF-SEC-003 (high): `security_policy()` swapped the process-wide policy, so it was not scoped to its block. With another thread inside `security_policy(None)`, a strict block saw no policy and `session()` accepted a cloud-metadata tracking URI; overlapping blocks could also leave a policy active after both exited. Now a `contextvars.ContextVar` override (per thread and asyncio task, reset by token, as `decimal.localcontext`); `set_security_policy` stays the process-wide default and new threads see it; `_enforce_active_policy` reads `get_security_policy()`.
- Tests: `TestSecurityPolicyScope` (7 cases, interleavings forced with events; 200 repeated runs, 0 failures), 4 of them fail on the previous `main`. Probe case `overlapping-relaxed-block`: RED on the previous `main`, GREEN here; 10/10 hostile cases rejected. Unit tests 688 (SDK-free and with MLflow 3.18), maintenance 37 on 3.8 and 3.13, mypy and stubtest unchanged, `--live` GREEN.
- Behaviour note in the user guide: work handed to a new thread or pool from inside a block sees the process-wide policy; carry the block with `contextvars.copy_context().run`.
