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
