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

## 2026-12-06: MLflow versions (PR 1128)

- MLF-DEP-001: the `mlflow` extra has no version range and only 3.18 had been tested. `tools/version_sweep.py` installs each release with the dependencies of its own release date (`uv pip install --exclude-newer`; today's SQLAlchemy breaks 3.0.1 for a reason unrelated to scikit-plots) and runs the unit suite and `probe_security.py --live`: 2.8.0 to 3.18.0 (10 releases) pass; 2.0.1 and 2.7.1 pass only with the environment activated, because before 2.8.0 MLflow starts `gunicorn`/`waitress-serve` from `PATH` (its `_build_gunicorn_command`); 1.30.1 fails. Maintainer's decision: no install floor; `_compat._TESTED_MLFLOW_MIN = (2, 8, 0)` and one `logging` warning (logger `scikitplot.mlflow._compat`, once per version per process, thread-safe) from `import_mlflow()` and `spawn_server()`, naming the cause and the fix. Documented in `troubleshooting.rst`.
- MLF-CLI-001: `_run_mlflow_server_help` ignored the exit status (MLflow 1.x error text was read as help and reported as an unsupported `--host`) and had no timeout. Now `MlflowCliIncompatibleError` on a non-zero exit, a 120 s timeout, failures not cached.
- Pre-merge review (maintainer's request): a helper for MLflow 2.0 to 2.7. New public `interpreter_scripts_env(env=None)` returns a copy of the environment with the running interpreter's scripts folders (`sysconfig` scripts path and the folder of `sys.executable`, existing ones only) first on `PATH`; idempotent, never removes, keeps the Windows `Path` spelling. `spawn_server()` applies it only when the installed MLflow is before 2.8.0 and logs it at INFO; newer releases get a plain copy of `os.environ` as before. Sweep: 2.7.1 (3.11) and 2.0.1 (3.10) pass unactivated with it. `generate_usage_skills.py` now reports a stand-in without `_distributions` as `E-ENV` (it raised a traceback).
- Also: `test__session.py::test_yaml_dispatch` skips without PyYAML (it failed on 3.8 without it, on main too).
- Tests: 725 unit (3.8, 3.13, 3.15, MLflow 3.18), maintenance 49 (3.8, 3.13); probe and `--live` GREEN; mypy 0, stubtest clean.
