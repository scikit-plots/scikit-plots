# Verification

Current evidence (2026-12-06):

- subsystem imports successfully with upstream `mlflow` absent;
- 725 tests pass in one SDK-free batch in about 1 s, nothing deselected;
- all 6 `TestRunDemo` tests pass with `time.sleep` replaced by the shared fixture;
- bundled TOML and YAML both parse and expose `local` and `remote` profiles;
- `tools/probe_security.py` under `DEFAULT_SECURITY_POLICY`: 10/10 hostile cases (metadata URI, the same URI while another thread holds `security_policy(None)` open, env-file traversal, `LD_PRELOAD` in `extra_env` and in the env file, metadata URI from the environment, dev mode, disabled middleware, CORS wildcard, shell metacharacters) are rejected through `session()` or `spawn_server()` before any side effect, and 2/2 benign cases pass; the overlap case is RED on the `main` before PR 1127;
- the maintenance suite (49 tests) passes on Python 3.8 and 3.13;
- `tools/version_sweep.py` (each MLflow release with the dependencies of its release date): 2.8.0 to 3.18.0 pass the unit suite and a real managed server without an activated environment; 2.0.1 and 2.7.1 passed only when activated until `spawn_server()` put the interpreter's scripts folder on the server's `PATH` for MLflow < 2.8.0 (`interpreter_scripts_env`); with it they pass unactivated; 1.30.1 fails (no `mlflow.__main__`). Below 2.8.0 a warning names the cause; no install floor is declared;
- real MLflow 3.18: `probe_security.py --live` launches a managed server under `DEFAULT_SECURITY_POLICY`, round-trips a parameter and tears down, and rejects a `dev=True` managed session without spawning; the 725 unit tests also pass with MLflow installed;
- mypy 2.4.1: 0 errors in the runtime package (8 on the previous main); `tests/data/typing_usage.py.in` (documented `with session() as h` usage) type-checks and reveals `MlflowHandle`; `mypy.stubtest` passes for the three stubs. Test files are not type-clean and are not gated.

Re-run the probe on a built checkout or a stand-in:

```bash
python tools/maint_tools/submodule_check.py standin mlflow /tmp/mlsi --with-auto
python maintenances/mlflow/_maintenance/tools/probe_security.py --root /tmp/mlsi
# with MLflow installed: add --live for a real managed server
```

Typing (mypy installed):

```bash
cd /tmp/mlsi
mypy --ignore-missing-imports --follow-imports=silent -p scikitplot.mlflow
cp REPO/maintenances/mlflow/_maintenance/tests/data/typing_usage.py.in typing_usage.py
mypy --ignore-missing-imports --follow-imports=silent typing_usage.py
python -m mypy.stubtest --ignore-missing-stub scikitplot.mlflow._session scikitplot.mlflow._config scikitplot.mlflow._project
```

Version sweep (uv and PyPI needed; about a minute per release):

```bash
python maintenances/mlflow/_maintenance/tools/version_sweep.py --root /tmp/mlsi 2.7.1 2.8.0 3.0.1 3.18.0
# --activate puts each environment's bin first on PATH; --python picks the interpreter
```

For release, run that matrix in CI (it runs only locally), `mlflow server --help` capability checks per version, artifact/model integration, and Windows evidence.
