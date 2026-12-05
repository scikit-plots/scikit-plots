# Fresh-chat handoff

The 2026-09-12 review recorded four findings; they and three found while fixing them (MLF-SEC-002, MLF-TYP-002, MLF-TYP-003) were fixed on 2026-12-05 (`REVIEW.json` keeps them with `status: resolved`). The runtime has broad, fast unit coverage (681 tests, about 1.5 s).

Start by running the maintenance gate and its mutation suite. Do not erase findings by editing evidence.

- Security: `session()` and `spawn_server()` call `_security._enforce_active_policy` before any side effect; the checker requires that call (AST) in both files. Re-run `tools/probe_security.py` after touching either entrypoint or `SecurityPolicy`.
- Optional PyYAML: import it through `_compat._import_yaml`; never catch `Exception` around an optional import.
- Typing: keep the stubs in step with the runtime; the checker enforces `__all__` parity and `ContextManager` returns. Re-run mypy, `mypy.stubtest` and `tests/data/typing_usage.py.in` (commands in VERIFICATION.md) after changing a public signature.
- Open release blockers: a multi-version MLflow matrix and Windows evidence.
