---
name: scikitplot-logging-dev
description: Maintain the scikitplot.logging package facade and private _logging core, including compatibility forwarding, logger lifecycle, handlers/formatters, CLI interoperability, concurrency, tests, and release evidence.
metadata:
  scikitplot-mirror: "logging"
---

# `scikitplot.logging` maintainer

Work from the wide checkout containing `scikitplot/`, `maintenances/`, and `plugins/scikitplot-dev/skills/`.

The current runtime is a **package**, not the former single `scikitplot/logging.py` module:

```text
scikitplot/logging/
├── __init__.py          # public package facade
├── _logging.py          # implementation core
└── tests/
    ├── __init__.py
    ├── test__logging.py
    └── test__logging.sh
```

Do not collapse these planes back into a single-file mental model. Review the public facade and the private core separately.

## Read first

1. `maintenances/logging/MAINTAINING.md`
2. `maintenances/logging/_maintenance/FRESH_CHAT_HANDOFF.md`
3. `maintenances/logging/_maintenance/STATE.json`
4. `maintenances/logging/_maintenance/FAMILY.md`
5. `maintenances/logging/_maintenance/VERIFICATION.md`
6. `maintenances/logging/REVIEW.json`

Then run:

```sh
python -B maintenances/logging/_maintenance/check_trackers.py --json
python -B maintenances/logging/_maintenance/review_subsystem.py --json
python -B -m pytest maintenances/logging/_maintenance/tests -q -p no:cacheprovider
```

## Package move is a compatibility event

Moving `scikitplot/logging.py` to `scikitplot/logging/_logging.py` changes import mechanics even when the implementation bytes are otherwise similar.

The public package facade must deliberately decide which former module behaviors remain public:

- stable names in `_logging.__all__`;
- dynamic stdlib logging compatibility via `__getattr__`;
- enhanced `dir()` via `__dir__`;
- root aliases such as `scikitplot.logger`;
- private helpers intended only for focused tests.

**LOG-PKG-001** (fixed) came from a facade that re-exported `_logging.__all__` but did not forward `__getattr__` or `__dir__`, so former public calls such as `scikitplot.logging.getLevelName` stopped resolving. The facade now defines both. Since PR 1112 its `__getattr__` resolves stdlib names first, then `logging.Logger` attribute names on the shared logger (`scikitplot.logger.addHandler(h)`; a name both define, such as `handlers` once `logging.handlers` is imported, is the stdlib one); any other name raises without creating the logger, and logger values (`level`, `propagate`) are never cached on the module.

Do not fix this accidentally by `from ._logging import *`: Python star imports intentionally skip underscored names such as `__getattr__` and `__dir__`.

## Focused tests must follow the new package shape

Current **LOG-TEST-001** is a move-specific collection defect. `logging/tests/test__logging.py` still contains:

```python
from .. import logging as splog
```

From `scikitplot.logging.tests`, that asks the parent package for a `logging` child/name that no longer exists.

A harness-only correction to:

```python
from .. import _logging as splog
```

made the focused suite run. **LOG-TEST-001** is fixed: the checked-in test imports `_logging` and collects natively.

Never record a harness-only result as a native test PASS. The checked-in test must collect without source rewriting.

## Green tests can preserve broken behavior

Current **LOG-TEST-002** is important. The focused suite explicitly contains tests named like:

```text
test_error_log_is_noop
test_unknown_string_returns_none
```

Those tests encoded defects as expected behavior, so a green run proved implementation/test agreement, not a correct contract. PR 1112 fixed **LOG-TEST-002** by rewriting them as desired-contract regressions (`test_error_log_emits_the_message`, `test_unknown_string_is_refused`); the checker flags the old names if they return.

When repairing a finding, first replace the corresponding defect-preserving test with a desired-contract regression, then modify runtime behavior.

## Keep facade tests and core tests separate

At minimum maintain two lanes:

1. public package tests against `import scikitplot.logging as logging`;
2. implementation tests against `scikitplot.logging._logging`.

The public lane must cover `__all__`, compatibility forwarding, import safety, root aliases in a complete package, and absence of accidental private exports.

The core lane may test helper functions such as `_default_logging_level`, `_coerce_level`, and internal caller utilities.

Do not make private helper availability part of the package API merely to simplify tests.

## `error_log` must log

**LOG-ERR-001** (fixed in PR 1112): `error_log()` used to delete its arguments. It now calls `get_logger().log(_coerce_level(level), error_msg, *args, **kwargs)`, so the level is normalized like `setLevel`, an unknown level raises `ValueError`, and formatting args and logging kwargs (`exc_info`, `extra`, `stacklevel`) pass through.

Test emitted `LogRecord` content, not just return value.

## Environment policy must be wired into initialization

**LOG-ENV-001** (fixed in PR 1112). `_default_logging_level()` documents:

```text
SKPLT_LOGGING_LEVEL
SKPLT_VERBOSE
```

`get_logger()` now applies it on first use when either variable is set and the logger's level is still `NOTSET`; a level set earlier (an application, the CLI) wins. `SKPLT_VERBOSE` values `""`, `0`, `false`, `no`, `off` mean off, and an invalid `SKPLT_LOGGING_LEVEL` raises `ValueError` naming the variable. `SKPLT_LOGGING_AUTO_CONFIG` named a `configure()` that never existed and was removed. Do not leave decorative environment contracts.

Test precedence, invalid levels, repeated initialization, explicit later `setLevel()`, and coexistence with application-owned logging configuration.

## Handler stream switching must obey stdlib semantics

**LOG-HDL-001** (fixed in PR 1112): `AlwaysStdErrHandler.setStream(sys.stdout)` reported the old stream but kept writing to stderr, because the property setter never stored the value. The setter now resolves `'stdout'`/`'stderr'` or any object with `write()` (as the constructor does) and stores it; an unknown name raises `ValueError`, an object without `write()` raises `TypeError`.

Preserve stdlib `StreamHandler.setStream` expectations: actual stream changes, prior stream flush, no closure of global streams, and correct redirected-stdio behavior.

## Shared logging and CLI policy are separate owners

`scikitplot._cli.logging` owns CLI `-v/-q` mapping and stderr purity.

`scikitplot.logging` owns the reusable named logger and common handlers.

Both touch `logging.getLogger("scikitplot")`, so initialization-order interoperability is mandatory.

**LOG-CLI-001** (fixed in PR 1112) was:

```text
_cli.logging.configure()
→ one handler

_logging.get_logger()
→ two handlers
```

`get_logger()` now adds its handler (marked with `_HANDLER_MARKER`) only when the logger has none, and keeps a level already set. The reverse order (shared logger first, then `configure()`) still installs a second handler; it is reached only when something logs before the CLI starts, and belongs to `_cli` maintenance.

## Caller metadata must support wrappers and direct Logger use

**LOG-CALL-001** (fixed in PR 1112). The custom `findCaller` ignored `stacklevel` and used a fixed frame offset, so a direct call:

```python
get_logger().info("message")
```

resolved to the caller's caller. `_get_caller(stacklevel)` now walks the stack like the standard library's `findCaller` (3.11+): frames of stdlib `logging` and of `_logging.py` are skipped, and `stacklevel` counts only the frames outside them, on every supported Python. The same walk gives `log_every_n`/`log_first_n` their per-call-site token, which previously merged call sites.

Capture `LogRecord.pathname`, `lineno`, and `funcName` for direct calls, wrappers, nested helpers, and explicit `stacklevel`.

## Dynamic compatibility lookup must be side-effect free

There are now two levels to consider.

The public package forwards the lookup again (**LOG-PKG-001**, fixed).

**LOG-ATTR-001** (fixed in PR 1112): the private core's `__getattr__` called `get_logger()` for a missing stdlib attribute, installing a handler before raising `AttributeError`. It now resolves stdlib `logging` names only.

Introspection, Sphinx, IDEs, `hasattr`, and pickling must not configure logging.

## Formatter selection must be total

**LOG-FMT-001** (fixed in PR 1112): `_make_default_formatter("TOTALLY_UNKNOWN_FORMAT")` and `_make_default_formatter(None)` fell through to `None`. Now `None` means `"GOOGLE_FORMAT"` and an unknown name raises `ValueError` listing the choices. A failure while constructing a known formatter still falls back to a basic formatter. Never silently disable formatting because of a typo.

## Thread safety is more than singleton identity

The prior review demonstrated one logger identity across concurrent first initialization. Preserve that property after the package move.

Also assert one compatible internal handler, because a thread-safe singleton that duplicates handlers is still operationally wrong.

Rate-limit counters are separate mutable state and are documented as non-thread-safe; do not imply otherwise.

## Process and notebook behavior require distinct evidence

Release evidence should eventually cover:

- multiprocessing spawn;
- fork where supported;
- redirected stdout/stderr;
- notebook/Jupyter stream selection;
- interpreter shutdown;
- complete package aliases;
- supported Python/platform matrix.

A Linux single-process unit suite cannot certify these lanes.

## `test__logging.sh` is part of the compatibility contract

The shell probe still expects public `scikitplot.logging` to provide dynamic stdlib names such as `getLogger` and module-level `__getattr__`.

Treat that as useful historical intent, not as automatically authoritative. Reconcile it with the desired public package API and update code/tests together.

Do not leave shell probes testing an API that package tests no longer expose.

## Root aliases are a complete-package lane

The runtime docs still advertise `scikitplot.logger` as a compatibility alias.

This supplied snapshot has no root `scikitplot/__init__.py`, so that alias cannot be verified natively here. Keep it `UNAVAILABLE`; do not invent a root file and call that release evidence.

## Verification ladder

Keep these evidence lanes distinct:

1. maintenance static/mutation contract;
2. native focused test collection from the checked-in files;
3. harness-only focused tests when diagnosing move breakage;
4. public package facade compatibility;
5. direct negative probes for each open runtime finding;
6. thread singleton/handler lifecycle;
7. `_cli.logging` initialization-order and stderr purity;
8. process/notebook/stream lifecycle;
9. complete package root aliases and downstream consumers;
10. supported Python/platform matrix.

Missing lanes are `UNAVAILABLE`, never PASS.

## Repair workflow

For each repair:

1. reproduce the smallest failure;
2. decide whether the contract belongs to the facade or `_logging` core;
3. update the focused test so it states the desired behavior;
4. make one runtime change;
5. run native focused tests;
6. run public facade probes;
7. run CLI interoperability;
8. rerun maintenance mutation tests;
9. refresh `REVIEW.json`, `STATE.json`, and `EVIDENCE.json` only from executable evidence.

Never use `--update` to bless a structurally red runtime.

## Findings and their regressions

All ten are fixed: LOG-PKG-001 and LOG-TEST-001 with the package move, the
others in PR 1112. Each keeps a focused regression in `test__logging.py` and
a planted-defect test in the maintenance suite
(`test_each_finding_is_detected_when_planted`), so a return is caught:

- **LOG-PKG-001**
- **LOG-TEST-001**
- **LOG-TEST-002**
- **LOG-ERR-001**
- **LOG-ENV-001**
- **LOG-HDL-001**
- **LOG-CLI-001**
- **LOG-CALL-001**
- **LOG-ATTR-001**
- **LOG-FMT-001**

Do not close a new finding from source inspection alone: each requires a
targeted regression or integration probe appropriate to its ownership layer.
