# Corpus live registry

| ID | Status | Finding / action |
|---|---|---|
| CORPUS-001 | RESOLVED | The supplied `scikitplot/corpus/` was empty when these records were written. The runtime is present and passes every required contract (2026-11-29, `evidence/runtime-source.log`). |
| CORPUS-002 | RESOLVED-MAINT | Inherited entry points said review/implementation were COMPLETE despite the absent runtime. Live docs now classify those claims as historical-only. |
| CORPUS-003 | RESOLVED-MAINT | Legacy commands pointed at `scikitplot/corpus/_maintenance/...` although maintenance lives under `maintenances/corpus/`. Canonical commands now use the real maintenance plane. |
| CORPUS-004 | RESOLVED-MAINT | `plugins/scikitplot-dev/skills/scikitplot-corpus-dev/` had no maintainer entry point. `plugins/scikitplot-dev/skills/scikitplot-corpus-dev/SKILL.md` now defines authority, ownership, fail-closed continuation, and verification. |
| CORPUS-005 | RESOLVED | The core runtime contracts in `MAINTENANCE.json` were revalidated against the present runtime by `check_trackers.py` (runtime PASS). |
| CORPUS-006 | RESOLVED | The historical count (`3206/27/4`) is replaced by a fresh run: 6966 passed, 167 skipped on CPython 3.12 (`evidence/module-tests.log`). |
| CORPUS-007 | RESOLVED | The MCP suite passes and the corpus Annoy backend runs in the corpus suite (`evidence/cross-module.log`). |

The next exact action is CORPUS-001. Do not use `--update` while it remains unresolved.
