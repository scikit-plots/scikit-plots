# Fresh-chat handoff — `scikitplot.logging`

Current layout: public facade `scikitplot/logging/__init__.py`, implementation `scikitplot/logging/_logging.py`, focused tests under `scikitplot/logging/tests/`.

Status: maintenance PASS; runtime PASS; release UNVERIFIED (complete package, process and platform lanes not run).

Eleven LOG findings are fixed (LOG-PKG-001 and LOG-TEST-001 with the package move, LOG-FMT-002 in PR 1517, the rest in PR 1112). The focused suite asserts the desired contracts, and the maintenance suite plants each defect back into a copy to prove the checker still catches it.

Open: LOG-CLI-002, owned by `scikitplot._cli`: `configure()` called after the shared logger exists adds a second handler.

Do not edit runtime just to make maintenance green. Do not classify harness-only test edits as native evidence.
