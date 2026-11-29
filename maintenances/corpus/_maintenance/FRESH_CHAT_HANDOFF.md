# Fresh-chat handoff — `scikitplot.corpus`

## Authority

1. User-supplied current workspace and failure logs.
2. Current `scikitplot/corpus/` runtime files.
3. `STATE.json`, `MAINTENANCE.json`, `REVIEW.json`, `TRACKER.json`, and `EVIDENCE.json`.
4. Current tests/examples.
5. Historical notes/checkpoints.

The inherited R00-R16 / IMPL-01-18 narrative is historical. The runtime is present and was reverified on 2026-11-29 (see `EVIDENCE.json`); later work continues from the current tree and the per-round logs under `evidence/`, not from that narrative.

## Planes

```text
scikitplot/corpus/          runtime + executable tests/examples
maintenances/corpus/        maintenance state + deterministic dev-only checks
plugins/scikitplot-dev/skills/scikitplot-corpus-dev/              fresh-chat maintainer skill
```

Runtime must never import `maintenances` or `skills`.

## First commands

```sh
python -B maintenances/corpus/_maintenance/check_trackers.py --json
python -B maintenances/corpus/_maintenance/review_subsystem.py --json
python -B maintenances/corpus/_maintenance/tests/test_contract.py
```

Expected on the current tree: maintenance `PASS`, runtime `PASS`, release `PASS`. A runtime change makes the records stale: reverify, then refresh with `tools/maint_tools/area_evidence.py refresh corpus`. If the runtime tree is ever missing or incomplete, the checker reports runtime `FAIL` and release `BLOCKED`; restore the source, do not lower the contract.

## Lexical search (2026-09-28)

Free text never reaches FTS5 as syntax: `full_text` is quoted as one phrase
(`_fts5_phrase`) and ranked retrieval is `SQLiteStorage.search_text`
(`_fts5_any`). `_BM25Index` uses postings and must stay bit-identical to the
BM25 definition (`TestBM25PostingsEqualTheDefinition`). Four BM25
implementations and two tokenisations exist; consolidation is an open design
decision, recorded in `HISTORY.md`.
