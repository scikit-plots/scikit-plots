# Resume

## Current state

The public facade, focused runtime tests, dedicated maintenance plane, user
guide and gallery are present.

## Open findings

None. LV-001 and LV-002 were closed together on 2026-10-12 by the per-call
`_ExecutionPlan`, LV-003 on 2026-12-26 by the text options `normalize=` and
`units=`, and LV-004 on 2026-12-28 by the time warping distances in `_dtw.py`
(see `HISTORY.md`).

In the ledger: `upcoming_changes/scikitplot/levenshtein/sequence-distances-for-numbers.md`,
a faster table and lower bounds for a search.

## Next action

Keep backend choice inside `_ExecutionPlan`. A new metric for text (weighted
edits, Damerau distance) must route through it rather than add a second execution
path, and prepare its inputs with `_text_preparer`.
