# Resume

## Current state

The public facade, focused runtime tests, dedicated maintenance plane, user
guide and gallery are present.

## Open findings

None. LV-001 and LV-002 were closed together on 2026-10-12 by the per-call
`_ExecutionPlan`, and LV-003 on 2026-12-26 by the text options `normalize=` and
`units=` (see `HISTORY.md`).

## Next action

Keep backend choice inside `_ExecutionPlan`. A new metric (weighted edits,
Damerau distance) must route through it rather than add a second execution
path, and prepare its inputs with `_text_preparer`.
