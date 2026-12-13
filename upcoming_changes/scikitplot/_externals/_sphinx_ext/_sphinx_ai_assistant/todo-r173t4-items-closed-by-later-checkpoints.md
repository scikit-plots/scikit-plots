---
title: "_sphinx_ai_assistant: todo.md still shows R173T4 T4b and T4c open after R173T7 and R173T9 closed them"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Leftovers of the import-resolution and silent-handler work (PRs 1176-1179), checked on main df2cb881 (2026-12-13)"
release_note: "required"
towncrier_section: "unknown"
towncrier_type: "enhancement"
towncrier_fragment: ""
---

# _sphinx_ai_assistant: todo.md still shows R173T4 T4b and T4c open after R173T7 and R173T9 closed them

## Summary

`maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/todo/todo.md` lists `T4b browser v2 sender + context receipt` and `T4c retry split (Retry answer / Re-ask with current context / Edit & branch)` as open. Checkpoint R173T7 (Status: COMPLETE) delivered the v2 sender; R173T9 (Status: COMPLETE) delivered the context receipt and the retry control 'Ask again with the current context'. Only 'Edit & branch' is not done, and it depends on the open decision 'conversation branching / version navigation' in STATE.json.

## Why it matters

A new chat reading todo.md would start work that is already done.

## Current evidence

- `_maintenance/checkpoints/R173T7_BROWSER_CONVERSATION_CONTEXT_V2_SENDER.md`: Status: COMPLETE.
- `_maintenance/checkpoints/R173T9_RETRY_HONESTY_AND_CONTENT_REVISION.md`: Status: COMPLETE; records the context receipt and the retry wording.
- Checked by hand on main: both checkpoints say COMPLETE and todo.md lines 21-22 are unticked.

## Root cause / current understanding

The checkpoints were closed without ticking the R173T4 items.

## Expected behavior

todo.md ticks T4b and the done part of T4c with the closing checkpoint, and states that 'Edit & branch' waits on the branching decision.

## Affected paths and ownership

- `maintenances/_externals/_sphinx_ext/_sphinx_ai_assistant/todo/todo.md`

## Constraints and non-goals

'Edit & branch' is the maintainer's open decision: do not start it without that decision.

## Edge cases to cover

- Run `check_trackers.py` after the edit

## Proposed direction

Edit todo.md: tick T4b (R173T7), tick 'Retry answer / Re-ask with current context' (R173T9), and leave 'Edit & branch' open, naming the decision it waits on.

## Verification / acceptance criteria

- todo.md matches the checkpoints' status
- `check_trackers.py` stays GREEN

## Documentation impact

none

## Release-note promotion

Required: `unknown` / `enhancement`, one bullet, when the change lands.
