---
title: "lean: refresh forgets how a folder was read, and drops its hidden files"
status: open
kind: "bug"
area: "scikitplot/lean"
discovered_during: "Building the tools for an agent (PR 1555), tried on main b4e36005 (2026-12-28)"
release_note: "required"
towncrier_section: "scikitplot.lean"
towncrier_type: "fix"
towncrier_fragment: ""
---

# lean: refresh forgets how a folder was read, and drops its hidden files

## Summary

`LeanIndex.refresh()` does not know that a layer was read with `include_hidden=True` or `learn_commands=False`. Called without them, it drops every hidden file from the index, or learns commands that were left out on purpose. It raises nothing; only its report lists the files as removed.

## Why it matters

The index is evidence. After such a refresh, `summary()` can say that there is no `sorry` although nothing on disk changed. Whoever calls `refresh()` is often not the one who read the folder: a script, a saved index that is loaded again, or an agent with `lean_toolset(index, allow_refresh=True)`, whose tool takes no such option.

## Current evidence

- A project with `sorry` in `.lake/B.lean` only, read with `from_folder(root, include_hidden=True)`: `summary()` counts 1 `sorry`. Then `refresh()`, with no change on disk, reports `removed: ['.lake/B.lean']`, and `summary()` counts 0.
- A project that defines a command, read with `from_folder(root, learn_commands=False)`: `learned_commands` is empty; after `refresh()` it holds the command, and the saved index is not the one a new read with the same options gives.
- The docstring and the user guide ask the caller to give both options as the layer was read with. The index has no field for them, so nothing can check it.
- Related code exists: `scikitplot/lean/_index.py`.

## Root cause / current understanding

`from_folder` and `add_folder` use `include_hidden` and `learn_commands` while they read and do not keep them. `refresh` has them as options with the defaults `False` and `True`.

## Expected behavior

A refresh gives the index a new read with the same options gives, whoever calls it.

## Affected paths and ownership

- `scikitplot/lean/_index.py` (`from_folder`, `add_folder`, `refresh`)
- `scikitplot/lean/_snapshot.py` (a saved index has to keep the options too)
- `scikitplot/lean/_tools.py` (`lean_toolset` warns about it today)
- Maintenance owner: `maintenances/corpus/`

## Constraints and non-goals

A saved index of today does not hold the options: it has to load as before. A call that gives the options explicitly keeps its meaning. The snapshot format is `lean.index.snapshot/1`; decide whether it can hold them without a new number.

## Edge cases to cover

- Two layers read with different options
- A saved index from before the change: the options are unknown, not `False` and `True`
- A layer from an archive that is refreshed with `folder=`
- `refresh(include_hidden=False)` on a layer read with `True`: meant, and to be kept for the next refresh

## Proposed direction

Keep both options for each layer, let `refresh` take `None` as its default ("as the layer was read"), and save them. For an old snapshot use the defaults of today.

## Verification / acceptance criteria

- Read with each of the four combinations, then `refresh()` with nothing changed: nothing is added, changed or removed, and the saved bytes are the same
- The same after `save` and `load`
- `lean_refresh` keeps hidden files, and the warning in `lean_toolset` and in the user guide is gone

## Documentation impact

The docstring of `refresh`, the user guide (`Refreshing an index`, `Tools for an agent`).

## Release-note promotion

Required: `scikitplot.lean` / `fix`, one bullet, when the change lands.
