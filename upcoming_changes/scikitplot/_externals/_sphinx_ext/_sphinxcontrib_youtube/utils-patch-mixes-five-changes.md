---
title: "sphinxcontrib_youtube: one 647-line utils.patch carries five unrelated changes"
status: open
kind: "other"
area: "scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube"
discovered_during: "Vendoring sphinx-contrib/youtube v1.5.0 with patches (PR 1182, 2026-12-16)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# sphinxcontrib_youtube: one 647-line utils.patch carries five unrelated changes

## Summary

`make sphinxcontrib_youtube` rebuilds `_sphinxcontrib_youtube` from upstream
5238c057 (v1.5.0) and 11 patches. `tools/submodules/patches/sphinxcontrib_youtube/utils.patch`
alone is 647 lines and holds five independent changes in one diff:
(1) video reference normalisation through `_sphinx_youtube_core` (watch,
short and embed URLs; start offset); (2) located errors instead of
tracebacks for size, aspect and alignment; (3) responsive, accessible
player HTML (`aspect-ratio`, `title`, `loading="lazy"`); (4) the opt-in,
bounded LaTeX thumbnail download (HTTPS host allow-list, timeouts, byte
budgets, incremental-build purge and parallel merge); (5) spelling fixes.

## Why it matters

When upstream changes `utils.py`, the whole patch stops applying and the
maintainer must re-derive all five changes at once, with no record of which
hunk belongs to which. Several of the changes fix upstream defects
(no request timeout, a 404 page saved as a `.jpg`, `raise ValueError` on a
bad `:aspect:`, two misspellings) and could be offered upstream, which would
shrink the patch.

## Current evidence

- `wc -l tools/submodules/patches/sphinxcontrib_youtube/utils.patch`: 647.
- `grep -c "scikit-plots local patch" scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube/utils.py`: 13 marked blocks.
- `python -B tools/maint_tools/vendor_check.py repro sphinxcontrib_youtube`:
  noise only (exit 0), so the patches reproduce the tree exactly today.

## Root cause / current understanding

The patches were derived in one step from the hand-edited copy (PR 1182),
one patch per upstream file, as the Makefile's other targets do.

## Expected behavior

`utils.patch` becomes a folder `utils/` of numbered parts, one per change
(`01-reference.patch` ... `05-spelling.patch`), applied in name order
(`vendor_check.py patch` already supports this; `visualkeras/layered/` is an
example), and the upstreamable parts are offered to sphinx-contrib/youtube.

## Affected paths and ownership

- `tools/submodules/patches/sphinxcontrib_youtube/utils.patch`
- `scikitplot/_externals/_sphinx_ext/_sphinxcontrib_youtube/utils.py` (output only)
- Owner: `maintenances/_externals/_sphinx_ext/`

## Constraints and non-goals

The rebuilt tree must not change: `repro` stays noise-only and the lock's
tree hash stays the same. No behaviour change.

## Edge cases to cover

- Parts that touch the same hunk (the `run()` method carries changes 1, 2
  and 4) must apply in order and reverse in reverse order
  (`test_every_committed_patch_is_in_its_vendored_tree`).
- A part offered upstream and merged there must be deleted when the pin moves.

## Proposed direction

Rebuild the intermediate states (upstream, +1, +1+2, ...) and take each part
as the diff between neighbours; then `make sphinxcontrib_youtube` and `repro`.

## Verification / acceptance criteria

- `make sphinxcontrib_youtube` then `git status`: no change.
- `vendor_check.py repro sphinxcontrib_youtube`: noise only.
- `python -m unittest tools/maint_tools/tests/test_vendor_check.py`: passes.

## Documentation impact

None.

## Release-note promotion

Not required (no shipped behaviour changes).
