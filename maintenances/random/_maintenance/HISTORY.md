# History — `scikitplot.random`

Read only when the *why* behind a current rule is unclear. Nothing here is
current source truth.

---

## This submodule

Exposes the KISS RNG with a NumPy-compatible surface. Three markdown files record the design; none records whether a seeded stream is stable across releases.

---

## What the Corpus campaign changed for this family

Corpus completed review (R00–R16) and implementation (IMPL-01–IMPL-18) before
this family's campaign began. Three outcomes matter here.

**`ANNBackend` → `VectorIndexBackend`.** Renamed because "ANN" names an
algorithm class, and `BruteForceBackend` is exact — so the old name was already
wrong for one of the four implementations.

**Eleven declarative capability members.** The backend contract answered three of
eleven required properties; it now declares `metric`, `score_semantics`,
`dimension`, `dtype`, `supports_persistence`, `thread_safety` and
`memory_profile`. Annoy's backend must answer all of them **truthfully** — a
declaration that outruns the implementation is the defect class two campaigns
have been removing.

**`ANNIndexArtifact` exists.** Review run R06 found Annoy could fill only one of
its four stated roles, because three needed an on-disk index Corpus had no way to
describe. Corpus now writes an artifact directory — native payload, versioned
ordinal→doc_id sidecar, embedding manifest — published atomically. Wiring Annoy's
native `save`/`load` into `write_native`/`open_native` is now a contained change.

One consequence to watch: Corpus currently declares `supports_persistence=True`
for every backend, flipped when the artifact format landed. If Annoy's native
persistence does not round-trip, **that declaration is wrong** and must change.

---

## The maintenance set

`LIVE_V1` mirrors `scikitplot/corpus/_maintenance/` and
`scikitplot/mcp/_maintenance/`. The principle carried over:

> A document that describes what a script can check should be replaced by the
> script; one that records why cannot be.

Hence `check_trackers.py`, which turned the family's defining coupling — nine
relative-path references into another submodule's headers — from an undocumented
convention into a checked rule.

---

## Records refresh after the unbiased bounded draws (2026-11-28)

Two runtime changes landed after the records were last refreshed at 9b92c266:
ba33a1a0 (#865) and 583b6490 (#906). They made `Kiss32Random.index`,
`Kiss64Random.index` and `KissGenerator.integers` unbiased (a draw below
`2**w mod n` is rejected before the modulo; a 32-bit generator joins two draws
for `n > 2**32`), validated their bounds (`bool` refused, `operator.index`,
`size_t` ceiling), and made `KissSeedSequence.spawn` reserve its child range
under a lock so two threads never share a spawn key.
`tests/test_kiss_bounded.py` was added.

Reviewed before the records were refreshed: each rejection threshold is
`2**w mod n`, computed as `(0 - n) % n` in unsigned arithmetic, so every
residue is reached equally often. The module suite passed on CPython 3.12 with
the GIL (170 passed) and on CPython 3.13.14 free-threaded with the GIL disabled
(170 passed, five runs), and the GIL stays disabled after the extension is
imported. `native_build` and `module_tests` are now GREEN with logs under
`evidence/`. `cross_platform` stays UNAVAILABLE because no Windows run was
made, so release remains BLOCKED on that gate alone.
