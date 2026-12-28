# History

## 2026-10-10 — maintenance baseline

Established a dedicated maintenance/skill/docs/gallery surface around the new
`scikitplot.levenshtein` facade.

Baseline runtime tests: 23 passed in the focused lane.

Two non-correctness findings remain open:

- LV-001: runtime accelerator failure skips the remaining safe accelerator;
- LV-002: ranking resolves backend capability per candidate.

No runtime behavior was changed as part of creating this maintenance baseline.

## 2026-10-12 — the Corpus adapter moves to Corpus

`make_corpus_scorer` is removed from the public surface. It was a relevance
ranker for `CustomRetrievalIndex` that imported Corpus lazily, so the
low-level algorithm depended on the pipeline above it. Corpus now owns the
adapter as `scikitplot.corpus.make_levenshtein_ranker` (same ordering,
cutoff and per-hit backend provenance), plus `make_pairwise_ranker` for any
pairwise function. `test_levenshtein_never_imports_corpus` and the structural
checker hold the boundary (L8).

The user guide gained the missing `python_api` page (every public name,
`BackendInfo` included) in its index; both guide-sync checks had failed on the
uploaded tree, so the recorded `user_guide_sync` PASS was not true until now.
The recorded fingerprint was also stale on the uploaded tree.

Lanes re-run at the final fingerprint `5e4dbc96...`: focused runtime 34 passed,
maintenance 8 passed, user-guide sync 7 passed, gallery 5/5.

The same day, an independent review found that the Corpus ranker logged one
warning per document (2000 for 2000) when its backend was unavailable: the
root was LV-002. One per-call `_ExecutionPlan` now resolves the backend once,
warns once per call, and after a runtime failure tries the next available
backend of `internal -> rapidfuzz -> python` (LV-001). Both findings are
closed in `REVIEW.json`, each with the tests that hold its acceptance
criteria. An unknown backend name, or an unavailable one with `strict=True`,
now raises even when there are no choices.

Correction (round 33, increment 2b): the fingerprint `5e4dbc96...` recorded
above was computed before those review fixes changed `_core.py` and the
tests, so the delivered STATE, EVIDENCE and contract review were stale and
`test_structural_contract_is_current` failed. The fingerprint of the tree
after LV-001 and LV-002 is `54b674e0...`. Lanes re-run there: focused runtime
and user-guide sync 41 passed, maintenance 8 passed; the runtime is unchanged
since.

## 2026-12-26 — text options, PR 1505

`normalize=` and `units=` in every public distance and ranking function, and in
`corpus.make_levenshtein_ranker` (LV-003). Before, two texts that look the same
had a distance: "cafe" with a joined and with a separate accent were 2 apart, on
every backend.

- Two examples of the user guide used `key=` to ignore case. `key=` never
  reaches the query, so `rank("SCIKIT PLOTS", ["scikit plots", ...],
  key=str.casefold)` gave a similarity of 0.08. Both are corrected, with an
  `assert`.
- Without the options: 82,000 random comparisons, old code against new code, on
  four backends, all equal. With them: 8,000 random pairs, all backends equal.
- `"casefold"` checked on every code point: its joined and separate forms always
  match. With `str.casefold` alone, 13,197 would not.
- `regex` before 2024.7.24 splits some joined letters of five Indian scripts
  (tried: 2022.10.31 to 2026.12.23). The user guide says so.

## 2026-12-28 — rows of numbers, PR 1570

`dtw_distance`, `dtw_path` and `dtw_pairwise` in `_dtw.py` (LV-004). Before,
`distance([1.0, 2.0], [1.0, 2.1])` was the only answer for numbers, and it is 1
for every second number that is not 2.0.

- 600 random pairs are equal to a recursion that is the definition written down,
  and 500 longer ones to two independent libraries, with a difference of 0.
- A ball tree with this distance gave a wrong nearest row for 1 of 60 searches,
  without a warning; the table with a brute force search was right for all. The
  guide and the docstring say so.
- 4,000 against 4,000 points take 0.08 seconds, 10,000 against 10,000 take 0.35
  and less than 1 MB. A table of 140 rows with 100 points takes 9 seconds: many
  short diagonals. That, and lower bounds, stay in the ledger note.
- A check by another chat found that differences below about 1e-162 count as 0.
  `numpy.linalg.norm` does the same; the docs and a test say it now.
