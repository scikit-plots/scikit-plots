---
name: scikitplot-levenshtein-dev
description: Maintain scikitplot.levenshtein, the lazy edit-distance facade. Use for unit-cost Levenshtein metrics, backend discovery and fallback, license-safe automatic selection, deterministic ranking, score cutoffs, backend provenance, the optional Corpus retrieval adapter, docs/gallery, and release verification.
metadata:
  scikitplot-mirror: "levenshtein"
---

# `scikitplot.levenshtein` maintainer

Work from the wide checkout containing `scikitplot/`, `maintenances/`,
`plugins/scikitplot-dev/skills/`, `docs/` and `galleries/`.

## Read first

1. `maintenances/levenshtein/MAINTAINING.md`
2. `maintenances/levenshtein/_maintenance/RESUME.md`
3. `maintenances/levenshtein/_maintenance/DESIGN.md`
4. `maintenances/levenshtein/REVIEW.json`
5. `maintenances/levenshtein/_maintenance/VERIFICATION.md`

Then run the focused checker/tests from `VERIFICATION.md`.

## Mental model

There are four implementation choices, but only three are automatically safe:

```text
auto
  ├── internal       bundled `scikitplot.cexternals._editdistance`
  ├── rapidfuzz      optional MIT accelerator
  └── python         dependency-free fallback

explicit only
  └── levenshtein    external GPL-2.0-or-later package
```

Never put the GPL backend into the automatic chain.

## Public metric contract

For text and symbols, this facade implements unit-cost Levenshtein distance only:

```text
insert = 1
delete = 1
substitute = 1
```

For sequences `a` and `b`:

```text
distance
similarity = max(len(a), len(b)) - distance
normalized_distance = distance / max(len(a), len(b))
normalized_similarity = 1 - normalized_distance
```

Empty/empty normalized distance is `0.0`; normalized similarity is `1.0`.

Do not silently introduce Unicode normalization, case folding, tokenization,
transpositions or weighted costs into these functions.

## Rows of numbers

`_dtw.py` holds the time warping distances `dtw_distance`, `dtw_path` and
`dtw_pairwise`. It is apart from the text functions on purpose: other elements,
other options, no backends.

- Squared differences, root at the end. `window=0` with equal lengths is the
  Euclidean distance. Never change this without a new name.
- One kernel, `_warp`, computes all three. The tests compare it with a
  recursion that is the definition written down.
- It is not a metric. Say so wherever somebody could hand it to a search tree.
- Nothing is silent: no scaling, no wider window, no filled NaN.
- NumPy is imported inside the functions, so the import stays as it was.

## Import contract

`import scikitplot.levenshtein` must not import RapidFuzz, external
`Levenshtein`, or Corpus.

No module of `scikitplot.levenshtein` imports Corpus, lazily or not. The Corpus
adapter is `scikitplot.corpus.make_levenshtein_ranker`, owned by Corpus
(`corpus/_similarity/_pairwise.py`); `test_levenshtein_never_imports_corpus`
holds the boundary.

## Backend failure contract

An explicitly requested unavailable backend:

- `strict=False`: warn and use the safe automatic fallback;
- `strict=True`: raise.

A selected accelerator that crashes at runtime warns once and is replaced, for
the rest of the call, by the next available backend of `internal -> rapidfuzz
-> python`. One `_ExecutionPlan` per top-level call owns resolution and
fallback; it closed `LV-001` and `LV-002`. Change backend choice there, never
with nested try/except blocks in `rank()`.

## Ranking contract

Tie order is stable:

```text
(-normalized_similarity, distance, original_index)
```

`limit=0` must not consume the input iterable.

`score_cutoff` is a normalized-similarity threshold in `[0, 1]`. It is
currently applied after exact distance computation. Keep docs honest if that
changes.

## Adding an optional accelerator

Before changing `auto`, verify:

- current license;
- import-time behavior;
- supported sequences;
- exact unit-cost semantics;
- empty inputs;
- Unicode;
- runtime errors;
- deterministic conformance against the pure-Python implementation.

An accelerator can be supported explicitly without being selected
automatically.

## Gallery and docs

Examples must:

- be deterministic;
- use local literal data only;
- require no download/network;
- assert the result they demonstrate;
- identify backend availability without importing optional accelerators at
  module import.

Docs should distinguish:

- **availability fallback** from **runtime fallback**;
- **semantic score cutoff** from a backend performance optimization;
- the standalone facade from the optional Corpus bridge.

## Verification rule

A source-reading concern is a hypothesis until a named test or executable probe
demonstrates it. An unrun release lane is `UNVERIFIED`, not PASS.
