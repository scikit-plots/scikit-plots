# Design

## Purpose

`scikitplot.levenshtein` is a small, dependency-tolerant facade for unit-cost
Levenshtein edit distance, normalized metrics, deterministic ranking and an
optional Corpus retrieval adapter.

It is **not** a clone of RapidFuzz or the external `Levenshtein` project.

## Public surface

The canonical public names are exported by `_core.__all__`:

- `BackendInfo`
- `Match`
- `available_backends`
- `backend_info`
- `closest`
- `distance`
- `normalized_distance`
- `normalized_similarity`
- `rank`
- `similarity`

and, for rows of numbers, by `_dtw.__all__`:

- `dtw_distance`
- `dtw_pairwise`
- `dtw_path`

## Backend policy

### Automatic

```text
internal bundled Cython
        ↓ unavailable
RapidFuzz (MIT)
        ↓ unavailable
pure Python (BSD-3-Clause)
```

### Explicit only

The external `Levenshtein` backend is GPL-2.0-or-later and therefore is not
eligible for automatic selection.

Supporting a backend and automatically selecting it are different decisions.

## Failure policy

Availability failure for an explicitly named backend:

- `strict=False`: warning + safe automatic fallback;
- `strict=True`: `ImportError`.

Runtime failure for a selected accelerator:

- `strict=False`: one warning, then the next available backend of the safe
  order `internal -> rapidfuzz -> python` for the rest of the call;
- `strict=True`: re-raise.

Both paths live in one per-call `_ExecutionPlan`, which closed `LV-001` (the
safe order is now used after a runtime failure) and `LV-002` (resolution once
per call).

## Ranking policy

Normalized similarity is calculated after exact unit-cost distance. Ranking is:

```text
(-similarity, distance, original_index)
```

This makes ties stable and deterministic.

`score_cutoff` is defined in normalized similarity space `[0, 1]`.
It currently filters after exact distance calculation. This is a semantic
contract, not a performance promise.

## Input policy

The facade accepts strings, bytes and sequence-like values. The pure-Python and
bundled internal implementations support general sequences. Optional external
backends can impose narrower runtime type constraints; fail-soft mode can then
fall back to Python.

No Unicode normalization or case folding is implicit. Text can be prepared by
name: `normalize=` (`"NFC"`, `"NFKC"`, `"casefold"`) and `units="grapheme"`, in
every public distance and ranking function (`LV-003`).

- `_text_preparer` checks both options once per call and prepares every input
  before a backend is chosen. No backend knows the options, so all of them give
  the same result, and a length is always the length of what was compared.
- `"casefold"` is Unicode's canonical caseless match: decompose, fold, compose.
  `str.casefold` alone keeps a joined and a separate accent apart.
- In `rank()`, `key=` runs first and sees the choices only. The options are then
  applied to the query and to what `key=` returned.
- Graphemes come from the optional package `regex` (`\X`). Without it the call
  raises; it never counts another way. A Unicode table of our own was refused:
  it would need an update with each Unicode version.
- With either option, anything that is not a `str` raises `TypeError`.

## Rows of numbers

Time warping has a file of its own, `_dtw.py` (`LV-004`). It shares no code with
the text functions: the elements, the options and the errors are other ones.

- **Definition.** Squared differences, summed over the channels, root at the
  end. So the number has the unit of the rows, and `window=0` with equal lengths
  is the Euclidean distance.
- **One way to compute it.** Cells with the same `i + j` do not need each other,
  so NumPy computes the table by its diagonals, and only the last two are kept.
  There is no `backend=`: nothing else is there to choose yet.
- **A window that is too small is an error** that names the smallest one that
  works. Making it wider in silence would give another distance than asked for.
- **The limit is counted in table cells** (`max_cells`, 100 million), before the
  first one is computed, over all pairs of a table. It bounds the time, and in
  `dtw_path` also the memory, at one byte for each cell.
- **Equal costs** go back in both rows first, then in `a`, then in `b`.
- **Empty rows are an error**, also two of them: a missing curve is not equal to
  another missing curve.
- **Too large is an error, too small is not.** The square of a difference below
  about 1e-162 is 0 in `float64`, and nothing tells it from a true 0. An error
  for it would also stop rows in which such a value does not matter. The docs
  say it, as `numpy.linalg.norm` has the same limit.
- **No scaling to mean 0 and spread 1**, only a page of the guide that says why
  one usually does it.
- NumPy is imported inside the functions, so the import stays as fast as it was.

## Corpus boundary

Levenshtein imports nothing from `scikitplot.corpus`. Corpus owns the adapter,
`scikitplot.corpus.make_levenshtein_ranker`, and imports this module only when
that ranker is built.

## Non-goals

- Damerau-Levenshtein/transpositions;
- weighted edit operations in the public facade;
- tokenization/normalization hidden inside distance;
- approximate median strings;
- a broad clone of `rapidfuzz.process`;
- automatic GPL backend selection.
