# scikitplot/lean/_similar_scipy.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The near-duplicate search of an index made with ``graph="scipy"``.

The same prefix filtering as :func:`._similar.similar_pairs`, and the same
pairs. What it counts one by one, the tokens two sets share within their
prefixes, is one sparse matrix product here: the looked-up prefixes times
the indexed ones. The pairs that share enough are then counted in full,
many at a time.

Notes
-----
**User.** Chosen with ``LeanIndex(graph="scipy")``; the report is the same
one. It pays at low thresholds, where many sets share a few tokens.

**Developer.** Every comparison with the threshold is read from a table made
with Python integers, so a threshold with a long decimal expansion cannot
overflow. Work is cut into pieces of bounded size (:data:`_HITS`,
:data:`_CELLS`, :data:`_TOKENS`); the pieces decide memory and speed, never
what is found.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix

from ._similar import SHARED

if TYPE_CHECKING:  # pragma: no cover
    from array import array
    from fractions import Fraction

__all__: list[str] = []

#: Most prefix tokens in common one product counts (it keeps 8 bytes per pair).
_HITS = 2**23

#: Most cells of the table saying which set holds which token (1 byte each).
_CELLS = 2**25

#: Most tokens looked up in that table at once.
_TOKENS = 2**20


def similar_pairs(
    sets: list[array], threshold: Fraction
) -> list[tuple[int, int, int, int]]:
    """
    Return ``(i, j, shared, union)`` for every pair of *sets* of Jaccard >= *threshold*.

    As :func:`._similar.similar_pairs`: the same input and the same pairs,
    in another order.
    """
    num, den = threshold.numerator, threshold.denominator
    sizes = np.fromiter((len(x) for x in sets), dtype=np.int64, count=len(sets))
    if not sizes.any():
        return []
    order = np.argsort(sizes, kind="stable")
    sizes = sizes[order]
    largest = int(sizes[-1])
    # Integers only (ceil(a / b) is -(-a // b)): t is num / den. least[u] is
    # the fewest shared tokens of a pair with u tokens in either set.
    least = np.array([-(-num * u // den) for u in range(2 * largest + 1)], np.int64)
    fewest = np.array(
        [-(-2 * num * u // (num + den)) for u in range(largest + 1)], np.int64
    )
    tokens = np.concatenate([np.asarray(sets[i], dtype=np.int64) for i in order])
    ends = np.cumsum(sizes)
    starts = ends - sizes
    width = int(tokens.max()) + 1

    def prefixes(lengths: np.ndarray) -> csr_matrix:
        lengths = np.minimum(lengths, sizes)
        at = _ranges(starts, lengths)
        return csr_matrix(
            (np.ones(len(at), np.int32), tokens[at], np.append(0, np.cumsum(lengths))),
            shape=(len(sizes), width),
        )

    common = np.minimum(SHARED, least[sizes])
    looked_up = prefixes(sizes - least[sizes] + common)
    indexed = prefixes(sizes - fewest[sizes] + SHARED)
    # What each row of the product can hold at most, to cut it into blocks.
    held = np.bincount(indexed.indices, minlength=width)[looked_up.indices]
    hits = np.append(0, np.cumsum(held, dtype=np.int64))[looked_up.indptr]
    rows = max(1, _CELLS // width)
    # holds[r * width + t]: does the r-th set of the rows looked at hold t.
    holds = np.zeros(min(rows, len(sizes)) * width, dtype=bool)

    found = []
    for first, last in _pieces(hits[1:], _HITS):
        # Sizes ascend: a set meets no larger one, and none too small for it.
        start = int(np.searchsorted(sizes, least[sizes[first]]))
        product = (looked_up[first:last] @ indexed[start:last].T).tocsr()
        enough = np.repeat(common[first:last], np.diff(product.indptr))
        kept = np.flatnonzero(product.data >= enough)
        a = np.searchsorted(product.indptr, kept, side="right") - 1 + first
        b = product.indices[kept].astype(np.int64) + start
        del product, enough
        kept = (b < a) & (sizes[b] >= least[sizes[a]])
        a, b = a[kept], b[kept]
        for low in range(first, last, rows):
            high = min(low + rows, last)
            at = _ranges(starts[low:high], sizes[low:high])
            cells = np.repeat(np.arange(high - low) * width, sizes[low:high])
            cells += tokens[at]
            holds[cells] = True
            c, d = np.searchsorted(a, (low, high))
            for e, f in _pieces(np.cumsum(sizes[b[c:d]]), _TOKENS):
                x, y = a[c + e : c + f], b[c + e : c + f]
                n = sizes[y]
                at = np.repeat((x - low) * width, n) + tokens[_ranges(starts[y], n)]
                shared = np.add.reduceat(holds[at], np.cumsum(n) - n, dtype=np.int64)
                union = sizes[x] + n - shared
                near = shared >= least[union]
                i, j = order[x[near]], order[y[near]]
                found += zip(
                    np.minimum(i, j).tolist(),
                    np.maximum(i, j).tolist(),
                    shared[near].tolist(),
                    union[near].tolist(),
                )
            holds[cells] = False
    return found


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Return ``starts[k], starts[k] + 1, ...``, *lengths[k]* of them, for every k."""
    ends = np.cumsum(lengths)
    total = int(ends[-1]) if len(ends) else 0
    return np.arange(total) + np.repeat(starts - (ends - lengths), lengths)


def _pieces(totals: np.ndarray, most: int) -> list[tuple[int, int]]:
    """
    Cut a list of items into consecutive ``(first, last)`` pieces.

    *totals* are the items' running totals. A piece adds at most *most*,
    or is one item that alone adds more.
    """
    pieces = []
    first, before = 0, 0
    while first < len(totals):
        last = int(np.searchsorted(totals, before + most, side="right"))
        last = max(last, first + 1)
        pieces.append((first, last))
        first, before = last, int(totals[last - 1])
    return pieces
