# lean/_similar.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Near-duplicate statements: results whose shapes share most of their token pairs.

Two theorems of one statement shape are found by discovery
(``statement_shapes``). Two that differ in a few tokens (a hypothesis more,
an operator changed, a lemma restated with other names) are not: this
module finds every pair of results whose shapes have a Jaccard similarity
of at least a threshold, over the sets of adjacent token pairs.

The search is exact: every pair at or above the threshold is found, and
none below. Sets are compared by *prefix filtering*: with the tokens of
every set put in one global order (rarest first), two sets that share at
least ``o`` tokens share the first ``k`` of them within the first
``|x| - o + k`` tokens of ``x`` and the first ``|y| - o + k`` of ``y``: only
``o - k`` shared tokens come later in each. So only sets sharing ``k``
tokens there are compared, and those of sizes that cannot reach the
threshold are not. No hashing decides what is found.

With ``k = 1`` a pair is compared for one token in common, and at low
thresholds, where prefixes are long, most pairs that are compared have no
more than that. ``k`` is :data:`SHARED`: the prefixes are a little longer
and far fewer pairs are compared. :mod:`._similar_scipy` counts the shared
tokens as a sparse matrix product; it finds the same pairs.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from itertools import chain, compress
from typing import TYPE_CHECKING, Any

from ._index import (
    PRODUCER,
    _batch_size,
    _listing,
    _positive,
    _read_file,
    _reading_pool,
)

if TYPE_CHECKING:  # pragma: no cover
    from ._index import LeanIndex

__all__: list[str] = []

#: What a near-duplicate report measures, recorded on every report.
MEASURE = "jaccard of adjacent token pairs of statement shapes"

#: Tokens two sets share within their prefixes before they are compared
#: (fewer when the smaller overlap a pair needs is fewer). Any value finds
#: the same pairs; on mathlib4, 3 is the fastest or close to it from 0.5 up.
SHARED = 3

#: Marks the start and end of a shape, so its first and last tokens count.
_EDGE = "\x02"

#: Where a declaration record (:func:`._index._compact`) holds its shape tokens.
_TOKENS = 13


def _pairs_of(tokens: list[str]) -> frozenset[str]:
    """Return the adjacent token pairs of a shape, its two ends marked."""
    marked = [_EDGE, *tokens, _EDGE]
    return frozenset(f"{a}\x00{b}" for a, b in zip(marked, marked[1:]))


def _file_shapes(arguments: tuple[Any, ...]) -> list[tuple[int, frozenset[str]]]:
    """
    Return ``(line_start, token pairs)`` of the results a file states.

    The work a worker process does: the file is read as the index reads it
    (:func:`._index._read_file`, shapes kept), so each shape is the one the
    index digested, and the results starting on the *wanted* lines are
    kept. A file that cannot be read, or is skipped, gives nothing.
    """
    path, label, settings, wanted = arguments
    outcome = _read_file(path, label, settings)
    if outcome[0] != "ok":
        return []
    return [
        (record[2], _pairs_of(list(record[_TOKENS])))
        for record in outcome[1]
        if len(record) > _TOKENS and record[_TOKENS] and record[2] in wanted
    ]


def similar_pairs(
    sets: list[array], threshold: Fraction
) -> list[tuple[int, int, int, int]]:
    """
    Return ``(i, j, shared, union)`` for every pair of *sets* of Jaccard >= *threshold*.

    Each set is an ``array`` of distinct token numbers, sorted by the
    global order (rarest first); ``i < j``. Exact: the same pairs as
    comparing every two sets, found by prefix filtering (see the module
    docstring).

    Sets are taken smallest first, so a set ``x`` meets only sets ``y`` no
    larger than it. A pair of Jaccard ``t`` shares at least
    ``t (|x| + |y|) / (1 + t)`` tokens: ``ceil(t |x|)`` or more, since
    ``|y| >= t |x|``, which gives the prefix ``x`` is looked up with; and
    ``ceil(2t / (1 + t) |y|)`` or more, since ``|x| >= |y|``, which gives the
    prefix ``y`` is indexed under.
    """
    num, den = threshold.numerator, threshold.denominator
    order = sorted(range(len(sets)), key=lambda i: (len(sets[i]), i))
    sizes = [len(sets[i]) for i in order]
    # token -> places (in *order*) of the sets indexed under it, ascending.
    inverted: dict[int, list[int]] = {}
    found = []
    for place, i in enumerate(order):
        x, size = sets[i], sizes[place]
        if not size:
            continue
        # Integers only (ceil(a / b) is -(-a // b)): t is num / den.
        least = -(-num * size // den)
        common = min(SHARED, least)
        # Smaller sets are too small for x and for every later, larger set.
        start = bisect_left(sizes, least)
        held = []
        for token in x[: size - least + common]:
            places = inverted.get(token)
            if places and places[0] < start:
                del places[: bisect_left(places, start)]
            if places:
                held.append(places)
        if len(held) >= common:
            counts = Counter(chain.from_iterable(held))
            mine = set(x)
            for other in compress(counts, map(common.__le__, counts.values())):
                j = order[other]
                shared = len(mine.intersection(sets[j]))
                union = size + sizes[other] - shared
                if shared * den >= num * union:
                    found.append((min(i, j), max(i, j), shared, union))
        for token in x[: size + (-2 * num * size // (num + den)) + SHARED]:
            inverted.setdefault(token, []).append(place)
    return found


def _ranked(shapes: list[tuple[int, array]], names: list[str]) -> list[array]:
    """
    Return each set's pair numbers renumbered in the global order, sorted.

    Rarest first, ties by the pair's text: prefixes then hold rare pairs,
    so few sets share one, and the order does not depend on reading order.
    """
    counts = Counter(i for _node, ids in shapes for i in ids)
    rank = array("i", bytes(4 * len(names)))
    for r, i in enumerate(sorted(counts, key=lambda i: (counts[i], names[i]))):
        rank[i] = r
    return [array("i", sorted(rank[i] for i in ids)) for _node, ids in shapes]


def _threshold(value: Any) -> Fraction:
    """Validate ``threshold``: a number in (0, 1], kept as an exact fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError(  # noqa: TRY004  (every option error is a ValueError)
            f"LeanIndex: threshold must be a number in (0, 1]; got {value!r}."
        )
    exact = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
    if not 0 < exact <= 1:
        raise ValueError(
            f"LeanIndex: threshold must be a number in (0, 1]; got {value!r}."
        )
    return exact


def near_duplicates(  # noqa: PLR0913
    index: LeanIndex,
    *,
    threshold: float = 0.8,
    layer: str | None = None,
    against: str | None = None,
    min_pairs: int = 4,
    top: int = 50,
) -> dict[str, Any]:
    """Find near-duplicate statements; see :meth:`LeanIndex.near_duplicates`."""
    exact = _threshold(threshold)
    _positive(min_pairs, "min_pairs")
    _positive(top, "top")
    index._canonical()
    mine, theirs = index._scope(layer), index._scope(against)
    wanted_files = None if mine is None or theirs is None else mine | theirs
    shapes, names, unread = _read_shapes(index, wanted_files, min_pairs)
    nodes = [node for node, _ids in shapes]
    sets = _ranked(shapes, names)
    del shapes, names

    if index._graph == "scipy":
        from . import _similar_scipy  # noqa: PLC0415  (optional dependency)

        search = _similar_scipy.similar_pairs
    else:
        search = similar_pairs

    def side(node: int, scope: frozenset[int] | None) -> bool:
        return scope is None or index._file[node] in scope

    pairs = []
    for i, j, shared, union in search(sets, exact):
        a, b = nodes[i], nodes[j]
        if index._shape_of.get(a) == index._shape_of.get(b):
            continue  # one shape: discovery's statement_shapes lists them
        if not (
            (side(a, mine) and side(b, theirs)) or (side(b, mine) and side(a, theirs))
        ):
            continue
        pairs.append((Fraction(shared, union), min(a, b), max(a, b), shared, union))
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
    listed = pairs[:top]
    statements = _statements(index, {n for p in listed for n in p[1:3]})
    items = []
    for similarity, a, b, shared, union in listed:
        items.append(
            {
                "similarity": round(float(similarity), 4),
                "shared_pairs": shared,
                "pairs_in_either": union,
                "a": {**index._location(a), "statement": statements.get(a)},
                "b": {**index._location(b), "statement": statements.get(b)},
            }
        )
    return {
        "report": "near_duplicates",
        "producer": PRODUCER,
        "measure": MEASURE,
        "threshold": float(exact),
        "layer": layer,
        "against": against,
        "min_pairs": min_pairs,
        "statements_compared": len(sets),
        "files_not_read": _listing(unread, top),
        "pairs": {"count": len(pairs), "items": items, "cut": len(pairs) > top},
    }


def _read_shapes(
    index: LeanIndex, files: frozenset[int] | None, min_pairs: int
) -> tuple[list[tuple[int, array]], list[str], list[str]]:
    """
    Return ``(node, pair numbers)`` per result, the pairs' text, and the files not read.

    Only results with a statement shape (``_shape_of``) and at least
    *min_pairs* token pairs are kept, only from *files* (``None``: every
    file); a file with no known path is listed as not read. Files are read
    with the index's ``workers``; each pair's text is kept once, and each
    set as an array of the pairs' numbers.
    """
    shapes: list[tuple[int, array]] = []
    numbers: dict[str, int] = {}

    def keep(node: int, pairs: frozenset[str]) -> None:
        if len(pairs) >= min_pairs:
            ids = [numbers.setdefault(p, len(numbers)) for p in sorted(pairs)]
            shapes.append((node, array("i", ids)))

    if index._keep_shapes:  # kept when read: no file is read again
        return (*_kept_shapes(index, files, min_pairs), [])
    wanted: dict[int, set[int]] = {}
    for node in sorted(index._shape_of):
        f = index._file[node]
        if files is None or f in files:
            wanted.setdefault(f, set()).add(index._start[node])
    jobs = []
    unread = []
    for f in sorted(wanted):
        path = index._paths[f]
        if path is None:
            unread.append(index._labels[f])
            continue
        settings = (*index._settings(index._layer_of[f])[:4], True)
        jobs.append((f, (path, index._labels[f], settings, wanted[f])))
    workers = index._workers
    with _reading_pool(workers, len(jobs)) as pool:
        arguments = [job for _f, job in jobs]
        results = (
            pool.map(_file_shapes, arguments, chunksize=_batch_size(len(jobs), workers))
            if pool is not None
            else map(_file_shapes, arguments)
        )
        for (f, _job), found in zip(jobs, results):
            starts = {index._start[n]: n for n in _nodes_of(index, f)}
            for start, pairs in found:
                node = starts.get(start)
                if node is not None and node in index._shape_of:
                    keep(node, pairs)
    shapes.sort(key=lambda item: item[0])
    return shapes, list(numbers), unread


def _kept_shapes(
    index: LeanIndex, files: frozenset[int] | None, min_pairs: int
) -> tuple[list[tuple[int, array]], list[str]]:
    """
    :func:`_read_shapes` from the shapes the index kept (``keep_shapes``).

    Pairs are numbered from the kept token numbers, and a pair's text (what
    breaks ties in the global order) is built once per distinct pair: the
    same sets and texts as reading the files gives.
    """
    names = index._st_names
    edge = len(names)  # the number of the start and end mark
    width = edge + 1
    ptr, data = index._st_ptr, index._st_data
    numbers: dict[int, int] = {}
    texts: list[str] = []
    shapes: list[tuple[int, array]] = []
    for node in sorted(index._shape_of):
        if files is not None and index._file[node] not in files:
            continue
        marked = [edge, *data[ptr[node] : ptr[node + 1]], edge]
        keys = {a * width + b for a, b in zip(marked, marked[1:])}
        if len(keys) < min_pairs:
            continue
        ids = []
        for key in keys:
            found = numbers.get(key)
            if found is None:
                found = numbers[key] = len(texts)
                a, b = divmod(key, width)
                texts.append(
                    f"{_EDGE if a == edge else names[a]}\x00{_EDGE if b == edge else names[b]}"
                )
            ids.append(found)
        ids.sort()
        shapes.append((node, array("i", ids)))
    return shapes, texts


def _nodes_of(index: LeanIndex, file_id: int) -> range:
    first = index._first_node[file_id]
    last = (
        index._first_node[file_id + 1]
        if file_id + 1 < len(index._first_node)
        else len(index._name)
    )
    return range(first, last)


def _statements(index: LeanIndex, nodes: set[int]) -> dict[int, str]:
    """Quote the statements of *nodes* (proofs left out), reading their files once."""
    from ._discovery import _Discovery  # noqa: PLC0415  (imports this module's parent)

    run = _Discovery(index, top=1, min_instances=1)
    run.statement_of(nodes)
    return run.statements


def render(report: dict[str, Any]) -> str:
    """Render a near-duplicate report as Markdown, every item with ``file:line``."""
    scope = ""
    if report["layer"] is not None or report["against"] is not None:
        scope = f" (layer {report['layer']!r} against {report['against']!r})"
    out = [
        "# Near-duplicate statements" + scope,
        "",
        (
            f"{report['pairs']['count']:,} pair(s) of results whose statement shapes"
            f" share at least {report['threshold']:.0%} of their token pairs, among"
            f" {report['statements_compared']:,} statements. Results of one shape"
            " are listed by discovery (statement shapes), not here."
        ),
    ]
    for pair in report["pairs"]["items"]:
        a, b = pair["a"], pair["b"]
        out += [
            "",
            f"## {pair['similarity']:.0%}: `{a['declaration']}` and `{b['declaration']}`",
            f"- {a['file']}:{a['line_start']}",
            f"- {b['file']}:{b['line_start']}",
        ]
        for item in (a, b):
            if item.get("statement"):
                out += ["", "```lean", item["statement"], "```"]
    if report["pairs"]["cut"]:
        out += ["", "(list cut)"]
    unread = report["files_not_read"]
    if unread["count"]:
        out += ["", f"{unread['count']} file(s) not read (no known path)."]
    return "\n".join(out) + "\n"
