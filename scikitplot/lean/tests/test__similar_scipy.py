# lean/tests/test__similar_scipy.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
``graph="scipy"`` gives exactly the near-duplicates the standard library gives
==============================================================================

The sparse-product search is compared with comparing every two sets, on
random sets, whatever the size of the pieces it works in; and the reports
of both backends are compared as JSON. Skipped without NumPy and SciPy.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
from array import array
from fractions import Fraction

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy.sparse")

from .. import _similar_scipy  # noqa: E402
from .._index import LeanIndex, main  # noqa: E402
from .._similar_scipy import similar_pairs  # noqa: E402
from .test__similar import SOURCE, _brute, _many, _write  # noqa: E402

THRESHOLDS = (Fraction(1, 100), Fraction(1, 3), Fraction(1, 2), Fraction(4, 5), Fraction(1))


def _random_sets(rng):
    vocabulary = rng.randint(3, 30)
    return [
        set(rng.sample(range(vocabulary), rng.randint(0, min(vocabulary, 12))))
        for _ in range(rng.randint(2, 70))
    ]


def _arrays(raw):
    return [array("i", sorted(found)) for found in raw]


def _expected(raw, threshold):
    """Every pair, two empty sets left out: they have no similarity."""
    kept = [i for i, found in enumerate(raw) if found]
    pairs = _brute([raw[i] for i in kept], threshold)
    return sorted((kept[i], kept[j], shared, union) for i, j, shared, union in pairs)


@pytest.mark.parametrize("pieces", [None, 1, 7, 100])
@pytest.mark.parametrize("seed", range(6))
def test_the_product_finds_what_comparing_every_pair_finds(monkeypatch, seed, pieces):
    if pieces is not None:
        for limit in ("_HITS", "_CELLS", "_TOKENS"):
            monkeypatch.setattr(_similar_scipy, limit, pieces)
    rng = random.Random(seed)
    for _ in range(6):
        raw = _random_sets(rng)
        for threshold in THRESHOLDS:
            found = similar_pairs(_arrays(raw), threshold)
            assert sorted(found) == _expected(raw, threshold)


def test_no_sets_and_empty_sets_give_no_pair():
    assert similar_pairs([], Fraction(1, 2)) == []
    assert similar_pairs([array("i"), array("i")], Fraction(1, 2)) == []


def test_a_threshold_with_many_digits_is_compared_exactly():
    # 0.6666666666666666 has a denominator of 5 * 10**15: times 3,000 tokens it
    # is past 2**63. 2,000 of 3,000 reach it; they do not reach the number after.
    low, high = Fraction("0.6666666666666666"), Fraction("0.6666666666666667")
    sets = [array("i", range(2500)), array("i", [*range(2000), *range(2500, 3000)])]
    assert similar_pairs(sets, low) == [(0, 1, 2000, 3000)]
    assert similar_pairs(sets, high) == []


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.8, 1.0])
def test_the_report_is_the_standard_library_report(tmp_path, threshold):
    root = _many(_write(tmp_path / "p", SOURCE))
    reports = [
        LeanIndex.from_folder(root, graph=graph).near_duplicates(threshold=threshold)
        for graph in ("python", "scipy")
    ]
    assert json.dumps(reports[0]) == json.dumps(reports[1])


def test_graph_scipy_chooses_the_product(tmp_path, monkeypatch):
    root = _many(_write(tmp_path / "p", SOURCE))
    calls = []

    def counted(sets, threshold):
        calls.append(len(sets))
        return similar_pairs(sets, threshold)

    monkeypatch.setattr(_similar_scipy, "similar_pairs", counted)
    for graph in ("python", "numpy"):
        LeanIndex.from_folder(root, graph=graph).near_duplicates(threshold=0.5)
    assert calls == []
    report = LeanIndex.from_folder(root, graph="scipy").near_duplicates(threshold=0.5)
    assert calls == [report["statements_compared"]]


def test_the_command_line_searches_with_scipy(tmp_path):
    root = _many(_write(tmp_path / "p", SOURCE))
    texts = []
    for graph in ("python", "scipy"):
        out = io.StringIO()
        options = ["--near-duplicates", "--threshold", "0.5", "--graph", graph, "--json"]
        with contextlib.redirect_stdout(out):
            assert main([str(root), *options]) == 0
        texts.append(out.getvalue())
    assert texts[0] == texts[1]
    assert json.loads(texts[0])["pairs"]["count"] > 2
