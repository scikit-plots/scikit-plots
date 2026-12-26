# scikitplot/annoy/tests/test___init__.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Tests of ``scikitplot/annoy/__init__.py``: what importing the index loads.

An index is built, searched and pickled with NumPy and the compiled extension.
scikit-learn, SciPy and pandas belong to single features, which load them at
their first use. One import at the top of one module undoes that for everybody,
and no other test would notice it.

Notes
-----
**Developer notes.** ``sys.modules`` of the test process is of no use here:
pytest and the other tests have loaded these libraries long before. Every check
runs in a fresh interpreter. The probe imports :mod:`scikitplot` first, so it
reports what the index adds, not what the parent package does.

"Not installed" is played with a finder that refuses the package, in front of
all others. So the tests need no environment of their own, and the error is the
one that Python itself raises for a missing package.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

#: Libraries that an index can do without.
HEAVY = ("matplotlib", "pandas", "scipy", "sklearn")

#: Runs first in each child: ``report`` prints a value as the last line.
PRELUDE = """
import json, pickle, sys

def refuse(*names):
    class Finder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if fullname.partition(".")[0] in names:
                raise ModuleNotFoundError(
                    "No module named " + repr(fullname), name=fullname
                )
            return None
    sys.meta_path.insert(0, Finder)

def loaded():
    return sorted(m for m in {heavy!r} if m in sys.modules)

def report(value):
    print(json.dumps(value))

def new_index(built=True):
    index = Index(3, "angular")
    for i in range(20):
        index.add_item(i, [float(i), 1.0, 2.0])
    if built:
        index.build(5)
    return index

QUERY = [3.0, 1.0, 2.0]
import scikitplot
before = loaded()
"""

#: What a user does with an index; ``answers`` holds plain numbers.
USE = """
index = new_index()
again = pickle.loads(pickle.dumps(index))
answers = [
    list(index.get_nns_by_vector(QUERY, 3)),
    list(index.get_nns_by_item(0, 3)),
    [int(i) for i in index.query_by_vector(QUERY, 3)],
    [int(i) for i in index.query_by_item(0, 3, exclude_self=True)],
    index.query_vectors_by_item(0, 2).tolist(),
    [a.tolist() for a in index.kneighbors([QUERY], n_neighbors=3)],
    [int(i) for i in again.query_by_vector(QUERY, 3)],
]
"""


def _child(source):
    """
    Run ``source`` after :data:`PRELUDE` in a fresh interpreter.

    Parameters
    ----------
    source : str
        Python code that calls ``report`` once.

    Returns
    -------
    object
        The reported value.
    """
    done = subprocess.run(
        [sys.executable, "-c", PRELUDE.replace("{heavy!r}", repr(HEAVY)) + source],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "statement",
    [
        "import scikitplot.annoy",
        "from scikitplot.annoy import *",
        "from scikitplot.annoy._mixins import VectorOpsMixin",
    ],
    ids=["package", "every-public-name", "mixins"],
)
def test_the_import_loads_nothing_heavy(statement):
    found = _child(statement + "\nreport([before, loaded()])")
    assert found == [[], []]


def test_building_searching_and_pickling_load_nothing_heavy():
    found = _child(
        "from scikitplot.annoy import Index\n" + USE + "report([loaded(), answers])"
    )
    assert found[0] == []
    assert len(found[1]) == 7


class TestWithoutScikitLearn:
    """scikit-learn is not installed: an index works, and what cannot says why."""

    def test_the_answers_are_the_same(self):
        use = "from scikitplot.annoy import Index\n" + USE + "report(answers)"
        assert _child("refuse('sklearn')\n" + use) == _child(use)

    @pytest.mark.parametrize(
        "query",
        [
            "query_by_item(0, 3)",
            "query_by_vector(QUERY, 3)",
            "query_vectors_by_item(0, 3)",
            "query_vectors_by_vector(QUERY, 3)",
            "kneighbors([QUERY], n_neighbors=3)",
        ],
    )
    def test_a_search_before_the_build_says_both(self, query):
        kind, name, text, cause = _child(
            "refuse('sklearn')\n"
            "from scikitplot.annoy import Index\n"
            "index = new_index(built=False)\n"
            "try:\n"
            f"    index.{query}\n"
            "except Exception as e:\n"
            "    report([type(e).__name__, getattr(e, 'name', None), str(e),\n"
            "            type(e.__cause__).__name__])\n"
        )
        assert (kind, name) == ("ModuleNotFoundError", "sklearn")
        assert "Call build(...) before querying" in text
        assert "needs scikit-learn, which is missing" in text
        assert "pip install scikit-learn" in text
        assert cause == "ModuleNotFoundError"


def test_a_search_before_the_build_is_still_a_not_fitted_error():
    pytest.importorskip("sklearn")
    module, bases = _child(
        "from scikitplot.annoy import Index\n"
        "index = new_index(built=False)\n"
        "try:\n"
        "    index.query_by_item(0, 3)\n"
        "except Exception as e:\n"
        "    report([type(e).__module__ + '.' + type(e).__name__,\n"
        "            [isinstance(e, ValueError), isinstance(e, AttributeError)]])\n"
    )
    assert module == "sklearn.exceptions.NotFittedError"
    assert bases == [True, True]
