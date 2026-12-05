#!/usr/bin/env python3
"""
Snapshot what the preprocessing encoders do on a fixed set of cases, and compare two snapshots.

A change under the encoders (``scikitplot.utils._encode``, a scikit-learn
helper, ``_encoders.py`` itself) can alter an encoded output, a feature name
or an error message that no unit test pins. This tool runs one fixed list of
cases (:data:`CASES`) and records each outcome: the categories, the
transformed output, the feature names, or the exception type and message,
and the warnings. Take a snapshot with the tree before the change and one
with the tree after it, then compare them: every case whose outcome changed
is listed. With ``--seeds`` each case also runs in child processes under
several string hash seeds (``PYTHONHASHSEED``): a case whose outcome depends
on the seed (set iteration order in a message, say) is reported as unstable.

Usage
-----
::

    PYTHONPATH=<tree before> python encoder_snapshot.py snapshot --out before.json [--seeds 0,1,2]
    PYTHONPATH=<tree after>  python encoder_snapshot.py snapshot --out after.json  [--seeds 0,1,2]
    python encoder_snapshot.py compare before.json after.json [--json]
    python encoder_snapshot.py cases                 # list the case names

``compare`` exits 1 when a case changed, was added or removed, or is
unstable in either snapshot, and 0 otherwise.

Notes
-----
**User notes.** ``PYTHONPATH`` points at a checkout or a stand-in parent
(``tools/maint_tools/submodule_check.py standin preprocessing DEST
--with-auto``) holding the tree to snapshot; the compiled build is not
needed. A difference is not a failure by itself: each one is either
explained in the pull request (and pinned by a test) or fixed.

**What is recorded per case**: ``outcome`` (``ok`` with ``categories``,
``T`` and, for a second input, ``T2``, plus ``names``; or ``raise`` with
``type`` and ``message``), ``warnings`` (sorted ``Category: message``),
and, with ``--seeds``, ``stable`` and the ``seeds`` used. Arrays are
recorded as nested lists of ``repr`` strings, so ``nan``, ``None`` and
dtypes compare exactly.

**Developer notes.** :func:`run_cases` takes the encoder factory and the
array builder as arguments, so this module imports nothing from
``scikitplot`` (or NumPy) until the command line runs, and its tests need no
build. Only the standard library is used at import time; Python 3.8 and
newer.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

#: Marker values in :data:`CASES`: replaced by ``None`` / ``float("nan")``.
NONE, NAN = "<None>", "<nan>"

#: Each case: ``X`` (rows), optional ``X2`` (a second input to transform),
#: ``dtype`` (``"object"``, ``"float"``, ``"int"`` or ``None`` for a plain
#: list), ``kwargs`` for ``DummyCodeEncoder``, and optional ``inverse``
#: (``True`` also records ``inverse_transform`` of the first output as
#: ``inv``; opt-in so older cases keep their record shape).
CASES = [
    {"name": "auto_basic", "X": [["a|b"], ["b"], ["c|a"]]},
    {"name": "auto_unknown_error", "X": [["a|b"], ["b"], ["c|a"]], "X2": [["d"]]},
    {"name": "auto_unknown_ignore", "X": [["a|b"], ["b"], ["c|a"]], "X2": [["d|a"]],
     "kwargs": {"handle_unknown": "ignore"}},
    {"name": "auto_none_nan", "X": [["a"], [NONE], [NAN], ["b|a"]], "dtype": "object"},
    {"name": "cats_ok", "X": [["a|b"], ["b"], ["c|a"]], "kwargs": {"categories": [["a", "b", "c"]]}},
    {"name": "cats_unknown_1", "X": [["a|b"], ["b"], ["c|a"]], "kwargs": {"categories": [["a", "b"]]}},
    {"name": "cats_unknown_2", "X": [["a|b"], ["x"], ["c"]], "kwargs": {"categories": [["a", "b"]]}},
    {"name": "cats_unknown_3", "X": [["z|y"], ["x"], ["a"]], "kwargs": {"categories": [["a"]]}},
    {"name": "cats_unknown_ignore", "X": [["a|b"], ["b"], ["c|a"]],
     "kwargs": {"categories": [["a", "b"]], "handle_unknown": "ignore"}},
    {"name": "cats_unknown_none", "X": [["a"], [NONE]], "dtype": "object", "kwargs": {"categories": [["a"]]}},
    {"name": "cats_unknown_nan", "X": [["a"], [NAN]], "dtype": "object", "kwargs": {"categories": [["a"]]}},
    {"name": "cats_none_nan_known", "X": [["a"], [NONE], [NAN]], "dtype": "object",
     "kwargs": {"categories": [["a", NONE, NAN]]}},
    {"name": "cats_unknown_none_nan", "X": [["a"], [NONE], [NAN]], "dtype": "object",
     "kwargs": {"categories": [["a"]]}},
    {"name": "cats_mixed_unknown", "X": [["a"], [1]], "dtype": "object", "kwargs": {"categories": [["a"]]}},
    {"name": "cats_dup", "X": [["a|b"], ["b"], ["c|a"]], "kwargs": {"categories": [["a", "a"]]}},
    {"name": "two_cols", "X": [["a|b", "x"], ["b", "y|x"]], "dtype": "object"},
    {"name": "two_cols_cats_unknown", "X": [["a|b", "x"], ["b", "q"]], "dtype": "object",
     "kwargs": {"categories": [["a", "b"], ["x", "y"]]}},
    {"name": "min_freq", "X": [["a"], ["a"], ["b"], ["c|a"]], "kwargs": {"min_frequency": 2}},
    {"name": "max_cats", "X": [["a"], ["a"], ["b"], ["c|a"]], "kwargs": {"max_categories": 2}},
    {"name": "drop_first", "X": [["a|b"], ["b"], ["c|a"]], "kwargs": {"drop": "first"}},
    {"name": "dense_out", "X": [["a|b"], ["b"], ["c|a"]], "kwargs": {"sparse_output": False}},
    {"name": "int_col", "X": [[1], [2], [1]], "dtype": "int"},
    {"name": "int_col_cats_unknown", "X": [[1], [2], [3]], "dtype": "int", "kwargs": {"categories": [[1, 2]]}},
    {"name": "float_nan_cats_unknown", "X": [[1.0], [NAN], [NAN]], "dtype": "float",
     "kwargs": {"categories": [[1.0]]}},
    # Output-layout contract (PRE-DCE-001..004): width == names, inverse agrees.
    {"name": "layout_shared_label_two_cols", "X": [["x", "x"], ["y", "z"]], "dtype": "object",
     "inverse": True},
    {"name": "layout_min_freq_inverse", "X": [["a"], ["a"], ["b"], ["c|a"]],
     "kwargs": {"min_frequency": 2}, "inverse": True},
    {"name": "layout_max_cats_inverse", "X": [["a"], ["a"], ["b"], ["c|a"]],
     "kwargs": {"max_categories": 2}, "inverse": True},
    {"name": "layout_drop_first_inverse", "X": [["a|b"], ["b"], ["c|a"]],
     "kwargs": {"drop": "first"}, "inverse": True},
    {"name": "layout_drop_frequent_with_group", "X": [["x"], ["x"], ["w"], ["w"], ["y"], ["z"]],
     "kwargs": {"drop": ["w"], "min_frequency": 2}, "inverse": True},
    {"name": "layout_drop_infrequent_rejected", "X": [["x"], ["x"], ["y"], ["z"]],
     "kwargs": {"drop": ["y"], "min_frequency": 2}},
    {"name": "layout_all_infrequent_drop_first", "X": [["a"], ["b|c"]],
     "kwargs": {"min_frequency": 5, "drop": "first"}, "inverse": True},
    {"name": "layout_unknown_to_infrequent", "X": [["a"], ["a"], ["b"]], "X2": [["q"], ["a|q"]],
     "kwargs": {"min_frequency": 2, "handle_unknown": "infrequent_if_exist"}},
    {"name": "layout_unknown_warn_two_cols", "X": [["a", "x"]], "X2": [["a", "q"]],
     "dtype": "object", "kwargs": {"handle_unknown": "warn"}},
    {"name": "layout_unknown_error_two_cols", "X": [["a", "x"]], "X2": [["a", "q"]],
     "dtype": "object"},
    {"name": "layout_missing_default_error", "X": [["a|b"], [NONE], [NAN]], "dtype": "object",
     "inverse": True},
]


def _unmark(value):
    """Replace the :data:`NONE` / :data:`NAN` markers, recursively."""
    if isinstance(value, list):
        return [_unmark(v) for v in value]
    if value == NONE:
        return None
    if value == NAN:
        return float("nan")
    return value


def _reprs(value):
    """Nested lists of ``repr`` strings for an array, a list or a scalar."""
    tolist = getattr(value, "toarray", None)
    value = tolist() if tolist is not None else value
    value = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(value, (list, tuple)):
        return [_reprs(v) for v in value]
    return repr(value)


def run_case(case, factory, make_array):
    """
    Run one case and return its record.

    Parameters
    ----------
    case : dict
        An item of :data:`CASES`.
    factory : callable
        ``factory(**kwargs)`` returns an unfitted encoder.
    make_array : callable
        ``make_array(rows, dtype)`` builds the input from nested lists.

    Returns
    -------
    dict
        ``outcome`` and ``warnings`` (see the module notes).
    """
    kwargs = _unmark(case.get("kwargs", {}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            X = make_array(_unmark(case["X"]), case.get("dtype"))
            enc = factory(**kwargs).fit(X)
            categories = enc.categories_
            categories = categories.values() if isinstance(categories, dict) else categories
            outcome = {
                "result": "ok",
                "categories": [_reprs(list(c)) for c in categories],
                "T": _reprs(enc.transform(X)),
                "names": [str(n) for n in enc.get_feature_names_out()],
            }
            if case.get("inverse"):
                outcome["inv"] = _reprs(enc.inverse_transform(enc.transform(X)))
            if "X2" in case:
                X2 = make_array(_unmark(case["X2"]), case.get("dtype"))
                outcome["T2"] = _reprs(enc.transform(X2))
        except Exception as exc:  # noqa: BLE001 - recorded, not handled
            outcome = {"result": "raise", "type": type(exc).__name__, "message": str(exc)}
    found = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    return {"outcome": outcome, "warnings": found}


def run_cases(factory, make_array, cases=None):
    """Run every case: ``name -> record`` (see :func:`run_case`)."""
    return {case["name"]: run_case(case, factory, make_array) for case in (cases or CASES)}


def _scikitplot_runner():
    """The real encoder and a NumPy array builder (imported only here)."""
    import numpy as np  # noqa: PLC0415 - only when the command line runs
    from scikitplot.preprocessing import DummyCodeEncoder  # noqa: PLC0415

    def make_array(rows, dtype):
        kinds = {"object": object, "float": float, "int": int}
        return rows if dtype is None else np.array(rows, dtype=kinds[dtype])

    return DummyCodeEncoder, make_array


def _in_child(seed):
    """Run every case in a child interpreter under ``PYTHONHASHSEED=seed``."""
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "run-cases"],
        env=env, capture_output=True, text=True, check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"child with PYTHONHASHSEED={seed} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout)


def merge_seeds(runs):
    """
    One record per case from runs under several hash seeds.

    Parameters
    ----------
    runs : dict
        ``seed -> {name -> record}``.

    Returns
    -------
    dict
        The first seed's record per case, with ``stable`` (every seed gave
        the same record) and ``seeds`` (the seeds used, sorted).
    """
    seeds = sorted(runs)
    names = sorted(set().union(*(runs[s] for s in seeds)))
    merged = {}
    for name in names:
        records = [runs[s].get(name) for s in seeds]
        merged[name] = dict(records[0] or {}, stable=all(r == records[0] for r in records), seeds=seeds)
    return merged


def compare(before, after):
    """
    The differences between two snapshots.

    Returns
    -------
    dict
        ``changed`` (names whose outcome or warnings differ), ``added``,
        ``removed`` and ``unstable`` (unstable in either snapshot), each a
        sorted list; ``details`` maps a changed name to both records.
    """
    def core(record):
        return {k: record.get(k) for k in ("outcome", "warnings")}

    changed = sorted(n for n in set(before) & set(after) if core(before[n]) != core(after[n]))
    unstable = sorted(
        n for n in set(before) | set(after)
        if before.get(n, {}).get("stable") is False or after.get(n, {}).get("stable") is False
    )
    return {
        "changed": changed,
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "unstable": unstable,
        "details": {n: {"before": core(before[n]), "after": core(after[n])} for n in changed},
    }


def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0].strip())
    sub = parser.add_subparsers(dest="command", required=True)
    take = sub.add_parser("snapshot", help="run every case with the importable scikitplot")
    take.add_argument("--out", type=Path, required=True)
    take.add_argument("--seeds", default=None, metavar="S1,S2,...",
                      help="also run each case under these PYTHONHASHSEED values")
    diff = sub.add_parser("compare", help="compare two snapshots")
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    diff.add_argument("--json", action="store_true")
    sub.add_parser("cases", help="list the case names")
    sub.add_parser("run-cases", help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    """Command line; see the module docstring. Returns the exit status."""
    args = _parser().parse_args(argv)
    if args.command == "cases":
        print("\n".join(sorted(c["name"] for c in CASES)))
        return 0
    if args.command == "run-cases":
        print(json.dumps(run_cases(*_scikitplot_runner()), sort_keys=True))
        return 0
    if args.command == "snapshot":
        if args.seeds:
            seeds = [int(s) for s in args.seeds.split(",")]
            data = merge_seeds({seed: _in_child(seed) for seed in seeds})
        else:
            data = run_cases(*_scikitplot_runner())
        args.out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{len(data)} cases -> {args.out}")
        return 0
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    result = compare(before, after)
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        for key in ("changed", "added", "removed", "unstable"):
            for name in result[key]:
                print(f"{key}: {name}")
        for name, pair in result["details"].items():
            print(f"-- {name}\n   before: {json.dumps(pair['before'], sort_keys=True)}"
                  f"\n   after:  {json.dumps(pair['after'], sort_keys=True)}")
        if not any(result[k] for k in ("changed", "added", "removed", "unstable")):
            print(f"identical: {len(after)} cases")
    return 1 if any(result[k] for k in ("changed", "added", "removed", "unstable")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
