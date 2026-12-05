#!/usr/bin/env python3
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Probe ``scikitplot.seaborn`` behaviour on real data, for comparing two trees.

Runs a fixed set of probes and records each outcome as JSON-friendly values:

- ``wrapped_plot``: each public plotter under an ``Axes.plot`` wrapped
  without ``functools.wraps`` (SBN-COMPAT-001);
- ``decile_table``: ``decileplot(kind="df")`` on a held-out split of the
  breast cancer dataset bundled with scikit-learn (569 real samples), with
  and without observation weights (SBN-DEC-001/003);
- ``decile_hue``: group order and line colors with ``palette`` and
  ``hue_order`` (SBN-DEC-002);
- ``modelplot``: what ``modelplot(x_estimator=forest)`` draws (SBN-MODEL-001).

Parameters
----------
--root : path, optional
    Directory containing an importable ``scikitplot`` (a built checkout or a
    stand-in from ``tools/maint_tools/submodule_check.py standin seaborn DEST
    --with-auto``). Defaults to the current ``sys.path``.
--json : flag
    Print the full record as JSON; otherwise print one summary line per probe.
--compare BEFORE AFTER : paths
    Compare two ``--json`` outputs and list the probes that differ.

Notes
-----
User note: run once per tree with ``--json`` and compare; every difference is
either intended (explain it in the pull request) or a regression.

Developer note: ``scikitplot`` is imported only inside :func:`run_probes`, so
:func:`summarise` and :func:`compare` are testable without a build. All
inputs are seeded; the record contains no timings, so equal trees give equal
records.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

logger = logging.getLogger("probe_plots")


def _probe(fn) -> dict[str, Any]:
    """Run ``fn`` and record its value or its exception."""
    try:
        return {"ok": True, "value": fn()}
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def run_probes() -> dict[str, Any]:
    """
    Run every probe against the importable ``scikitplot``.

    Returns
    -------
    dict
        ``probe name -> {"ok": bool, "value" | "error": ...}``.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    from matplotlib.axes import Axes  # noqa: PLC0415
    from matplotlib.colors import to_hex  # noqa: PLC0415
    from sklearn.datasets import load_breast_cancer  # noqa: PLC0415
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.model_selection import train_test_split  # noqa: PLC0415
    from sklearn.pipeline import make_pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415

    import scikitplot.seaborn as sp  # noqa: PLC0415

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    score = clf.predict_proba(X_te)[:, 1]
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "y": y_te.to_numpy(),
        "s": score,
        "p": (score > 0.5).astype(int),
        "w": rng.integers(1, 5, len(y_te)).astype(float),
        "g": np.where(X_te["mean radius"].to_numpy() > X_te["mean radius"].median(), "large", "small"),
    })
    out: dict[str, Any] = {"n_rows": int(len(df))}

    def wrapped():
        orig = Axes.plot

        def wrapper(self, *a, **k):  # deliberately no functools.wraps
            return orig(self, *a, **k)

        Axes.plot = wrapper
        try:
            res = {}
            for name, fn, kw in (
                ("aucplot", sp.aucplot, {"x": "y", "y": "s"}),
                ("evalplot", sp.evalplot, {"x": "y", "y": "p"}),
                ("decileplot", sp.decileplot, {"x": "y", "y": "s", "kind": "cumulative_lift"}),
            ):
                fig, ax = plt.subplots()
                res[name] = _probe(lambda fn=fn, ax=ax, kw=kw: (fn(df, ax=ax, **kw), "drawn")[1])
                plt.close(fig)
            return res
        finally:
            Axes.plot = orig

    def table(weights):
        t = sp.decileplot(df, x="y", y="s", weights=weights, kind="df")
        cols = ["cnt_resp_total", "cnt_resp_true", "cumulative_lift", "KS"]
        return {c: [round(float(v), 6) for v in t[c]] for c in cols}

    def hue():
        fig, ax = plt.subplots()
        sp.decileplot(df, x="y", y="s", hue="g", kind="cumulative_lift",
                      palette={"large": "red", "small": "blue"}, ax=ax)
        colors = sorted({to_hex(line.get_color()) for line in ax.lines} & {"#ff0000", "#0000ff"})
        plt.close(fig)
        t = sp.decileplot(df, x="y", y="s", hue="g", hue_order=["small", "large"], kind="df")
        return {"palette_colors": colors, "group_order": list(dict.fromkeys(t["hue"]))}

    def model():
        forest = RandomForestClassifier(n_estimators=50, random_state=0).fit(X_tr, y_tr)
        fig, ax = plt.subplots()
        sp.modelplot(x_estimator=forest, top_n=5, ax=ax)
        res = {
            "title": ax.get_title(),
            "labels": [t.get_text() for t in ax.get_yticklabels()],
            "n_bars": len(ax.patches),
        }
        plt.close(fig)
        return res

    out["wrapped_plot"] = _probe(wrapped)
    out["decile_table"] = _probe(lambda: table(None))
    out["decile_table_weighted"] = _probe(lambda: table("w"))
    out["decile_hue"] = _probe(hue)
    out["modelplot"] = _probe(model)
    return out


def summarise(record: dict[str, Any]) -> list[str]:
    """One line per probe: ``name: ok`` or ``name: ERROR ...`` (nested for wrapped_plot)."""
    lines = [f"n_rows: {record.get('n_rows')}"]
    for name in sorted(k for k in record if k != "n_rows"):
        r = record[name]
        if not r["ok"]:
            lines.append(f"{name}: ERROR {r['error']}")
        elif name == "wrapped_plot":
            parts = [f"{k}={'ok' if v['ok'] else v['error']}" for k, v in sorted(r["value"].items())]
            lines.append(f"{name}: " + ", ".join(parts))
        else:
            lines.append(f"{name}: {json.dumps(r['value'], sort_keys=True)}")
    return lines


def compare(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Names of probes whose records differ (``added``/``removed`` marked)."""
    out = []
    for name in sorted(set(before) | set(after)):
        if name not in before:
            out.append(f"added: {name}")
        elif name not in after:
            out.append(f"removed: {name}")
        elif before[name] != after[name]:
            out.append(f"changed: {name}")
    return out


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry point.

    Parameters
    ----------
    argv : list of str or None, default=None
        Arguments; ``None`` uses ``sys.argv[1:]``.

    Returns
    -------
    int
        0 on success; with ``--compare``, 1 when the records differ.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--root", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    if args.compare:
        with open(args.compare[0], encoding="utf-8") as f:
            before = json.load(f)
        with open(args.compare[1], encoding="utf-8") as f:
            after = json.load(f)
        diff = compare(before, after)
        for line in diff:
            logger.info(line)
        return 1 if diff else 0
    if args.root:
        sys.path.insert(0, os.path.abspath(args.root))
    record = run_probes()
    if args.json:
        logger.info(json.dumps(record, indent=2, sort_keys=True))
    else:
        for line in summarise(record):
            logger.info(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
