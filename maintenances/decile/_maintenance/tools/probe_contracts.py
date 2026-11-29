#!/usr/bin/env python3
"""
Probe the two decile runtime contracts that negative-probes.log records.

1. KDS forwarding: each plot and ``report`` builds its decile table with the
   caller's ``class_index``, ``pos_label`` and (for ``report``) ``digits``
   (fixed in PR 1061).
2. Legacy RNG: ``ModelPlotPy.prepare_scores_and_ntiles`` leaves NumPy's global
   random state unchanged (fixed in PR 1062).

Usage
-----
::

    python -B maintenances/decile/_maintenance/tools/probe_contracts.py [--json]

Exit status 0 when both contracts hold, 1 when one fails.

Notes
-----
**Developer notes.** ``scikitplot`` is imported inside :func:`main`, so this
maintenance-plane file does not import the runtime when it is only read. It
needs the complete package (the KDS plots use matplotlib).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence


def probe_kds() -> Dict[str, Any]:
    """Return the kwargs each KDS entry point passed to ``decile_table``."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    from scikitplot.decile.kds import _kds  # noqa: PLC0415

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p1 = rng.random(300)
    scores = np.c_[1 - p1, p1]
    seen: List[Dict[str, Any]] = []
    original = _kds.decile_table

    def spy(*args, **kwargs):
        seen.append({k: v for k, v in kwargs.items() if k in ("class_index", "pos_label", "digits")})
        return original(*args, **kwargs)

    _kds.decile_table = spy
    calls = {}
    try:
        for name in ("plot_lift", "plot_lift_decile_wise", "plot_cumulative_gain", "plot_ks_statistic"):
            seen.clear()
            getattr(_kds, name)(y, scores, class_index=0, pos_label=1)
            calls[name] = seen[0]
        seen.clear()
        _kds.report(y, scores, class_index=0, pos_label=1, digits=2)
        calls["report"] = seen[0]
    finally:
        _kds.decile_table = original
        plt.close("all")
    want = {"class_index": 0, "pos_label": 1}
    failed = [n for n, kw in calls.items() if {k: kw.get(k) for k in want} != want]
    if calls["report"].get("digits") != 2:  # noqa: PLR2004
        failed.append("report digits")
    return {"calls": calls, "failed": failed}


def probe_rng() -> Dict[str, Any]:
    """Return whether the legacy ModelPlotPy leaves the global RNG state alone."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415

    from scikitplot.decile.modelplotpy import ModelPlotPy  # noqa: PLC0415

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200, 3)))
    y = pd.Series((X[0] > 0).astype(int))
    model = LogisticRegression().fit(X, y)
    mp = ModelPlotPy(feature_data=[X], label_data=[y], dataset_labels=["d"],
                     models=[model], model_labels=["m"], seed=7)
    np.random.seed(12345)
    expected = np.random.random(3).tolist()
    np.random.seed(12345)
    mp.prepare_scores_and_ntiles()
    got = np.random.random(3).tolist()
    return {"expected_next": expected, "after_call_next": got, "failed": [] if got == expected else ["global RNG"]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run both probes; return 0 when both contracts hold."""
    parser = argparse.ArgumentParser(description="Probe the decile runtime contracts.")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = {"kds_forwarding": probe_kds(), "legacy_rng": probe_rng()}
    failed = report["kds_forwarding"]["failed"] + report["legacy_rng"]["failed"]
    report["status"] = "FAIL" if failed else "PASS"
    if args.json:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    else:
        for name, kwargs in report["kds_forwarding"]["calls"].items():
            sys.stdout.write(f"{name}: decile_table received {kwargs}\n")
        rng = report["legacy_rng"]
        sys.stdout.write(f"global RNG unchanged by prepare_scores_and_ntiles: {not rng['failed']}\n")
        sys.stdout.write(f"{report['status']}" + (f": {failed}" if failed else "") + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
