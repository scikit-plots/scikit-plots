#!/usr/bin/env python3
"""
Try ``univariate_auc`` on tables whose truth is known, and count its words.

Each table has columns that rise, fall, turn or differ, columns whose empty cells
tell something, and 13 columns that say nothing. The trial counts how often each
column gets a right word, and in how many tables a column that says nothing gets
another word than ``not_shown`` or ``too_few``.

Usage
-----
::

    python univariate_auc_trial.py                       # the default trial
    python univariate_auc_trial.py --rows 500 --base 0.2 --tables 400 --json
    python univariate_auc_trial.py --rows 2000 --base 0.2 --copies 5

The correction for many columns promises a false word in at most 5% of the tables.
Exit status 1 when a setting has more than that, beyond luck (binomial test, 1%).

Notes
-----
**User.** ``zero_then_flat`` is the hard one: half of the rows are 0 without a yes,
and ten other values share one rate. It rises. With one variance for all buckets it
was called ``turns`` in 7% to 13% of the tables with 1,000 or 2,000 rows.

With ``--copies 5`` each row stands five times and the copies are given as
``groups``: the words must be as good as without the copies.

**Developer.** The values of a column are drawn for a given target, by rejection:
a value is kept with the rate (for a yes row), or one minus the rate (for a no row).
The package is imported in :func:`main`, never at import time, so the tests need no
build.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

NOTHING = ("not_shown", "too_few")
SETTINGS = ((500, 0.2), (2000, 0.2), (6000, 0.2), (6000, 0.02))


def given(
    rng: np.random.Generator, y: np.ndarray, rate: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Draw places from 0 to 1, so that a row at place ``u`` is a yes with ``rate(u)``."""
    places = np.empty(len(y))
    top = float(rate(np.linspace(0.0, 1.0, 1001)).max())
    for wanted, keep, most in (
        (y, rate, top),
        (~y, lambda u: 1.0 - rate(u), 1.0),
    ):
        left = np.flatnonzero(wanted)
        while left.size:
            tried = rng.random(left.size)
            kept = rng.random(left.size) * most < keep(tried)
            places[left[kept]] = tried[kept]
            left = left[~kept]
    return places


def make_table(
    rng: np.random.Generator, n: int, base: float
) -> tuple[pd.DataFrame, np.ndarray, dict[str, tuple[str, ...]]]:
    """Return the columns, the target, and the right words of each column."""
    y = rng.random(n) < base
    steep = given(rng, y, lambda u: 2 * base * u)
    late = given(rng, y, lambda u: base * np.where(u < 0.7, 0.4, 2.4))
    early = given(rng, y, lambda u: base * np.where(u < 0.2, 3.0, 0.5))
    ends = given(rng, y, lambda u: base * np.where(abs(u - 0.5) > 0.35, 2.6, 0.31))
    middle = given(rng, y, lambda u: base * np.where(abs(u - 0.5) > 0.35, 0.1, 1.38))
    zero = given(rng, y, lambda u: base * np.where(u < 0.5, 0.0, 2.0))
    town = given(rng, y, lambda u: base * np.where(u < 0.15, 3.0, 0.65))
    signs = rng.integers(0, 2, n) * 2 - 1
    columns: dict[str, Any] = {
        "rises": np.exp(steep),
        "rises_late": late,
        "falls": -steep,
        "falls_early": early**3,
        "zero_then_flat": np.where(zero < 0.5, 0, 1 + (zero * 20).astype(int) % 10),
        "both_ends": ends,
        "middle": middle,
        "town_differs": np.where(
            town < 0.15, "a", rng.choice(["b", "c", "d", "e"], n)
        ),
        "empty_tells": np.where(
            rng.random(n) < np.where(y, 0.5, 0.15), np.nan, rng.normal(size=n)
        ),
    }
    right: dict[str, tuple[str, ...]] = {
        "rises": ("rises",),
        "rises_late": ("rises",),
        "falls": ("falls",),
        "falls_early": ("falls",),
        "zero_then_flat": ("rises",),
        "both_ends": ("turns",),
        "middle": ("turns",),
        "town_differs": ("differs",),
        "empty_tells": NOTHING,
    }
    silent: dict[str, Any] = {
        "normal": rng.normal(size=n),
        "large_tail": rng.standard_cauchy(n),
        "skewed": rng.lognormal(3, 1, n),
        "mostly_zero": np.where(rng.random(n) < 0.7, 0.0, rng.gamma(2, 50, n)),
        "nearly_zero": np.where(rng.random(n) < 0.95, 0.0, rng.gamma(2, 50, n)),
        "rounded": rng.normal(size=n).round(1),
        "few_values": rng.poisson(1.2, n),
        "flag": rng.random(n) < 0.3,
        "signs": signs,
        "town": rng.choice(list("abcdefgh"), n),
        "many_words": rng.integers(0, 3000, n).astype(str),
        "sizes": pd.Categorical.from_codes(
            rng.integers(0, 4, n), ["S", "M", "L", "XL"], ordered=True
        ),
        "with_gaps": np.where(rng.random(n) < 0.3, np.nan, rng.normal(size=n)),
    }
    right.update(dict.fromkeys(silent, NOTHING))
    return pd.DataFrame({**columns, **silent}), y, right


def trial(
    measure: Callable[..., Any],
    *,
    tables: int,
    n: int,
    base: float,
    seed: int,
    copies: int = 1,
) -> dict[str, Any]:
    """Measure ``tables`` tables and return the shares of right and false words."""
    hits: dict[str, int] = {}
    empty_found = false_tables = 0
    for i in range(tables):
        rng = np.random.default_rng([seed, n, i])
        X, y, right = make_table(rng, n, base)
        options = {}
        if copies > 1:
            row = np.repeat(np.arange(n), copies)
            X, y, options = X.iloc[row].reset_index(drop=True), y[row], {"groups": row}
        table = measure(X, y, **options).table.set_index("feature")
        false = 0
        for name, words in right.items():
            good = table.loc[name, "direction"] in words
            hits[name] = hits.get(name, 0) + good
            false += words == NOTHING and not good
        false += table.loc["with_gaps", "missing_direction"] not in NOTHING
        false_tables += bool(false)
        empty_found += table.loc["empty_tells", "missing_direction"] == "rises"
    return {
        "rows": n,
        "base": base,
        "copies": copies,
        "tables": tables,
        "tables_with_a_false_word": false_tables / tables,
        "empty_cells_found": empty_found / tables,
        "right_word": {name: count / tables for name, count in hits.items()},
    }


def too_many(result: dict[str, Any], *, level: float = 0.01) -> bool:
    """Tell whether the false words of a trial are above 5% beyond luck."""
    from scipy.stats import binom  # noqa: PLC0415

    found = round(result["tables_with_a_false_word"] * result["tables"])
    return bool(binom.sf(found - 1, result["tables"], 0.05) < level)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the trial and print its counts."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--rows", type=int, help="rows of a table (with --base)")
    parser.add_argument("--base", type=float, help="share of yes rows (with --rows)")
    parser.add_argument("--tables", type=int, default=200)
    parser.add_argument("--copies", type=int, default=1, help="of each row, as groups")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if (args.rows is None) != (args.base is None):
        parser.error("--rows and --base go together")
    settings = SETTINGS if args.rows is None else ((args.rows, args.base),)

    from scikitplot.feature_selection import univariate_auc  # noqa: PLC0415

    results = [
        trial(
            univariate_auc,
            tables=args.tables,
            n=n,
            base=base,
            seed=args.seed,
            copies=args.copies,
        )
        for n, base in settings
    ]
    if args.json:
        print(json.dumps(results, indent=1))
    else:
        for one in results:
            print(f"{one['rows']:,} rows, {one['base']:.0%} yes, {one['tables']} tables")
            print(f"  tables with a false word {one['tables_with_a_false_word']:.1%}")
            print(f"  empty cells found        {one['empty_cells_found']:.1%}")
            for name, share in one["right_word"].items():
                print(f"  {name:24s} {share:.1%}")
    return int(any(too_many(one) for one in results))


if __name__ == "__main__":
    sys.exit(main())
