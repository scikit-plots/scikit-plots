# History

First dedicated `scikitplot.decile` maintenance campaign created 2026-09-12. Runtime source was reviewed but not modified.

## 2026-11-29 - runtime findings fixed; records refreshed

The two runtime findings recorded on 2026-09-12 are fixed: DEC-KDS-001 in
#1061 (the KDS plots and `report` forward `class_index`, `pos_label` and
`digits`, and `decile_table` warns on keywords it ignores), DEC-RNG-001 in
#1062 (a private `RandomState`; the ntiles are byte-identical). #1064 made the
package import without seaborn, which the 3.13t run exposed.

`tools/probe_contracts.py` replaces the hand-run negative probes: it checks
both contracts and exits 0 only when they hold (it fails on the tree before
#1061/#1062). The evidence now comes from the complete checkout: 344 passed on
CPython 3.12 and on 3.13t without seaborn, and all six gallery examples exit 0
with the ignored-keyword warning as an error. The isolation-harness gates are
marked as superseded by that run. The two contract tests that asserted the
findings on the live tree now assert it is clean, and a clone with the defects
reintroduced is still caught. `release_matrix` stays BLOCKED (no installed
wheel, docs or platform matrix run).
