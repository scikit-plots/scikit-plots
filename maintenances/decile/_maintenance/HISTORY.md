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

## 2026-12-20 — `plotting_scope` list defaults (PR 1247)

Closed `upcoming_changes/scikitplot/decile/mutable-default-arguments.md`.
`ModelPlotPy.plotting_scope` defaulted `select_model_label`,
`select_dataset_label` and `select_targetclass` to list literals shared by
every call; they now default to `None`, which means "let the scope choose" as
an empty list did, and the three parameters document that. The lists were
never modified in practice (`_check_input` returns a copy), so results are
unchanged. Tested against a built install (the package imports the compiled
`scikitplot._lib`): 191 passed. `decile_plotting_scope_defaults.json`
(`"against": "installed"`, PR 1246): 2 of 2 killed.

## 2026-12-26 — `print_labels` explains the columns of the table (PR 1499)

Closed `upcoming_changes/scikitplot/decile/explained-names-are-not-in-the-table.md`.
The text is written by hand and kept three names that the table does not have.
It now has one line for each of the 20 columns, in their order, and
`TestPrintLabels` compares it with a table. The columns keep their names. Two
gallery notebooks (`kds_notebook`, `plot_kds_report_notebook`) show the old text
in their saved output until they are run again.

## 2026-12-27 — the random column follows the size of each group (PR 1534)

Closed `upcoming_changes/scikitplot/decile/random-column-ignores-the-size-of-the-group.md`.
`cnt_resp_rndm` was the number of positives divided by `change_deciles`: the
same for groups of 2 and of 3 rows, and too small in total with fewer rows than
deciles. It is now the size of the group times the share of all positives,
multiplied first, so groups of one size keep their exact values. `gain_ref` of
both `ModelPlotPy` classes had the same cause (`ntile / ntiles`) and is now
`cumtot / tottot`; no plot reads it. With fewer rows than deciles the groups
keep their names (1, 3, 5, 7, 9 for 5 rows): the values are right either way,
and the maintainer agreed to that plan. Mutations 18/18
(`decile_random_column_ignores_the_size_of_the_group.json`). The saved output of
three gallery notebooks shows the old values until they are run again.
