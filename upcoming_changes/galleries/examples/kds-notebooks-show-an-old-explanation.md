---
title: "galleries: two notebooks explain columns that the decile table does not have"
status: open
kind: "docs-contract"
area: "galleries/examples"
discovered_during: "Check of PR 1499, tried again on main 481a8c7 (2026-12-26)"
release_note: "not-required"
towncrier_section: "documentation"
towncrier_type: "other"
towncrier_fragment: ""
---

# galleries: two notebooks explain columns that the decile table does not have

## Summary

Two example notebooks about the decile table have saved outputs that explain columns which the table beside them does not have.

## Why it matters

Whoever learns the table from the example reads `cnt_events` and looks for a column that is not there. For `prob_max` the text says "Minimum probability".

## Current evidence

`git grep -c "cnt_events " origin/main -- galleries` on main `481a8c7`:

```text
galleries/examples/00-jupyter_notebooks/decile/kds/kds_notebook.ipynb:3
galleries/examples/00-jupyter_notebooks/decile/kds/plot_kds_report_notebook.ipynb:3
```

Each of these six outputs stands beside a table with the column `cnt_cust`.

## Root cause / current understanding

Verified. The outputs are the text of `print_labels`, saved when the notebooks were run. The text in the code has the same fault (`explained-names-are-not-in-the-table.md`), and #1499 repairs it there. Saved outputs do not change with the code.

## Expected behavior

The saved outputs explain exactly the columns of the table beside them.

## Affected paths and ownership

- `galleries/examples/00-jupyter_notebooks/decile/kds/kds_notebook.ipynb`
- `galleries/examples/00-jupyter_notebooks/decile/kds/plot_kds_report_notebook.ipynb`

## Constraints and non-goals

- It starts after #1499 is merged. Before that a new run saves the old text again.
- The code cells stay as they are.

## Edge cases to cover

- Names of a person or folders of a computer in the new outputs: none may be saved

## Proposed direction

Run the two notebooks again with the new code and save them.

## Verification / acceptance criteria

- The command above finds nothing
- Each name that is explained is a column of the table in the same notebook

## Documentation impact

The two pages of the gallery.

## Release-note promotion

Not required (examples only).
