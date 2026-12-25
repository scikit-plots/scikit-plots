---
title: "api: the option multi_class changes only the title of the legend"
status: open
kind: "bug"
area: "scikitplot/api"
decision: "Remove the option multi_class, which changes nothing today, or give it a meaning?"
discovered_during: "A run of every public plot, read from what is drawn, on main 0942e9e (2026-12-25)"
release_note: "required"
towncrier_section: "scikitplot.api"
towncrier_type: "fix"
towncrier_fragment: ""
---

# api: the option multi_class changes only the title of the legend

## Summary

`plot_roc` and `plot_precision_recall` document `multi_class="ovr"` and `"multinomial"` as two ways to treat several classes. Both draw the same, and so does any other word.

## Why it matters

The docstring says that with `"ovr"` the plot shows the class of `class_index`. A user who reads the plot that way takes the wrong curve.

## Current evidence

Main commit `0942e9e`, Python 3.12, scikit-learn 1.10.0, Matplotlib 3.11.2. Run it outside the checkout, with this main installed:

```python
import matplotlib

matplotlib.use("Agg")
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

import scikitplot.api as skplt

X, y = load_iris(return_X_y=True)
p = LogisticRegression(C=0.01, max_iter=500).fit(X, y).predict_proba(X)
for plot in (skplt.metrics.plot_roc, skplt.metrics.plot_precision_recall):
    seen = {}
    for option in (None, "multinomial", "ovr", "no such word"):
        ax = plot(y, p, multi_class=option)
        seen[option] = [
            (
                line.get_label(),
                line.get_ydata().tolist()
                if hasattr(line.get_ydata(), "tolist")
                else line.get_ydata(),
            )
            for line in ax.get_lines()
        ]
        print(
            plot.__name__,
            repr(option),
            "| legend title:",
            ax.get_legend().get_title().get_text(),
        )
    print(
        "  the same lines each time:",
        all(lines == seen[None] for lines in seen.values()),
    )
```

It prints:

```text
plot_roc None | legend title: ROC AUC
plot_roc 'multinomial' | legend title: ROC AUC
plot_roc 'ovr' | legend title: ROC AUC One-vs-Rest (OVR)
plot_roc 'no such word' | legend title: ROC AUC
  the same lines each time: True
plot_precision_recall None | legend title: PR-AUC by pr_auc
plot_precision_recall 'multinomial' | legend title: PR-AUC by pr_auc
plot_precision_recall 'ovr' | legend title: PR-AUC by pr_auc One-vs-Rest (OVR)
plot_precision_recall 'no such word' | legend title: PR-AUC by pr_auc
  the same lines each time: True
```

Every curve of the plot is "one against the rest" already.

## Root cause / current understanding

Verified. `multi_class` is used once, for the title of the legend.

## Expected behavior

An option that does what its text says, or no option.

## Affected paths and ownership

- `scikitplot/api/metrics/_classification/_roc_curve.py`
- `scikitplot/api/metrics/_classification/_precision_recall_curve.py`
- `scikitplot/api/metrics/_classification/_calibration.py`
- `scikitplot/api/metrics/_classification/tests/test__roc_curve.py`
- `scikitplot/api/metrics/_classification/tests/test__precision_recall_curve.py`

## Constraints and non-goals

`class_index` and `to_plot_class_index` choose the class already. A second way is not needed.

## Edge cases to cover

- Code that passes `multi_class` today
- `plot_calibration` documents the option and does not have it

## Proposed direction

This changes the public interface, so the maintainer decides first. The proposal is to remove the option and its text in all three docstrings, with a release note.

## Verification / acceptance criteria

- The option is gone from the signatures and the docstrings, or a test shows a difference between its values

## Documentation impact

The docstrings of the three functions, and pages or examples that use the option.

## Release-note promotion

Required: `scikitplot.api` / `fix`, one bullet, when the change lands.
