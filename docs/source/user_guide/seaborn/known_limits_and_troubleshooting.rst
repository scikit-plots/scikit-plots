.. _seaborn-known-limits-and-troubleshooting:

Known limits and troubleshooting
================================

These plots build on seaborn's plotting machinery, including some private
parts of it. Pin and test the plotting stack you deploy, and do not treat
gallery rendering as release proof for every kind/data combination.

Installed or bundled seaborn
   ``scikitplot.seaborn`` uses the installed ``seaborn`` when there is one,
   and otherwise the copy bundled with scikit-plots (seaborn 0.13.x, upstream
   commit 03d80c1). Install seaborn (``pip install seaborn``, or the ``core``
   extra) to choose the version yourself.

Default colors
   Colors come from the Axes' property cycle through scikit-plots' own
   helper, so plots also render when another library wraps
   ``Axes.plot``.

Feature importances
   ``modelplot`` shows impurity-based importances, computed on training data;
   they favour high-cardinality features. Prefer
   :func:`sklearn.inspection.permutation_importance` on held-out data when
   that matters.

If a plot fails after a seaborn upgrade, determine whether the wrapper relies on
an upstream-private object before changing your data. If values look wrong but
the figure renders, validate the intermediate model/decile data before changing
style settings.
