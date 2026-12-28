.. currentmodule:: scikitplot.feature_selection

.. _feature_selection-drift:

Drift
=====

:class:`ReferenceProfile` freezes, per feature, the buckets of the training
data: quantile bins for continuous numbers (with a bucket of its own for a very
frequent value, such as 0), the most frequent values for binary, discrete and
categorical features, and one bucket for missing values.
Later data is put into the *same* buckets.

.. code-block:: python

   from scikitplot.feature_selection import ReferenceProfile

   reference = ReferenceProfile.fit(X_train, schema)
   reference.save("reference.json")

   later = X_train.assign(income=X_train["income"] * 2)
   report = reference.drift(later)
   report[["feature", "psi", "js_distance", "missing_delta", "unseen_ratio", "status"]]

Statuses are ``stable``, ``warn``, ``drift`` (population stability index at
``drift.psi_warn`` / ``drift.psi_alert`` of the policy), ``insufficient``
(fewer than ``drift.min_count`` values, and no more were to be expected),
``missing_column``, ``type_changed`` and ``not_applicable`` (datetime, text, other
kinds).

An alert is a reason to look, not a proof that a model has become worse.

Values that are gone, or values that are different
--------------------------------------------------

Both are ``drift``, and each needs something else. ``missing_delta``, the missing
share of now minus that of the training, tells them apart:

.. list-table::
   :header-rows: 1

   * - ``missing_delta``
     - What has happened
     - Where to look
   * - far above 0
     - The values are gone, for example after a broken import.
     - The source of the column. A new training would learn the fault.
   * - near 0
     - The values are different: the world has changed.
     - :func:`plot_feature_drift`, then the model.

A column that has lost its values is ``drift`` also when fewer than
``drift.min_count`` values are left, or none. The rows of now must be enough to
expect that many values: a column that was 60% empty in the training is judged from
75 rows on (75 x 40% = 30), one that was never empty from 30 rows on. With fewer rows
it is ``insufficient``, because an empty small table can be chance.

A column that was empty in the training has nothing to compare with. It stays
``not_applicable``, also when it is full now: look at it, and fit a new reference.

See the drift
-------------

:func:`plot_drift` shows which features moved, and :func:`plot_feature_drift`
how one of them moved:

.. code-block:: python

   from scikitplot.feature_selection import plot_drift, plot_feature_drift

   ax = plot_drift(reference, report)
   ax.figure.savefig("drift.png")

   plot_feature_drift(reference, later, "income")

The largest PSI is on top, with both thresholds of the policy as lines. Above
them stands a column that is missing, has another type or has lost its values, with
this reason in place of a PSI. The axis is even up to the alert threshold and in
powers of ten above it, so a very large PSI does not hide the thresholds.

A number that is mostly 0
~~~~~~~~~~~~~~~~~~~~~~~~~

Claims, refunds, late fees: most rows are 0. Such a value has a bucket of its own when
it has more rows than one quantile bin (more than ``1 / drift.n_bins`` of them, 10% by
default). The other values are split by their own quantiles, into at least three
buckets when there are enough of them.

The PSI is one number for two questions: how *often* is there a claim, and how *much*
is it? The buckets answer them one by one:

.. code-block:: python

   import numpy as np
   import pandas as pd

   rng = np.random.default_rng(0)


   def claims(zeros, scale=1):
       amount = rng.lognormal(6, 1, 5000) * scale
       amount[rng.random(5000) < zeros] = 0
       return pd.DataFrame({"claim": amount})


   reference = ReferenceProfile.fit(claims(0.92))
   more, larger = claims(0.80), claims(0.92, scale=20)
   plot_feature_drift(reference, more, "claim")
   plot_feature_drift(reference, larger, "claim")

.. list-table::
   :header-rows: 1

   * - Bucket
     - Training
     - More claims
     - Larger claims
   * - 0
     - 92.4%
     - 80.4%
     - 91.9%
   * - above 0 to 256.1
     - 2.5%
     - 6.6%
     - 0.0%
   * - 256.1 to 666.6
     - 2.5%
     - 7.2%
     - 0.1%
   * - 666.6 and more
     - 2.5%
     - 5.8%
     - 8.0%
   * - PSI
     -
     - 0.131, ``warn``
     - 0.282, ``drift``

The bucket ``0`` has changed: there are more claims. It is as before, and the others
have changed: the claims are larger.

- The fewer rows are not 0, the smaller is the PSI of a change among them. With 95%
  zeros, amounts that are 20 times larger are only ``warn``. Do the amounts matter by
  themselves? Then fit a second reference on the rows that are not 0.
- In a small training table too few amounts are left to split: 500 rows with 95% zeros
  have one bucket for all of them, so larger amounts are not seen.
- Keep the type of the column. A frequent fraction such as 0.1 is another number in
  ``float32`` than in ``float64``, and leaves its bucket. 0 and whole numbers do not.
- A reference that was stored before this rule keeps its buckets. Fit it again to get
  the new ones.

Drift over time
~~~~~~~~~~~~~~~

:meth:`ReferenceProfile.drift_over_time` compares each day, week or month on its
own, and :func:`plot_drift_over_time` shows when the features moved:

.. code-block:: python

   import pandas as pd
   from scikitplot.feature_selection import plot_drift_over_time

   later["day"] = pd.date_range("2026-01-05", periods=len(later), freq="h")
   weekly = reference.drift_over_time(later, "day", freq="W")
   plot_drift_over_time(reference, weekly)

A line has a gap where values cannot be compared. A thin gray "x" below it says that
too few values came, a thick red one that the column or its values are missing, or
that its type has changed.

A window can also be a batch number or a model version: name its column and leave
``freq`` out. Reports that a job has stored need no data to be drawn: put them
below each other, with a column ``window``.

.. warning::

   Choose windows with some hundred rows. With few rows the PSI is large by
   chance alone, about ``(buckets - 1) / rows``. In a test with a number that did
   not change at all (10 buckets), 68% of the windows with 30 rows were called
   ``drift``, 28% of those with 50 rows and 1% of those with 100 rows. With 40
   categories it was still 43% at 200 rows. Set ``drift.min_count`` in the policy
   to the fewest values that you want judged; windows with fewer are
   ``insufficient``, a marked gap in the line.

For transformed features, fit a reference on ``pipeline[:-1].transform(X_train)``
and map findings back to raw columns with :meth:`FeatureLineage.origins`.
