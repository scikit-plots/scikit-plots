.. currentmodule:: scikitplot.feature_selection

.. _feature_selection-target:

Target
======

A table has many columns and a target with two classes, "yes" and "no". Which columns
tell something about it, in which direction, and how sure is that?
:func:`univariate_auc` looks at each column alone and answers in two tables:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from scikitplot.feature_selection import plot_univariate_auc, univariate_auc

   rng = np.random.default_rng(0)
   n = 6000
   y = rng.random(n) < 0.2
   X = pd.DataFrame(
       {
           "debt": rng.gamma(2, 2000, n) * (1 + y),
           "income": rng.lognormal(10, 1, n) * (1 - 0.4 * y),
           "pressure": rng.normal(size=n) * (1 + 1.6 * y),
           "town": np.where(
               rng.random(n) < 0.05 + 0.2 * y, "van", rng.choice(["ankara", "izmir"], n)
           ),
           "last_check": np.where(
               rng.random(n) < 0.1 + 0.45 * y, np.nan, rng.normal(size=n)
           ),
           "shoe_size": rng.normal(size=n),
       }
   )
   result = univariate_auc(X, y)
   result.table      # one row per column, the strongest first
   result.buckets    # one row per column and bucket of values
   result.left_out   # constants, identifiers, dates, text, and why

Two numbers for each column
---------------------------

``auc``
   Take one yes row and one no row at random: how often does the yes row have the
   larger value? 0.5 is a coin. 0.1 is as strong as 0.9, only the other way round.
``auc_buckets``
   The same question, but each row counts with the target rate of its bucket. It sees
   every shape, words and empty cells, so it ranks the columns.

Are the two far apart? Then the line turns, or the empty cells tell something.

The words
---------

``direction`` says what was found. It counts how many columns were tried: with 500
columns that say nothing, some look good by luck alone.

.. code-block:: python

   words = {
       "debt": "rises",
       "income": "falls",
       "pressure": "turns",
       "town": "differs",
       "last_check": "not_shown",
       "shoe_size": "not_shown",
   }

.. list-table::
   :header-rows: 1

   * - Word
     - It means
     - Here
   * - ``rises``, ``falls``
     - More of it goes with more yes, or with fewer.
     - ``debt``, ``income``
   * - ``turns``
     - The rate goes up and down, such as risk at both ends.
     - ``pressure``
   * - ``differs``
     - The buckets differ without a clear order. For words it is the only one.
     - ``town``
   * - ``tiny``
     - Not by luck, but below ``min_effect``. Two million rows find everything.
     -
   * - ``not_shown``
     - Nothing beyond luck. It does **not** mean "no effect".
     - ``shoe_size``
   * - ``too_few``
     - Nothing to compare: not enough rows or yes rows, or all rows with a value are of
       one class. Then look at ``missing_direction``.
     -

Empty cells have a word of their own, ``missing_direction``. The values of
``last_check`` say nothing, but that it is empty says a lot: ``rises``, 58% yes where it
is empty and 11% elsewhere.

Several rows for one customer
-----------------------------

Ten visits of one patient are no ten proofs. Say which rows belong together, and the
doubt is counted between the patients:

.. code-block:: python

   patient = np.repeat(np.arange(300), 10)
   ill = np.repeat(rng.random(300) < 0.2, 10)
   visits = pd.DataFrame(
       {
           "patient": patient,
           "height": np.repeat(rng.normal(size=300), 10),     # says nothing
           "town": np.repeat(rng.choice(list("abcd"), 300), 10),   # says nothing
       }
   )
   univariate_auc(visits, ill, groups="patient").table

In a trial with 300 patients of ten rows, columns that say nothing got a direction in
**every** table without ``groups``, and in 2% to 6% of the tables with it. Is the column
always the same? Give it the role ``group`` in the policy once, and it is used by itself.

Do nearly all "yes" rows belong to three patients? Then these are three proofs, however
many other patients there are, and every word is ``too_few``.

See the target rate
-------------------

.. code-block:: python

   axes = plot_univariate_auc(result)
   axes[0].figure.savefig("target.png")

   plot_univariate_auc(result, features=["pressure", "last_check"])

Each panel is a column and each point a bucket of rows. The dashed line is the rate of
all rows. All panels have one scale, so noise does not look as steep as a strong column.

.. list-table::
   :header-rows: 1

   * - You see
     - It means
     - It does not mean
   * - AUC 0.24, ``falls``
     - as strong as 0.76: small values go with yes
     - a bad column
   * - AUC 0.50, by buckets 0.73, ``turns``
     - look at both ends, or at the middle
     - useless
   * - a gray panel
     - nothing was shown
     - drop it: two columns can say nothing alone and everything together
   * - one interval beside the dashed line
     - look at the word above. In ten panels of noise about 4 of 100 intervals miss
       the line by luck
     - this bucket is special
   * - a hollow diamond far away
     - that the value is missing tells something
     - fill it in and forget it
   * - AUC near 0 or 1, or the note ``complete_separation``
     - very strong, or known only after the target. Ask when the value was written
     - proof of a mistake
   * - words that go down from left to right
     - they stand in the order of their rates
     - a trend

.. warning::

   - The strongest columns were chosen with these rows, so they look a little better here
     than on new rows. To choose columns for a model, do it inside each fold.
   - Were some of the no rows left out on purpose, to balance the table? Then the rates are
     not those of the real world. The AUC stays the same.
   - Whole numbers that are only names, such as a customer number, are measured like any
     number. Give them the role ``identifier`` in the policy, or the kind
     ``categorical_nominal`` when they are codes.

How many buckets there are
--------------------------

A number has the buckets of a drift reference, with one of its own for a very frequent
value such as 0. Every bucket needs ``min_count`` rows and has to expect ``min_events``
rows of the rarer class, so a rare "yes" makes fewer buckets. Neighbours that are too small
are joined, and rare words share ``(any other value)``. So no name in the table or in the
figure is the value of one single row.

``n_bins`` and ``min_count`` come from the ``drift`` section of the policy when you leave
them out.
