.. _decileplot-index:
.. _seaborn-decile-and-model-plots:

Decile and model plots
======================

:func:`decileplot` sorts observations by descending score, splits them into
``n_deciles`` groups and plots response, lift, gain and KS views of the
resulting table (``kind="df"`` returns the table itself).

- Deciles are assigned with exact integer arithmetic, so each holds
  ``n_rows / n_deciles`` rows (sizes differ by at most one).
- With ``weights``, each decile holds about ``1 / n_deciles`` of the total
  weight and every count is a weighted sum (``prob_avg`` is the weighted mean
  score). Unit weights give the unweighted table.
- ``hue`` splits the table by group; ``palette``, ``hue_order`` and
  ``hue_norm`` control its colors and order.

``print_labels`` documents the decile table feature vocabulary, including
response counts/rates, cumulative gain/lift and KS-related fields. Use that
legend when interpreting generated tables instead of guessing from abbreviated
column names.

:func:`modelplot` plots attributes of a fitted model. With
``kind="feature_importances"`` (the default) it draws
``x_estimator.feature_importances_`` as horizontal bars, largest on top,
labelled with ``feature_names_in_``; for an ensemble, error bars show the
spread across its members. ``top_n`` keeps the largest features. It takes no
``data``/``x``/``y``: for a confusion matrix of labels and predictions use
:func:`evalplot`.

.. code-block:: python

   from sklearn.ensemble import RandomForestClassifier
   import scikitplot.seaborn as sp

   model = RandomForestClassifier(random_state=0).fit(X_train, y_train)
   sp.modelplot(x_estimator=model, top_n=10)

For more direct decile statistics and business plots, see
:ref:`decile-index`.
