Plotting a ROC curve
====================

``plot_roc`` draws one line per class.

.. code-block:: python

   import scikitplot as skplt
   skplt.metrics.plot_roc(y_true, y_probas)

Options
-------

Set ``ax`` to draw into an existing figure.
