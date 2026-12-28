.. currentmodule:: scikitplot.api.metrics

.. _metrics-index:

Metrics
======================================================================

This module contains functions related to metrics.


.. _regression_metrics:

Regression metrics
----------------------------------------------------------------------

This module contains functions related to ``Regression metrics``.

.. _plot_residuals_distribution:

plot residuals distribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_residuals_distribution`

Trained model of :class:`~sklearn.linear_model.LinearRegression` or
:class:`~sklearn.ensemble.RandomForestRegressor`. For an example of
performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_regression_plot_residuals_distribution_script.py`: Example usage of
  :class:`sklearn.linear_model.LinearRegression` using the diabetes dataset (regression).


.. dropdown:: References

  * `"Normal Probability Plot of Residuals"
    <https://online.stat.psu.edu/stat462/node/122/>`_.



.. _classification_metrics:

Classification metrics
----------------------------------------------------------------------

This module contains functions related to ``Classification metrics``.


.. _plot_calibration:

plot calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_calibration`

Trained model of :class:`~sklearn.linear_model.LogisticRegression` or
:class:`~sklearn.ensemble.RandomForestClassifier`. For an example of
performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_calibration_plot_calibration_script.py`: Example usage of
  :class:`sklearn.linear_model.LogisticRegression` using the iris dataset


.. dropdown:: References

  * `"scikit-learn PCA"
    <https://scikit-learn.org/stable/auto_examples/calibration/index.html#calibration>`_.

.. _plot_precision_recall:

plot precision recall
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_precision_recall`

Trained model of :class:`~sklearn.linear_model.LogisticRegression` or
:class:`~sklearn.ensemble.RandomForestClassifier`. For an example of
performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_classification_plot_precision_recall_script.py`: Example usage of
  :class:`~sklearn.linear_model.LogisticRegression` using the iris dataset

.. dropdown:: References

  * `"scikit-learn precision-recall"
    <https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html#precision-recall>`_.


.. _plot_roc:

plot roc
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_roc`

Trained model of :class:`~sklearn.linear_model.LogisticRegression` or
:class:`~sklearn.ensemble.RandomForestClassifier`. For an example of
performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_classification_plot_roc_script.py`: Example usage of
  :class:`~sklearn.linear_model.LogisticRegression` using the iris dataset

.. rubric:: How sure is the curve?

With few samples another test set can give quite another curve. ``ci=0.95`` draws
a pale band around it, and the legend shows the interval of its area, such as
``0.84 (0.71 to 0.95)``:

.. code-block:: python

   import scikitplot.api as skplt

   # One of two classes, so that no bands overlap.
   skplt.metrics.plot_roc(
       y_test, y_score, ci=0.95, to_plot_class_index=[1], plot_micro=False, digits=2
   )

   # Several photos of the same patient belong together.
   skplt.metrics.plot_roc(y_test, y_score, ci=0.95, groups=patient)

To compare two models use :py:func:`~scikitplot.stats.delong_test`, and not the
overlap of two bands. :ref:`stats-bootstrap-interval` has the same for other
metrics.

.. dropdown:: References

  * `"scikit-learn roc"
    <https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html>`_.


.. _clustering_metrics:

Clustering metrics
----------------------------------------------------------------------

This module contains functions related to ``Clustering metrics``.


.. _plot_silhouette:

plot silhouette
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_silhouette`

Trained model of :class:`~sklearn.cluster.KMeans` or :class:`~sklearn.cluster.MiniBatchKMeans`.
For an example of performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_clustering_plot_silhouette_script.py`: Example usage of
  :class:`~sklearn.cluster.KMeans` using the iris dataset

.. dropdown:: References

  * `"scikit-learn k-means"
    <https://scikit-learn.org/stable/modules/clustering.html#k-means>`_.

  * `"scikit-learn mini-batch-k-means"
    <https://scikit-learn.org/stable/modules/clustering.html#mini-batch-k-means>`_.


.. _retrieval_metrics:

Retrieval metrics
----------------------------------------------------------------------

This module contains functions related to ``Retrieval metrics``: how good is a
search system, or the search step of a question answering system. The numbers
come from :mod:`scikitplot.corpus`, see :ref:`corpus-evaluation`.


.. _plot_retrieval_at_k:

plot retrieval at k
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_retrieval_at_k`

Recall, precision, nDCG, MRR, hit rate or MAP over the number of results, one
line for each system. It shows from which ``k`` on more results do not help any
more. ``ci=0.95`` adds a band over the queries.

.. plot::
   :include-source:
   :align: center
   :context: close-figs
   :alt: Recall at k of two search systems, with a band for each

   import scikitplot as skplt

   relevant = {"q1": {"a": 3, "b": 1}, "q2": ["c"], "q3": ["d", "e"], "q4": ["f"]}
   found = {
       "keywords": {
           "q1": ["x", "a", "b"],
           "q2": ["y", "z", "c"],
           "q3": ["d", "x", "y"],
           "q4": ["f", "x", "y"],
       },
       "vectors": {
           "q1": ["a", "b", "x"],
           "q2": ["c", "y", "z"],
           "q3": ["d", "e", "x"],
           "q4": ["x", "y", "z"],
       },
   }
   skplt.metrics.plot_retrieval_at_k(relevant, found, k_values=[1, 2, 3], ci=0.95)


.. _plot_retrieval_difference:

plot retrieval difference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_retrieval_difference`

One bar for each query: how much better or worse a system is than another. The
mean can go up while some queries get much worse. The plot names those that lost
most.

.. plot::
   :include-source:
   :align: center
   :context:
   :alt: Difference in nDCG between two search systems for each query

   skplt.metrics.plot_retrieval_difference(
       relevant, found, system="vectors", baseline="keywords", k=3
   )


.. _comparison_metrics:

Comparison of models
----------------------------------------------------------------------

This module contains functions that compare many models over many data sets.

.. _plot_critical_difference:

plot critical difference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.metrics.plot_critical_difference`

The mean rank of each model, best on the left. A bar joins models that are not
shown to be different: a ring marks each model that belongs to the bar, and a gap
one that does not. :ref:`stats-many-datasets` tells which test to take.

.. plot::
   :include-source:
   :align: center
   :context: close-figs
   :alt: Mean ranks of six models over 20 data sets, with bars that join models
      that are not shown to be different

   import numpy as np
   import scikitplot as skplt

   rng = np.random.default_rng(0)
   names = ["boosting", "forest", "network", "linear", "neighbours", "bayes"]
   skill = np.array([0.90, 0.89, 0.885, 0.86, 0.85, 0.80])
   difficulty = rng.normal(scale=0.05, size=(20, 1))
   auc = skill + difficulty + rng.normal(scale=0.02, size=(20, 6))
   skplt.metrics.plot_critical_difference(auc, names=names)
