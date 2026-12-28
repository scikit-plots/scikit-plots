.. currentmodule:: scikitplot.api.decomposition

.. _decomposition-index:

Decomposition
======================================================================

This module contains functions related to decomposition.

.. _plot_embedding_projection:

plot embedding projection
----------------------------------------------------------------------

:py:func:`~scikitplot.api.decomposition.plot_embedding_projection`

A picture of a table of vectors, such as the embeddings of the pieces of a
corpus. It needs no model and no labels, and shows which subjects are there,
what stands apart, and where the gaps are.

.. plot::
   :include-source:
   :align: center
   :context: close-figs
   :alt: Three groups of vectors on a plane, one with a second part far away

   import numpy as np
   import scikitplot as skplt

   rng = np.random.default_rng(0)
   middles = rng.normal(size=(4, 64))
   part = np.repeat([0, 1, 2, 3], [300, 200, 150, 40])
   vectors = middles[part] + rng.normal(size=(len(part), 64))
   # The fourth part has the label of the first: pieces that went wrong.
   labels = np.array(["law", "sport", "music", "law"])[part]
   skplt.decomposition.plot_embedding_projection(vectors, labels, method="tsne")

* ``method="pca"`` (the default) is fast, and its distances mean something. Look
  at the axes: when both show only a few percent of the variance, the picture
  shows next to nothing.
* ``method="tsne"`` and ``method="umap"`` show who is the neighbour of whom. The
  distance between two groups and the size of a group mean nothing there, so the
  axes have no numbers. ``umap`` needs ``pip install umap-learn``.
* ``metric="cosine"`` (the default) compares the direction of the vectors, as a
  search does. With ``metric="euclidean"`` their length counts too.
* With more than 5000 rows a sample is drawn, the same one each time. The line
  below the title says so. ``max_points`` changes the number.
* ``trustworthiness=True`` adds a score from 0 to 1: how many neighbours in the
  picture are neighbours in truth.

:py:func:`~scikitplot.api.decomposition.project_embeddings` returns the points as
numbers. The plot takes them in place of the vectors, so nothing is calculated
twice.

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_decomposition_plot_embedding_projection_script.py`: Find
  pieces that are nearly empty, and the same text many times

.. _pca:

Principal Component Analysis (PCA)
----------------------------------------------------------------------

.. dropdown:: References

  * `"scikit-learn PCA"
    <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#pca>`_.

  * `"scikit-learn Linear and quadratic discriminant analysis"
    <https://scikit-learn.org/1.5/api/sklearn.discriminant_analysis.html>`_.

.. _plot_pca_component_variance:

plot pca component variance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.decomposition.plot_pca_component_variance`

Trained model of :class:`~sklearn.decomposition.PCA`. For an example of
performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_decomposition_plot_pca_2d_projection_script.py`: Example usage of
  :class:`~sklearn.decomposition.PCA` using the iris dataset


.. dropdown:: References

  * `"scikit-learn PCA"
    <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#pca>`_.

  * `"scikit-learn Linear and quadratic discriminant analysis"
    <https://scikit-learn.org/1.5/api/sklearn.discriminant_analysis.html>`_.



.. _plot_pca_2d_projection:

plot pca 2d projection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:func:`~scikitplot.api.decomposition.plot_pca_2d_projection`

Trained model of :class:`~sklearn.decomposition.PCA`. For an example of
performing image:

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_decomposition_plot_pca_component_variance_script.py`: Example usage of
  :class:`~sklearn.decomposition.PCA` using the iris dataset


.. dropdown:: References

  * `"scikit-learn PCA"
    <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#pca>`_.

  * `"scikit-learn Linear and quadratic discriminant analysis"
    <https://scikit-learn.org/1.5/api/sklearn.discriminant_analysis.html>`_.
