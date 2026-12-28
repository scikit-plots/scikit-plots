..
  https://devguide.python.org/documentation/markup/#sections
  https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html#sections
  # with overline, for parts    : ######################################################################
  * with overline, for chapters : **********************************************************************
  = for sections                : ======================================================================
  - for subsections             : ----------------------------------------------------------------------
  ^ for subsubsections          : ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  " for paragraphs              : """"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

..
  # https://rsted.info.ucl.ac.be/
  # https://www.sphinx-doc.org/en/master/usage/restructuredtext/directives.html#paragraph-level-markup
  # https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html#footnotes
  # https://documatt.com/restructuredtext-reference/element/admonition.html
  # attention, caution, danger, error, hint, important, note, tip, warning, admonition, seealso
  # versionadded, versionchanged, deprecated, versionremoved, rubric, centered, hlist

.. currentmodule:: scikitplot.stats

.. _stats-index:

======================================================================
Stats
======================================================================

Examples relevant to the :py:mod:`~scikitplot.stats` module.

.. _stats-model-comparison:

Model comparison
----------------------------------------------------------------------

One model has a slightly better score than another. Is it better, or was it
luck with these test samples? Three tests answer this. All of them use that
every model predicts the same samples:

.. list-table::
   :header-rows: 1

   * - You compare
     - You have
     - Use
   * - the accuracy of 2 models
     - labels
     - :py:func:`~.mcnemar_test`
   * - the accuracy of 3 or more models
     - labels
     - :py:func:`~.cochran_q_test`
   * - the ROC AUC of 2 models
     - scores, 2 classes
     - :py:func:`~.delong_test`

A small ``pvalue`` says that luck alone rarely gives such a difference. Three
models on 228 samples, as an example:

.. code-block:: python

   from sklearn.datasets import load_breast_cancer
   from sklearn.linear_model import LogisticRegression
   from sklearn.model_selection import train_test_split
   from sklearn.naive_bayes import GaussianNB
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler
   from sklearn.tree import DecisionTreeClassifier

   from scikitplot.stats import cochran_q_test, delong_test, mcnemar_test

   X, y = load_breast_cancer(return_X_y=True)
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.4, random_state=0, stratify=y
   )
   logistic = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
   bayes = GaussianNB().fit(X_train, y_train)
   tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)

   # Accuracy: 0.965, 0.934 and 0.921. First ask about all models at once.
   labels = [model.predict(X_test) for model in (logistic, bayes, tree)]
   cochran_q_test(y_test, *labels).pvalue  # 0.037: at least one differs

   # Then each pair that you care about.
   mcnemar_test(y_test, labels[0], labels[1]).pvalue  # 0.118: may be luck
   result = mcnemar_test(y_test, labels[0], labels[2])
   result.pvalue  # 0.013
   result.table  # [[208, 12], [2, 6]]: 12 samples only logistic gets right, 2 only tree

   # The scores say more than the labels: here the difference to bayes shows.
   delong_test(
       y_test, logistic.predict_proba(X_test)[:, 1], bayes.predict_proba(X_test)[:, 1]
   ).pvalue  # 0.006

The numbers are from scikit-learn 1.10; other versions train slightly different
models.

Three things to keep in mind:

* **Use samples that no model has seen in training.** Otherwise the test
  compares how well the models remember.
* **A large p-value is not "the models are equal".** With few samples on which
  they disagree, a real difference stays hidden.
* **Many comparisons find something by luck.** For ``n`` pairs, a simple rule is
  to multiply each p-value by ``n``.

The scores are from many data sets, not from the samples of one? Then see
:ref:`the next part <stats-many-datasets>`.

.. _stats-many-datasets:

Model comparison over many data sets
----------------------------------------------------------------------

You have a table: a row for each data set, a column for each model, one score in
each cell. :py:func:`~.friedman_posthoc_test` ranks the models on each data set,
asks with Friedman's test whether they differ at all, and then compares each pair.
:py:func:`~scikitplot.api.metrics.plot_critical_difference` draws the result.

.. code-block:: python

   import numpy as np

   from scikitplot.stats import friedman_posthoc_test

   rng = np.random.default_rng(0)
   difficulty = rng.normal(scale=0.05, size=(20, 1))
   auc = [0.90, 0.89, 0.86, 0.80] + difficulty + rng.normal(scale=0.02, size=(20, 4))

   result = friedman_posthoc_test(auc)
   result.pvalue  # 1.5e-09: the models differ
   result.mean_ranks  # [1.55, 1.8, 2.65, 4.0]: the first is the best
   result.groups  # ((0, 1),): only the first two cannot be told apart
   result.pvalues[0, 1]  # 0.388

Models in one group are *not shown to be different*. That is not the same as equal.

How a pair is compared:

.. list-table::
   :header-rows: 1

   * - ``posthoc``
     - What it compares
     - Good to know
   * - ``"wilcoxon"``
     - the scores of the two models, with Holm's correction
     - The other models change the correction, but not the raw p-value.
   * - ``"nemenyi"``
     - the mean ranks of the two models
     - Has one critical difference for all pairs. The answer for two models can
       change when you add a third.

Three things to keep in mind:

* **The data sets must be independent.** The folds of one data set are not.
* **You need enough of them.** At ``alpha=0.05``, ``"wilcoxon"`` needs 8 data sets
  for 4 models and 13 for 15 models. With fewer you get an error, not "all equal".
* **Say what is better.** For errors and losses, use ``higher_is_better=False``.

.. _stats-bootstrap-interval:

How sure is a score
----------------------------------------------------------------------

A score from few samples is one of many that such samples can give.
:py:func:`~.bootstrap_interval` draws the samples again, many times, and returns
the interval that holds the middle 95 percent of the scores. It works with every
metric that takes ``sample_weight``:

.. code-block:: python

   from sklearn.metrics import average_precision_score

   from scikitplot.stats import bootstrap_interval

   def score(times):
       # times says how often each sample was drawn
       return average_precision_score(y_test, y_score, sample_weight=times)

   result = bootstrap_interval(score, len(y_test), strata=y_test)
   result.low, result.high

* ``strata=y_test`` draws inside of each class, so that no class is ever missing.
* ``groups=patient`` draws whole patients. Use it when several samples belong to
  the same patient, document or user. Drawing them one by one gives an interval
  that is too narrow.
* The interval knows chance only. Samples that do not look like the real world
  give a narrow interval around a wrong number.

:py:func:`~scikitplot.api.metrics.plot_roc` draws such an interval with
``ci=0.95``. To compare two models use :py:func:`~.delong_test`: two intervals
that overlap do not say that the models are equal.

.. TODO: Describe Astrostatistics Tools
.. TODO: Describe Tweedie Distribution

.. _astrostatistics-index:

Astrostatistics Tools (experimental)
----------------------------------------------------------------------

Examples relevant to the :py:mod:`~scikitplot.cexternals._astropy.stats` module.

Documentation is available in the docstrings and
online at https://www.astropy.org/.

.. _tweedie-dist-index:

Tweedie Distribution (generalized family)
----------------------------------------------------------------------

Examples relevant to the :py:mod:`~scikitplot.externals._tweedie` module.

Tweedie distributions are a very general family of distributions
that includes the Gaussian, Poisson, and Gamma (among many others)
as special cases.

Parameter 𝑝: The Tweedie family is defined by a parameter 𝑝,
which controls the distribution's properties. For different values of 𝑝,
the distribution can take different forms.

Example of the Tweedie Family :py:obj:`~.tweedie` or :py:obj:`~.tweedie_gen` :

* 𝑝=0: Gaussian (Normal) distribution
* 𝑝=1: Poisson distribution
* 𝑝=2: Gamma distribution
* 𝑝=3: Inverse Gaussian distribution

Common Applications
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Generalized Linear Models (GLMs): The Tweedie distributions are often used in GLMs, especially in cases where the data has non-constant variance or is overdispersed (i.e., variance greater than the mean).

The Tweedie distribution is widely used in:

* Insurance industry: Modeling claim amounts and policy exposure.
* Medical and genomic testing: Analyzing datasets with zero-inflated and continuous positive values.
* Environmental science: Rainfall modeling and hydrology studies.

.. seealso::

   * https://github.com/thequackdaddy/tweedie
   * https://www.statsmodels.org/dev/generated/statsmodels.genmod.families.family.Tweedie.html
   * https://glum.readthedocs.io/en/latest/glm.html#glum.TweedieDistribution
   * https://glum.readthedocs.io/en/latest/glm.html#glum.TweedieDistribution.log_likelihood
