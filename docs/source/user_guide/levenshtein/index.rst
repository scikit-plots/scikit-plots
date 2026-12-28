.. currentmodule:: scikitplot.levenshtein

.. _levenshtein-index:
.. _levenshtein-user-guide:

Levenshtein distance and fuzzy matching
=======================================

:mod:`scikitplot.levenshtein` provides one small, stable facade for exact
unit-cost Levenshtein edit distance, normalized similarity, deterministic
ranking. Corpus ranks documents with it through its own adapter. Rows of
numbers have distances of their own: see :ref:`levenshtein-dtw`.

The base behavior never depends on a third-party package. Optional
accelerators are discovered lazily.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started
   how_it_works
   backends_and_fallbacks
   ranking_and_matching
   dynamic_time_warping
   corpus_integration
   python_api
   performance_and_limits
   troubleshooting

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Start here
      :link: levenshtein-getting-started
      :link-type: ref

      Distance, normalized similarity and the first ranked match.

   .. grid-item-card:: How it works
      :link: levenshtein-how-it-works
      :link-type: ref

      Metric semantics, fallback boundaries and provenance.

   .. grid-item-card:: Backends
      :link: levenshtein-backends
      :link-type: ref

      Internal, RapidFuzz, explicit GPL backend and pure Python.

   .. grid-item-card:: Ranking
      :link: levenshtein-ranking
      :link-type: ref

      Stable ties, ``limit``, ``key`` and ``score_cutoff``.

   .. grid-item-card:: Rows of numbers
      :link: levenshtein-dtw
      :link-type: ref

      Time warping: compare curves that run late, slower or faster.

   .. grid-item-card:: Corpus integration
      :link: levenshtein-corpus
      :link-type: ref

      Rank Corpus documents by normalized edit similarity.

   .. grid-item-card:: Python API
      :link: levenshtein-python-api
      :link-type: ref

      Every public name and what it is for.

   .. grid-item-card:: Performance and limits
      :link: levenshtein-performance
      :link-type: ref

      Complexity, streaming choices and what cutoff does today.

Scope
-----

The facade intentionally does **not** try to expose every feature from
RapidFuzz or the external ``Levenshtein`` project. It keeps one portable metric
contract and lets optional implementations accelerate it.

For transpositions, weighted operations, edit scripts, median strings or a
broader fuzzy-matching toolbox, use a specialized library directly.

Examples
--------

See :ref:`levenshtein_examples` for executable, network-free examples.
