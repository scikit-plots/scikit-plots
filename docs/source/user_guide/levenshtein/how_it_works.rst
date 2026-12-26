.. _levenshtein-how-it-works:

How it works
============

.. currentmodule:: scikitplot.levenshtein

Metric contract
---------------

The public metric uses unit costs:

.. code-block:: text

   insertion     1
   deletion      1
   substitution  1

For two sequences ``a`` and ``b``:

.. code-block:: text

   D = distance(a, b)
   M = max(len(a), len(b))

   similarity            = M - D
   normalized_distance    = D / M
   normalized_similarity  = 1 - D / M

For two empty sequences, normalized distance is ``0.0`` and normalized
similarity is ``1.0``.

No hidden preprocessing
-----------------------

The facade does not silently:

- lowercase;
- Unicode-normalize;
- strip punctuation;
- tokenize;
- remove whitespace.

That keeps distance semantics explicit and reproducible.

When your application means one of these, ask for it. ``normalize=`` brings
both texts into one form before they are compared:

.. code-block:: python

   from scikitplot.levenshtein import rank

   choices = ["scikit plots", "scikit-learn"]

   matches = rank("SCIKIT PLOTS", choices, normalize="casefold")
   assert matches[0].similarity == 1.0

``key=`` prepares the choices only, never the query. For a step of your own,
prepare the query too:

.. code-block:: python

   def plain(text):
       return text.casefold().replace("-", " ")

   matches = rank(plain("SCIKIT-PLOTS"), choices, key=plain)
   assert matches[0].similarity == 1.0

:ref:`levenshtein-unicode` lists what ``normalize=`` and ``units=`` accept.

Backend selection and execution
-------------------------------

Automatic availability selection prefers:

.. code-block:: text

   bundled internal -> RapidFuzz -> pure Python

The external GPL ``Levenshtein`` package is never selected automatically.

There is an important implementation distinction:

- **availability fallback** chooses a usable backend before computation;
- **runtime fallback** handles an accelerator that fails while computing.

Each ``distance()``, ``rank()`` or ``closest()`` call uses one execution plan.
When the chosen accelerator fails at runtime, the plan warns once, stops using
it for the rest of the call and tries the next available safe backend
(``internal``, then ``rapidfuzz``), with pure Python last. This resolved
maintenance finding ``LV-001``, which recorded that a runtime failure used to
jump straight to pure Python.

Provenance
----------

Ranking results store the backend that actually computed each match:

.. code-block:: python

   from scikitplot.levenshtein import rank

   item = rank("kitten", ["sitting"], backend="python")[0]
   assert item.backend == "python"

The Corpus bridge preserves the same provenance in retrieval metadata.
