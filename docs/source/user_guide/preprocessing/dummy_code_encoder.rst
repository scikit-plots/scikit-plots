.. _preprocessing-dummy-code-encoder:

DummyCodeEncoder
================

:class:`DummyCodeEncoder` is the scikit-learn-style fitted encoder. It supports
``fit``, ``transform``, ``inverse_transform`` and ``get_feature_names_out`` and
can produce sparse output. A cell may hold several labels joined by ``sep``.

Output layout
-------------

The columns of ``transform`` are exactly the names from
``get_feature_names_out``, in the same order:

- each input column gets its own block, so the same label in two columns
  gives two separate output columns;
- with ``min_frequency`` or ``max_categories``, the infrequent labels of a
  column share one ``<column>_infrequent_sklearn`` column;
- ``drop`` removes a column from the block; the dropped label is still known
  and encodes as zeros.

``inverse_transform`` decodes with the same layout. For each input column it
returns ``None`` when no column is set, the label when one is set, and the
labels joined by ``sep`` when several are set; the grouped column decodes to
``"infrequent_sklearn"``. An all-zero block decodes to ``None`` even when
``drop`` is set, because with several labels per cell it cannot tell "only the
dropped label" from "no label".

Unknown and missing values
--------------------------

Unknown-category handling should be chosen deliberately:

- ``"error"`` (default) raises, naming the labels and the column;
- ``"ignore"`` encodes an unknown label as zeros;
- ``"infrequent_if_exist"`` sends it to the column's infrequent column when
  one exists, otherwise zeros;
- ``"warn"`` does the same as ``"infrequent_if_exist"`` and emits a
  ``UserWarning``.

A missing cell (``None`` or NaN) is not an unknown label. With
``dummy_na=False`` it is skipped during fit and encodes as zeros in
``transform``; with ``dummy_na=True`` it is a category of its own.
