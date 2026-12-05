.. _preprocessing-known-limits-and-troubleshooting:

Known limits and troubleshooting
================================

Train/test columns differ
   Fit once on training data and transform every later split with the same
   fitted encoder.

Unexpected all-zero category
   Check the unknown-category policy and whether the value was present at fit
   time. A dropped label and a missing cell (with ``dummy_na=False``) also
   encode as zeros.

``inverse_transform`` after ``drop``
   An all-zero block decodes to ``None``: with several labels per cell, the
   encoder cannot tell "only the dropped label" from "no label". Keep
   ``drop=None`` if you need exact round trips.

Infrequent labels
   Grouped labels decode to ``"infrequent_sklearn"``; the original labels are
   listed in ``infrequent_categories_``.

Large inputs
   ``DummyCodeEncoder.transform`` splits each cell in Python, so its cost grows
   with the number of labels; prefer sparse output for wide category sets.
