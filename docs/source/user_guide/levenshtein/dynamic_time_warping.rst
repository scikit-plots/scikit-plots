.. _levenshtein-dtw:

Rows of numbers: dynamic time warping
=====================================

.. currentmodule:: scikitplot.levenshtein

Two heartbeats of the same person are the same curve, one a little later than
the other. A distance that compares them point by point calls them different.
Dynamic time warping lets one row run slower or faster than the other before it
compares.

Which function for what?
------------------------

================================  ==========================================
You compare                       Use
================================  ==========================================
text, or lists of symbols         :func:`distance`
measurements, one after another   :func:`dtw_distance`
================================  ==========================================

:func:`distance` takes numbers too, but as symbols: it only asks whether two of
them are equal.

.. code-block:: python

   from scikitplot.levenshtein import distance, dtw_distance

   assert distance([1.0, 2.0], [1.0, 2.1]) == 1
   assert distance([1.0, 2.0], [1.0, 9.0]) == 1

   assert round(dtw_distance([1.0, 2.0], [1.0, 2.1]), 2) == 0.1
   assert round(dtw_distance([1.0, 2.0], [1.0, 9.0]), 2) == 7.0

A first example
---------------

.. code-block:: python

   import numpy as np

   from scikitplot.levenshtein import dtw_distance

   t = np.linspace(0, 6.28, 60)
   curve = np.sin(t)
   later = np.sin(t - 0.6)
   other = np.cos(2 * t)

   # point by point
   assert round(float(np.linalg.norm(curve - later)), 2) == 3.26

   # with time warping
   assert round(dtw_distance(curve, later), 2) == 1.26
   assert round(dtw_distance(curve, other), 2) == 3.98

The rows may have different lengths. A row may also have several values at each
moment, such as the three axes of a motion sensor: then its shape is
``(length, channels)``, and both rows need the same channels.

What the number means
---------------------

Each point of one row is compared with one or more points of the other, always
forward in time. Of all ways to do that, the cheapest one counts. Its cost is
the root of the sum of the squared differences.

Other programs leave out the root, add up absolute differences, or divide by
the length of the way. Compare numbers of one program only.

:func:`dtw_path` also returns the way itself, as pairs of positions:

.. code-block:: python

   from scikitplot.levenshtein import dtw_path

   value, path = dtw_path([1, 2, 3], [1, 1, 2, 3])

   assert value == 0.0
   assert path.tolist() == [[0, 0], [0, 1], [1, 2], [2, 3]]

Several ways can cost the same. The choice between them is fixed, so the same
input always gives the same way.

Set a window
------------

``window=`` is how many positions a point may be away from the one it is
compared with.

- ``window=None`` (default) sets no bound. One single point can then be compared
  with half of the other row.
- ``window=0`` compares point by point. For rows of equal length this is the
  Euclidean distance.
- Between them, choose what can happen in your data. Can one heartbeat be five
  measurements late? Then ``window=5``.

.. code-block:: python

   assert round(dtw_distance(curve, later, window=0), 2) == 3.26
   assert round(dtw_distance(curve, later, window=3), 2) == 1.87
   assert round(dtw_distance(curve, later, window=10), 2) == 1.26

The last points have to meet. So a window that is smaller than the difference of
the two lengths is an error, which names the smallest window that works.

A window also saves time, because fewer pairs of points are looked at.

Bring the rows to one level first
---------------------------------

The distance knows nothing about units. The same curve, five units higher, is
far away:

.. code-block:: python

   assert round(dtw_distance(curve, later + 5), 1) == 38.8

If you ask for the *shape*, bring each row to mean 0 and standard deviation 1
first:

.. code-block:: python

   def standard(row):
       row = np.asarray(row, dtype=float)
       return (row - row.mean()) / row.std()

   shape = standard(curve)

   assert round(dtw_distance(shape, standard(later)), 2) == 1.74
   assert round(dtw_distance(shape, standard(later + 5)), 2) == 1.74

This is never done for you, because it also removes something: whether a fever
is 38 or 41 degrees is then no longer in the data. A row in which all values are
equal has a standard deviation of 0, so look for those before you divide.

All distances at once
---------------------

.. code-block:: python

   from scikitplot.levenshtein import dtw_pairwise

   table = dtw_pairwise([curve, later, other])

   assert table.shape == (3, 3)
   assert table[0].round(2).tolist() == [0.0, 1.26, 3.98]

With a second list, ``dtw_pairwise(new, known)`` compares each row of the first
with each row of the second. ``table.argmin(axis=1)`` is then the nearest known
row for each new one.

It is not a metric
------------------

The direct way can be longer than the way through a third row, and two different
rows can have distance 0:

.. code-block:: python

   a, b, c = [0], [1, 2], [2, 3, 3]

   assert dtw_distance(a, c) > dtw_distance(a, b) + dtw_distance(b, c)
   assert dtw_distance([1, 2], [1, 1, 2]) == 0.0

So do not use it with a method that needs a metric. The ball tree of
scikit-learn is one: it accepts the function, then skips candidates that it must
not skip, and nothing tells you. A brute force search with a table from
:func:`dtw_pairwise` is right.

Time, memory and the limit
--------------------------

The time grows with the number of table cells, that is one length times the
other. Measured on one core of an ordinary server:

=============================================  ============  =========
Call                                           Table cells   Seconds
=============================================  ============  =========
``dtw_distance``, 400 against 400 points       160,000       0.004
``dtw_distance``, 4,000 against 4,000          16 million    0.08
``dtw_distance``, 10,000 against 10,000        100 million   0.35
the same with ``window=100``                   2 million     0.10
``dtw_path``, 10,000 against 10,000            100 million   1.3
``dtw_pairwise``, 140 rows with 100 points     97 million    9
=============================================  ============  =========

One call computes at most 100 million cells, so that a long pair does not run
for hours by accident. Beyond that, it raises an error at once. A smaller window
helps; ``max_cells=`` sets another limit, and ``max_cells=None`` none.

:func:`dtw_distance` and :func:`dtw_pairwise` keep only the last lines of the
table in memory. :func:`dtw_path` needs one byte for each cell.

What is refused
---------------

NaN, infinity, masked values and empty rows raise an error that names the row
and the position. Fill or drop missing values first: how to fill them depends on
what was measured, so nothing here guesses it.

Values that are too large to be squared are an error too. Values that are too
small are not: differences below about 1e-162 count as 0. Multiply such rows by
a common number first.
