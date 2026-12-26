.. _levenshtein-performance:

Performance and limits
======================

.. currentmodule:: scikitplot.levenshtein

Pure-Python complexity
----------------------

The fallback uses a memory-bounded Wagner--Fischer dynamic program.

For lengths ``N`` and ``M``:

- time is ``O(N*M)``;
- working memory is ``O(min(N, M))``.

Accelerators can use substantially faster implementations for unit-cost edit
distance, but the public result must remain identical.

Ranking cost
------------

Ranking performs one distance computation per consumed choice.

``limit`` reduces retained match memory, not the number of choices evaluated.
A top-k ranking still examines every input candidate.

``score_cutoff`` currently filters after exact computation and therefore is not
a performance bound.

Large collections
-----------------

For large corpora, do not use edit distance as an accidental all-pairs search
engine.

Prefer a staged design:

.. code-block:: text

   lexical/vector candidate retrieval
              ↓
        small candidate set
              ↓
        Levenshtein reranking

This gives edit distance the role it is best at: local spelling/sequence
similarity rather than semantic retrieval.

.. _levenshtein-unicode:

Unicode
-------

Distance operates on the sequence Python receives. Two texts that look the
same can therefore have a distance: an accent can be part of its letter, or a
character of its own after it. File names from macOS often have the second
form.

Two options change what is compared. Both work in every distance and ranking
function, and every backend gives the same result:

.. code-block:: python

   from scikitplot.levenshtein import distance

   assert distance("caf\u00e9", "cafe\u0301") == 2
   assert distance("caf\u00e9", "cafe\u0301", normalize="NFC") == 0
   assert distance("CAF\u00c9", "cafe\u0301", normalize="casefold") == 0

``normalize=``
    ``None`` (default) compares the texts as they are. ``"NFC"`` makes joined
    and separate accents equal. ``"NFKC"`` does this too, and also makes
    ligatures and full-width letters equal to their plain letters.
    ``"casefold"`` ignores accent form and case. It follows the general rules
    of Unicode, not those of one language: the Turkish dotless i and ``I``
    stay different.
``units=``
    ``"codepoint"`` (default) counts characters as Python does.
    ``"grapheme"`` counts what a reader sees as one character, so an emoji of
    several parts, a flag or a letter with its accents is one.

``units="grapheme"`` needs the optional package ``regex``; without it, the call
raises ``ImportError`` and says what to install:

.. code-block:: python

   family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
   man = "\U0001f468"

   assert distance(family, man) == 4
   assert distance(family, man, units="grapheme") == 1

.. note::

   Versions of ``regex`` before 2024.7.24 follow older Unicode rules. They
   split some joined letters of Hindi, Bengali, Gujarati, Telugu and Malayalam
   that newer versions count as one, so a distance can differ between two
   machines. Install ``"regex>=2024.7.24"`` where these scripts matter.

Both options are for text. Bytes, lists and other sequences raise
``TypeError`` with either of them.

No normalization is implicit because that would change metric semantics.

Backend probing
---------------

Capability discovery should not be placed inside extremely hot application
loops. ``rank()`` resolves the backend once per call, not once per candidate:
this resolved maintenance finding ``LV-002``. A call per item in your own loop
still resolves once per call.
