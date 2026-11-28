.. _rank-bm25-recipes-and-tokenization:

Recipes and tokenization
========================

The concrete scorers are :class:`BM25Okapi`, :class:`BM25L`,
:class:`BM25Plus`, :class:`BM25Adpt`, :class:`BM25T`, :class:`BM25Atire` and
:class:`BM25Lucene` (also named :class:`BM25NonNegIdf` and :class:`BM25SmoothIdf`
for their idf). BM25Adpt and BM25T estimate
``k1`` per term from the collection, so ``b`` is their only parameter. Each
exposes a named/versioned ``recipe`` so persisted or
reported results can identify the implemented formula rather than relying only
on a class name.

Tokenization is part of correctness
-----------------------------------

Without ``tokenizer=`` each document must already be a sequence of string
tokens. A raw string is rejected rather than indexed character-by-character.
If a tokenizer is provided, use the same case folding, stemming, punctuation,
stopword and normalization policy for queries.

``workers`` affects corpus tokenization during construction. Multiprocessing
requires a picklable tokenizer; closures and lambdas are poor choices for that
mode.

Case folding with an ``Analyzer``
---------------------------------

``str.lower`` is not case folding: it leaves sharp s unchanged and turns a
capital I with dot above into ``i`` plus a combining dot, so a Turkish
``"Istanbul"`` spelt with that capital never matches the query ``"istanbul"``.
A declared :class:`Analyzer` folds by the Unicode rules and records how, so a
saved index states its tokenization:

* ``normalization="NFKC"`` (default) unifies compatibility forms such as
  full-width letters; ``"NFC"`` only composes accents; ``None`` does neither.
* ``lowercase=True`` (default) applies Unicode full case folding. With
  ``language="tr"`` or ``"az"`` (any region) the Turkic mappings apply: capital
  ``I`` becomes dotless i and capital I with dot above becomes ``i``.
* ``strip_accents=True`` removes accents for accent-insensitive matching. Use
  it when one collection mixes Turkish and other spellings of the same name;
  it also merges words that differ only by an accent.

.. code-block:: python

   from scikitplot.rank_bm25 import Analyzer, BM25Okapi

   analyzer = Analyzer("words", strip_accents=True)
   index = BM25Okapi(texts, tokenizer=analyzer)
   index.get_scores(analyzer.tokenize("istanbul"))

Pass the same analyzer's ``tokenize`` output as the query. Stop words are
compared after folding, so ``"The"`` removes ``"the"``.
