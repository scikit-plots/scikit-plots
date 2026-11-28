# scikitplot/rank_bm25/_rank_bm25.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
#
# Authors: D. Brown
# SPDX-License-Identifier: Apache License 2.0

"""
All of these algorithms have been taken from the paper:
Trotman et al, Improvements to BM25 and Language Models Examined.

Here we implement all the BM25 variations mentioned: Okapi BM25, BM25L, BM25+,
and the two variants that estimate ``k1`` per term from the collection,
BM25-Adpt and BM25T.

.. seealso::
  * https://github.com/dorianbrown/rank_bm25
"""  # ruff: ignore[missing-blank-line-after-summary]

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import pickle
import re
import shutil
import uuid
from multiprocessing import Pool
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from ._adaptive import (
    estimate_information_gain_k1,
    estimate_log_logistic_k1,
    normalised_counts,
)
from ._engine import (
    BACKENDS,
    SparseScoreEngine,
    build_postings,
    numba_available,
    top_positions,
)
from ._identity import RECIPES, Analyzer, Recipe, lexical_identity
from ._validation import require_count, require_index

__all__ = [  # ruff: ignore[unsorted-dunder-all]
    "BM25",
    "BM25Okapi",
    "BM25L",
    "BM25Plus",
    "BM25Adpt",
    "BM25T",
    "BM25Atire",
    "BM25Lucene",
    "BM25NonNegIdf",
    "BM25SmoothIdf",
]


def _check_parameter(
    name, value, *, minimum=None, maximum=None, exclusive_minimum=False
):
    """
    Validate one scoring parameter against its documented domain.

    Parameters
    ----------
    name : str
        Parameter name, used in the message.
    value : object
        Supplied value.
    minimum, maximum : float or None, optional
        Inclusive bounds, unless ``exclusive_minimum`` is set.
    exclusive_minimum : bool, optional
        Whether ``minimum`` itself is outside the domain.

    Returns
    -------
    float
        The value, as a float.

    Raises
    ------
    TypeError
        If the value is not a real number. ``bool`` is rejected explicitly
        because it is an ``int`` subclass and ``True`` is not a weight.
    ValueError
        If the value is outside the documented domain, or is not finite.

    Notes
    -----
    **Developer.** Validating here rather than at score time is what makes the
    mistake attributable: an out-of-domain ``k1`` previously reached the
    arithmetic and returned ``NaN`` for every document lacking the query term,
    which looks like a data problem rather than a call-site one.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}.")
    if minimum is not None:
        too_small = number <= minimum if exclusive_minimum else number < minimum
        if too_small:
            bound = "greater than" if exclusive_minimum else "at least"
            raise ValueError(f"{name} must be {bound} {minimum}, got {number!r}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {number!r}.")
    return number


def _require_token_sequences(corpus):
    """
    Return ``corpus`` as a list, refusing anything that is not tokenised.

    Parameters
    ----------
    corpus : iterable
        Documents, each a sequence of token strings.

    Returns
    -------
    list
        The documents, materialised so they can be counted and iterated twice.

    Raises
    ------
    TypeError
        If a document is a ``str`` or ``bytes``. Both are iterable, so the
        element-wise loop below would index them one character at a time and
        build a plausible but meaningless character index.
    ValueError
        If the corpus holds no documents, or holds documents but no tokens.
        Each is a distinct mistake with a distinct fix, so each is named
        separately rather than surfacing as a division by zero.

    Notes
    -----
    **User.** Pass ``[doc.split() for doc in texts]``, or pass the raw texts
    together with ``tokenizer=``. An empty document is fine as long as some
    document in the corpus has tokens.
    """
    documents = list(corpus)
    if not documents:
        raise ValueError(
            "corpus must contain at least one document; an empty corpus has no "
            "collection statistics to score against."
        )
    for position, document in enumerate(documents):
        if isinstance(document, (str, bytes, bytearray)):
            raise TypeError(
                f"document at position {position} is a "
                f"{type(document).__name__}, not a sequence of tokens; "
                "iterating it would index single characters. Pass "
                "[doc.split() for doc in texts], or pass the raw texts with "
                "tokenizer=."
            )
    for position, document in enumerate(documents):
        for token in document:
            if not isinstance(token, str):
                raise TypeError(
                    f"document at position {position} contains a "
                    f"{type(token).__name__} token ({token!r}); tokens must be "
                    "strings. A non-string token survives in memory but not "
                    "across a save: JSON records term keys as strings, so the "
                    "same query stops matching after a reload."
                )
    if not any(len(document) for document in documents):
        raise ValueError(
            f"none of the {len(documents)} documents contains a token; BM25 "
            "needs at least one token to derive an average document length."
        )
    return documents


def _require_matching_documents(corpus_size, documents):
    """
    Check that ``documents`` describes the same corpus the index was built on.

    Parameters
    ----------
    corpus_size : int
        Number of documents the index was built over.
    documents : sized
        Caller-supplied documents, in index row order.

    Raises
    ------
    ValueError
        If the two sizes differ, which means row offsets from this index would
        not name the documents the caller intends to return.

    Notes
    -----
    **Developer.** Expressed as a raised exception rather than ``assert`` so the
    guard survives ``python -O``, which removes assertions. This is the only
    check standing between a mismatched sequence and silently mislabelled
    results.
    """
    supplied = len(documents)
    if supplied != corpus_size:
        raise ValueError(
            f"documents has {supplied} entries but the index was built over "
            f"{corpus_size}; row offsets from this index would not name the "
            "documents you intend to return."
        )


def _require_valid_positions(doc_ids, corpus_size):
    """
    Return every requested position as an ``int``, checked against the index.

    Parameters
    ----------
    doc_ids : iterable
        Requested row positions.
    corpus_size : int
        Number of rows the index holds.

    Returns
    -------
    list of int
        The positions, converted, in the order given.

    Raises
    ------
    TypeError
        If a position is not an integer, or is a ``bool``.
    IndexError
        If a position is negative or not below ``corpus_size``.

    Notes
    -----
    **Developer.** The domain comes from
    :func:`scikitplot._utils._indexing.require_index`, so this boundary and the
    corpus artifact answer the same question the same way. Expressed as a
    raised exception rather than ``assert`` so the guard survives ``python -O``.
    The converted values are what callers index with: an object accepted
    through ``__index__`` (a NumPy integer, a user type) used to be checked,
    then passed on unconverted, where NumPy indexing refused it.
    """
    return [
        require_index(position, corpus_size, name="document position")
        for position in doc_ids
    ]


def _array_record(array):
    """``{"sha256", "dtype", "shape"}`` of an array, as persisted."""
    data = np.ascontiguousarray(array)
    return {
        "sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        "dtype": data.dtype.str,
        "shape": list(data.shape),
    }


def _load_array(root, name, record, mmap_mode):
    """
    Load one persisted array and refuse it unless it is exactly what was saved.

    Raises
    ------
    ValueError
        If the file is missing, is not a plain array (``allow_pickle=False``),
        or its dtype, shape or content digest differs from the record.
    """
    path = root / f"{name}.npy"
    try:
        array = np.load(path, allow_pickle=False, mmap_mode=mmap_mode)
    except FileNotFoundError:
        raise ValueError(f"index at {root} is missing {path.name}.") from None
    except ValueError as exc:
        raise ValueError(
            f"index at {root}: {path.name} is not a plain array: {exc}",
        ) from None
    if _array_record(array) != record:
        raise ValueError(
            f"index at {root}: {path.name} does not match what was saved "
            "(dtype, shape or content changed)."
        )
    return array


#: A published generation's folder name: ``generation-`` + SHA-256 of its
#: ``index.json`` bytes, as :meth:`BM25.save` writes it.
_GENERATION_NAME = re.compile(r"generation-([0-9a-f]{64})")

#: Keys every ``bm25-index/2`` state holds.
_REQUIRED_KEYS = (
    "schema", "recipe", "identity", "parameters", "analyzer", "corpus_size",
    "avgdl", "doc_len", "vocabulary", "arrays", "idf", "doc_ids",
)  # fmt: skip


def _replace_atomically(path, text):
    """
    Replace the file at ``path`` with ``text``, atomically.

    Raises
    ------
    OSError
        If the text cannot be written. ``path`` is then unchanged and no
        temporary file is left behind.

    Notes
    -----
    **Developer.** The text goes to a temporary file in the same folder,
    flushed to disk, and ``os.replace`` swaps it in: a reader sees the old
    file or the new one, never a partial one, on POSIX and on Windows. The
    pointer was previously rewritten in place, so a save failing mid-write
    (a full disk) truncated it and left an index whose generations were all
    intact unloadable.
    """
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def _current_generation(root):
    """
    Resolve the generation the pointer at ``root`` names.

    Raises
    ------
    ValueError
        If the pointer is missing, is not JSON, or does not name a folder
        ``generation-<sha256>`` directly inside ``root``.

    Notes
    -----
    **Developer.** The name is matched, not joined blindly: a pointer naming
    ``"../elsewhere"`` previously loaded a generation from outside the index
    root.
    """
    pointer = root / _POINTER_NAME
    if not pointer.is_file():
        raise ValueError(
            f"{root} has no {_POINTER_NAME}; there is no way to know "
            "which generation is current."
        )
    try:
        name = json.loads(pointer.read_text(encoding="utf-8")).get("generation")
    except (ValueError, AttributeError):
        name = None
    if not isinstance(name, str) or not _GENERATION_NAME.fullmatch(name):
        raise ValueError(
            f"{pointer} does not name a generation (a folder 'generation-' plus "
            "64 hex digits in the same root); it was edited or written by an "
            "incompatible writer."
        )
    generation = root / name
    if not (generation / _INDEX_NAME).is_file():
        raise ValueError(f"{pointer} names {name}, which holds no {_INDEX_NAME}.")
    return generation


def _read_state(root):
    """
    Read a generation's ``index.json`` as a JSON object, with its raw bytes.

    Raises
    ------
    ValueError
        If the file is not UTF-8 JSON holding an object.
    """
    raw = (root / _INDEX_NAME).read_bytes()
    try:
        state = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"index at {root}: {_INDEX_NAME} is not JSON: {exc}") from None
    if not isinstance(state, dict):
        # A defect of the artifact, not of a caller's argument: load reports
        # every artifact defect as ValueError.
        raise ValueError(  # ruff: ignore[type-check-without-type-error]
            f"index at {root}: {_INDEX_NAME} is not a JSON object."
        )
    return state, raw


def _require_published_state(root, state, raw):
    """
    Verify a current-schema state: its digest, when named for one, and its keys.

    Raises
    ------
    ValueError
        If the bytes do not hash to the digest the folder is named for, or a
        required key is missing.

    Notes
    -----
    **Developer.** :meth:`BM25.save` names a generation for the SHA-256 of
    these bytes, and the state records the digest of every array, so a
    generation loaded by its published name is verified end to end. A folder
    with another name (the candidate :meth:`BM25.save` verifies, or a copy)
    is checked for structure only. Runs after the schema check, so an index
    of an earlier schema gets the "rebuild" message, not a digest error.
    """
    published = _GENERATION_NAME.fullmatch(root.name)
    if published and hashlib.sha256(raw).hexdigest() != published.group(1):
        raise ValueError(
            f"index at {root}: {_INDEX_NAME} does not hash to the digest its "
            "folder is named for; it changed after it was published."
        )
    missing = [key for key in _REQUIRED_KEYS if key not in state]
    if (
        missing
        or not isinstance(state["arrays"], dict)
        or any(name not in state["arrays"] for name in _ARRAYS)
    ):
        raise ValueError(
            f"index at {root}: {_INDEX_NAME} lacks {missing or 'array records'}; "
            "it was written by an incompatible writer."
        )


def _require_consistent_state(root, state, terms, arrays):
    """
    Refuse a generation whose statistics contradict its own postings.

    Raises
    ------
    ValueError
        If ``corpus_size``, ``doc_len``, ``avgdl`` or ``doc_ids`` disagree
        with each other or with the postings, or the postings are not a valid
        term-major layout over ``corpus_size`` rows.

    Notes
    -----
    **Developer.** Every check is exact and reads the arrays once (with
    ``mmap_mode="r"`` too). ``doc_len[r]`` must equal the sum of row ``r``'s
    term frequencies and ``avgdl`` the mean recomputed as the build computes
    it, so an edited length or average is refused rather than scored.
    """

    def refuse(detail):
        raise ValueError(f"index at {root}: {detail}; the generation is inconsistent.")

    size = state["corpus_size"]
    lengths = state["doc_len"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        refuse(f"corpus_size is {size!r}")
    if not isinstance(lengths, list) or len(lengths) != size:
        refuse(f"doc_len does not hold {size} lengths")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in lengths):
        refuse("doc_len holds a value that is not a non-negative integer")
    total = sum(lengths)
    if total == 0 or state["avgdl"] != total / size:
        refuse(f"avgdl is {state['avgdl']!r}, not the mean of doc_len")
    ids = state["doc_ids"]
    if ids is not None and (
        not isinstance(ids, list)
        or len(ids) != size
        or len(set(ids)) != size
        or not all(isinstance(i, str) for i in ids)
    ):
        refuse(f"doc_ids is not {size} distinct strings")
    indptr, rows, tfs = arrays["indptr"], arrays["rows"], arrays["tfs"]
    n_terms = len(terms)
    if indptr.ndim != 1 or indptr.size != n_terms + 1 or int(indptr[0]) != 0:
        refuse("indptr does not have one offset per term plus one, from 0")
    nnz = int(indptr[-1])
    if np.any(np.diff(indptr) < 1) or rows.shape != (nnz,) or tfs.shape != (nnz,):
        refuse("indptr, rows and tfs do not describe one non-empty column per term")
    if nnz and (int(rows.min()) < 0 or int(rows.max()) >= size or int(tfs.min()) < 1):
        refuse("a posting names a row outside the corpus or a count below 1")
    if nnz > 1:
        # Rows ascend strictly within a column; a decrease is allowed only at
        # a column start.
        steps = np.diff(rows.astype(np.int64))
        starts = np.zeros(nnz - 1, dtype=bool)
        starts[indptr[1:-1] - 1] = True
        if np.any((steps <= 0) & ~starts):
            refuse("a column repeats a row or lists rows out of order")
    per_row = np.bincount(
        rows.astype(np.int64), weights=tfs.astype(np.float64), minlength=size
    )
    if not np.array_equal(per_row, np.asarray(lengths, dtype=np.float64)):
        refuse("doc_len differs from the token counts the postings hold")


def _check_backend(backend):
    """
    Validate a ``backend`` argument.

    Parameters
    ----------
    backend : str
        One of ``"auto"``, ``"numpy"``, ``"numba"`` or ``"reference"``.

    Returns
    -------
    str
        The backend.

    Raises
    ------
    ValueError
        If ``backend`` is not one of the accepted values.
    ImportError
        If ``"numba"`` is requested and Numba is not importable. Raised at
        construction so the mistake surfaces where it is made, not at the
        first query.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}.")
    if backend == "numba" and not numba_available():
        raise ImportError(
            "backend='numba' was requested but Numba is not importable (or "
            "SCIKITPLOT_RANK_BM25_DISABLE_NUMBA=1 is set). Install numba, or "
            "use backend='auto' to fall back to NumPy."
        )
    return backend


def _is_audited(index):
    """
    Whether ``index`` scores with a formula the engine is proven exact for.

    Notes
    -----
    **Developer.** The engine relies on the absent-term contribution being
    independent of document length outside a zero denominator. That is a
    property of the built-in formulas, checked by the equivalence tests; a
    subclass overriding ``_term_contribution`` is scored by the reference path.
    """
    return type(index)._term_contribution in _AUDITED_FORMULAS


_INDEX_NAME = "index.json"
_INDEX_SCHEMA = "bm25-index/2"
#: Schemas :meth:`BM25.load` reads; ``/1`` kept every document's term counts
#: in the JSON, ``/2`` keeps them, and the precomputed contributions, as arrays.
_READABLE_SCHEMAS = ("bm25-index/2",)
#: Persisted postings. The contributions are not among them: they are the
#: recipe's formula of these, recomputed exactly at load.
_ARRAYS = ("indptr", "rows", "tfs")
_POINTER_NAME = "current.json"
_RETAINED_GENERATIONS = 2


class BM25:
    """
    Base class of the BM25 scorers: indexing, scoring paths and persistence.

    Not instantiated directly: it has no scoring formula. Use one of
    :class:`BM25Okapi`, :class:`BM25L`, :class:`BM25Plus`, :class:`BM25Adpt`
    or :class:`BM25T`, which share this constructor.

    Parameters
    ----------
    corpus : iterable of sequence of str
        Documents as token sequences, or raw texts when ``tokenizer`` is set.
    tokenizer : Analyzer, callable or None, optional
        A declared :class:`~scikitplot.rank_bm25.Analyzer` (saveable), a bare
        callable (in memory only), or ``None`` when ``corpus`` is tokenised.
    doc_ids : sequence of str or None, optional
        One unique identity per document, in row order; enables
        :meth:`get_top_ids`.
    workers : int or None, optional
        Processes for tokenisation; ``None`` tokenises in this process.
    backend : {"auto", "numpy", "numba", "reference"}, optional
        How queries are scored. Every backend returns the same values bit for
        bit; only the time differs.

    Attributes
    ----------
    corpus_size : int
        Number of documents.
    avgdl : float
        Average document length, in tokens.
    idf : dict of str to float
        Per-term weight of the recipe (the idf, or the information gain for
        :class:`BM25Adpt`).
    doc_len : list of int
        Every document's length, in row order.

    See Also
    --------
    BM25Okapi, BM25L, BM25Plus, BM25Adpt, BM25T

    Notes
    -----
    **User.** Pick a subclass by its recipe (:attr:`recipe`); the class name
    alone does not say which choices a variant makes.

    **Developer.** Every recipe writes its formula once, in
    ``_term_contribution``; every scoring path reaches it through
    ``_contribution``, which is what keeps the dense, sparse and engine paths
    bit-identical.
    """

    #: The scoring formula this class implements. Subclasses override it; the
    #: class name is not the recipe, because "BM25Okapi" implies a standard the
    #: implementation makes specific choices within.
    RECIPE_ID: str = "okapi-epsilon-floor/2"
    #: Each scoring parameter's documented domain (keyword arguments of
    #: ``_check_parameter``), checked when an index is built and when it loads.
    _PARAMETER_DOMAINS: Mapping[str, Mapping[str, Any]] = MappingProxyType({})

    @property
    def doc_freqs(self):
        """
        List of dict: Each document's term counts, in row order.

        Notes
        -----
        **Developer.** An index loaded from a ``bm25-index/2`` generation does
        not hold these dicts: they are rebuilt from the persisted arrays the
        first time a path that needs them runs (the reference backend,
        :meth:`get_batch_scores`), and never otherwise.
        """
        freqs = self.__dict__.get("_doc_freqs")
        if freqs is None:
            freqs = self._engine.doc_freqs()
            self._doc_freqs = freqs
        return freqs

    @doc_freqs.setter
    def doc_freqs(self, value):
        self._doc_freqs = value

    def __init__(
        self, corpus, tokenizer=None, doc_ids=None, workers=None, backend="auto"
    ):
        self._workers = (
            None if workers is None else require_count(workers, name="workers")
        )
        self._backend = _check_backend(backend)
        self._engine_cache = None
        self.corpus_size = 0
        self.avgdl = 0
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self.tokenizer = self._record_analyzer(tokenizer)

        if tokenizer:
            corpus = self._tokenize_corpus(corpus)

        nd = self._initialize(corpus)
        self._record_doc_ids(doc_ids)
        self._calc_idf(nd)

    def _initialize(self, corpus):
        nd = {}  # word -> number of documents with word
        num_doc = 0
        for document in _require_token_sequences(corpus):
            self.doc_len.append(len(document))
            num_doc += len(document)

            frequencies = {}
            for word in document:
                if word not in frequencies:
                    frequencies[word] = 0
                frequencies[word] += 1
            self.doc_freqs.append(frequencies)

            for (
                word,
                _freq,
            ) in frequencies.items():  # ruff: ignore[incorrect-dict-iterator]
                try:
                    nd[word] += 1
                except KeyError:  # ruff: ignore[try-except-in-loop]
                    nd[word] = 1

            self.corpus_size += 1

        self.avgdl = num_doc / self.corpus_size
        return nd

    def _record_analyzer(self, tokenizer):
        """
        Record a declared analyzer, and return the callable to tokenise with.

        Parameters
        ----------
        tokenizer : Analyzer, callable or None
            A declared :class:`~scikitplot.rank_bm25._identity.Analyzer`, a bare
            callable, or ``None`` when the caller supplies tokens directly.

        Returns
        -------
        callable or None
            What to call on each document.

        Notes
        -----
        **Developer.** A bare callable is still accepted, and still leaves the
        build unidentifiable -- that is the point of preferring an Analyzer, not
        a reason to refuse working code.
        """
        if isinstance(tokenizer, Analyzer):
            self._analyzer = tokenizer
            return tokenizer.tokenize
        self._analyzer = None
        return tokenizer

    def _tokenize_corpus(self, corpus):
        """
        Tokenise ``corpus``, in process unless the caller asked for workers.

        Notes
        -----
        **User.** Tokenising runs in this process by default. Pass ``workers=N``
        to spread it across processes; that also requires the tokenizer to be
        picklable, which a lambda or a closure is not.

        **Developer.** This previously created ``Pool(cpu_count())``
        unconditionally, so a two-document build started one process per core
        and a lambda tokenizer failed on pickling with no way to opt out. The
        cost and the picklability requirement now both follow from a choice the
        caller made.

        Picklability is checked before the pool starts, and an exception the
        tokenizer raises in a worker propagates unchanged. The previous code
        rebuilt every exception as ``type(exc)(message)``: an ordinary
        tokenizer error was reported as a picklability problem, and an
        exception whose constructor takes several arguments (for example
        ``UnicodeDecodeError``) became an unrelated ``TypeError``.
        """
        workers = getattr(self, "_workers", None)
        if not workers or workers <= 1:
            return [self.tokenizer(document) for document in corpus]
        try:
            pickle.dumps(self.tokenizer)
        except Exception as exc:  # noqa: BLE001 - any pickling failure
            raise TypeError(
                f"workers={workers} needs a picklable tokenizer, and "
                f"{self.tokenizer!r} is not ({type(exc).__name__}: {exc}); a "
                "lambda or a closure is not. Use a module-level function or an "
                "Analyzer, or drop workers= to tokenise in this process."
            ) from exc
        with Pool(workers) as pool:
            return pool.map(self.tokenizer, corpus)

    def _calc_idf(self, nd):
        raise NotImplementedError()

    def _require_query_tokens(self, query):
        """
        Refuse a query that is not a sequence of string tokens.

        Notes
        -----
        **User.** Pass ``query.split()``, not ``query``. A bare string is
        iterable, so it was scored as one token per character.
        """
        if isinstance(query, (str, bytes, bytearray)):
            raise TypeError(
                f"query is a {type(query).__name__}, not a sequence of tokens; "
                "it would be scored one character at a time. Pass "
                "query.split(), or tokenise with the same analyzer used to "
                "build the index."
            )
        tokens = list(query)
        for token in tokens:
            if not isinstance(token, str):
                raise TypeError(
                    f"query contains a {type(token).__name__} token "
                    f"({token!r}); tokens must be strings."
                )
        return tokens

    def get_scores(self, query):
        """
        Score every document in the corpus against ``query``.

        Parameters
        ----------
        query : sequence of str
            Query tokens.

        Returns
        -------
        numpy.ndarray
            One score per document, in row order.

        Raises
        ------
        TypeError
            If ``query`` is a string or holds a non-string token.

        Notes
        -----
        **Developer.** Every scoring path -- this one, :meth:`get_batch_scores`
        and the sparse path behind :meth:`get_top_ids` -- evaluates the one
        recipe formula, :meth:`_term_contribution`, term by term in query
        order, so all three produce the same floating-point values.
        """
        query = self._require_query_tokens(query)
        backend = self._resolved_backend()
        if backend != "reference":
            return self._engine.scores(query, backend)
        return self._reference_scores(query)

    def _reference_scores(self, query):
        """
        Evaluate the recipe formula for every document, term by term.

        Notes
        -----
        **Developer.** The definition the engine is held to: every engine
        result must equal this one bit for bit. Kept callable (``backend=
        "reference"``) so that equality is testable in any environment.
        """
        score = np.zeros(self.corpus_size)
        doc_len = np.array(self.doc_len)
        for q in query:
            q_freq = np.array([(doc.get(q) or 0) for doc in self.doc_freqs])
            score += self._contribution(
                self.idf.get(q) or 0, q_freq, doc_len, self._k1_for(q)
            )
        return score

    def get_batch_scores(self, query, doc_ids):
        """
        Score the documents at the row positions ``doc_ids`` against ``query``.

        Parameters
        ----------
        query : sequence of str
            Query tokens.
        doc_ids : iterable of int
            Row positions (not stable identities) to score: a list, a tuple,
            an array or any iterable, read once.

        Returns
        -------
        list of float
            One score per requested position, in the order given.

        Raises
        ------
        TypeError
            If ``query`` is a string or holds a non-string token. This path used
            to skip the check, so a bare string was scored one character at a
            time -- the defect the check exists to prevent.
        """
        query = self._require_query_tokens(query)
        # One list, used for every step: NumPy reads a tuple index as one
        # index per axis, so ``doc_ids=(0, 2)`` raised IndexError.
        positions = _require_valid_positions(doc_ids, len(self.doc_freqs))
        score = np.zeros(len(positions))
        doc_len = np.array(self.doc_len)[positions]
        for q in query:
            q_freq = np.array([(self.doc_freqs[di].get(q) or 0) for di in positions])
            score += self._contribution(
                self.idf.get(q) or 0, q_freq, doc_len, self._k1_for(q)
            )
        return score.tolist()

    @property
    def recipe(self) -> Recipe:
        """The named, versioned scoring formula this index used."""
        return RECIPES[self.RECIPE_ID]

    @property
    def analyzer(self) -> Analyzer | None:
        """The declared analyzer, or ``None`` when tokens were supplied directly."""
        return getattr(self, "_analyzer", None)

    @property
    def parameters(self) -> dict:
        """The scoring parameters that belong to this index's identity."""
        return {name: getattr(self, name) for name in type(self)._PARAMETER_DOMAINS}

    @property
    def identity(self) -> str:
        """
        Digest of what produced this index: recipe, analyzer and parameters.

        Notes
        -----
        **User.** Two indexes sharing this value were built the same way. It does
        not cover the documents: that is what the corpus records, and folding it
        in here would make a re-tokenisation and a new document look like the
        same kind of change.
        """
        return lexical_identity(self.recipe, self.analyzer, self.parameters)

    def _record_doc_ids(self, doc_ids):
        """
        Record the stable identity of each row, if the caller supplied one.

        Parameters
        ----------
        doc_ids : sequence of str or None
            One identity per document, in row order.

        Raises
        ------
        ValueError
            If the count does not match the corpus, or an identity repeats. One
            identity naming two rows is the same defect the artifact sidecar
            refuses: a hit could then name either row and the caller could not
            tell which.

        Notes
        -----
        **Developer.** Refused here, at the point the mistake is made, rather
        than at query time when the offending call is long gone.
        """
        if doc_ids is None:
            self._doc_ids = None
            return
        ids = tuple(str(value) for value in doc_ids)
        if len(ids) != self.corpus_size:
            raise ValueError(
                f"doc_ids has {len(ids)} entries but the corpus has "
                f"{self.corpus_size}; every row needs exactly one identity."
            )
        seen = set()
        repeated = sorted({i for i in ids if i in seen or seen.add(i)})
        if repeated:
            raise ValueError(
                f"doc_ids repeats {repeated}; one identity cannot name two rows, "
                "because a hit could then name either and the caller could not "
                "tell which."
            )
        self._doc_ids = ids

    @property
    def doc_ids(self):
        """Tuple of str or None: Row identities, in row order."""
        return self._doc_ids

    def _ranked_positions(self, query, n):
        """
        Return the ``n`` best row positions, ties broken by position.

        Notes
        -----
        **Developer.** ``argsort`` is ascending and stable, so reversing it also
        reverses ties: three identical documents came back as rows 2, 1, 0. The
        negated scores sort descending while leaving equal scores in ascending
        row order, which is a tie-break someone chose rather than a side effect
        of how the sort was flipped.
        """
        scores = np.asarray(self.get_scores(query), dtype=float)
        return [int(position) for position in top_positions(scores, n)]

    # -- backend -----------------------------------------------------------

    @property
    def backend(self) -> str:
        """
        The backend this index scores with: ``"numpy"``, ``"numba"`` or ``"reference"``.

        Notes
        -----
        **User.** Every backend returns the same values, bit for bit; only the
        time differs. That is why the backend is not part of :attr:`identity`.
        """
        return self._resolved_backend()

    def _resolved_backend(self) -> str:
        """Resolve the requested backend against this recipe and this process."""
        requested = getattr(self, "_backend", "auto")
        if requested == "reference" or not _is_audited(self):
            return "reference"
        if requested == "numba":
            if not numba_available():
                raise ImportError(
                    "backend='numba' was requested but Numba is not importable "
                    "(or SCIKITPLOT_RANK_BM25_DISABLE_NUMBA=1 is set). Install "
                    "numba, or use backend='auto' to fall back to NumPy."
                )
            return "numba"
        if requested == "auto" and numba_available():
            return "numba"
        return "numpy"

    @property
    def _engine(self):
        """SparseScoreEngine: precomputed contributions, built on first use."""
        engine = getattr(self, "_engine_cache", None)
        if engine is None:
            engine = SparseScoreEngine(self)
            self._engine_cache = engine
        return engine

    def prepare(self):
        """
        Build the scoring engine now, and compile the compiled backend if used.

        Returns
        -------
        BM25
            ``self``, so ``BM25Okapi(corpus).prepare()`` reads naturally.

        Notes
        -----
        **User.** Optional. Without it the first query pays both costs. Call it
        at service start-up, before declaring the service ready, so the first
        request is not the slow one -- compiling the Numba kernel takes
        seconds once per process.
        """
        if self._resolved_backend() != "reference":
            engine = self._engine
            if self._resolved_backend() == "numba":
                engine.scores([], "numba")
        return self

    def get_top_ids(self, query, n=5):
        """
        Return the ``n`` best ``(doc_id, score)`` pairs.

        Parameters
        ----------
        query : sequence of str
            Query tokens.
        n : int, optional
            Maximum number of hits.

        Returns
        -------
        list of tuple
            ``(doc_id, score)`` in descending score, ties in row order.

        Raises
        ------
        ValueError
            If the index holds no identities, or ``n`` is not a valid count.

        Notes
        -----
        **User.** This is the binding to prefer. :meth:`get_top_n` maps row
        offsets into a sequence you pass at query time, which is only correct
        while that sequence is in the same order as the corpus the index was
        built from -- a precondition nothing can check for you.
        """
        query = self._require_query_tokens(query)
        n = require_count(n, name="n")
        if self._doc_ids is None:
            raise ValueError(
                "this index holds no doc_ids, so a hit cannot name a document; "
                "pass doc_ids= when building it, or use get_top_n with a "
                "sequence in corpus order."
            )
        backend = self._resolved_backend()
        if backend == "reference":
            sparse = self._sparse_scores(query)
            ranked = sorted(sparse.items(), key=lambda item: (-item[1], item[0]))
            return [(self._doc_ids[row], float(score)) for row, score in ranked[:n]]
        engine = self._engine
        scores = engine.scores(query, backend)
        rows = top_positions(scores, n, engine.candidate_mask(query))
        return [(self._doc_ids[row], float(scores[row])) for row in rows.tolist()]

    # -- sparse evaluation -------------------------------------------------

    @property
    def _postings(self):
        """
        dict: term -> list of ``(row, frequency)``, built once on demand.

        Notes
        -----
        **Developer.** Derived from ``doc_freqs``, so it stores no information
        the index did not already hold; it inverts it. Built lazily because an
        index that is only ever asked for ``get_scores`` should not pay for it.
        """
        cached = getattr(self, "_postings_cache", None)
        if cached is None:
            cached = {}
            for row, frequencies in enumerate(self.doc_freqs):
                for term, count in frequencies.items():
                    cached.setdefault(term, []).append((row, count))
            self._postings_cache = cached
        return cached

    def candidate_count(self, query):
        """
        Number of documents that contain at least one query term.

        Parameters
        ----------
        query : sequence of str
            Query tokens.

        Returns
        -------
        int
            Documents the sparse path will score.

        Notes
        -----
        **User.** This is what a query actually costs. ``get_scores`` returns one
        value per document in the corpus whatever the query, which is a
        diagnostic rather than a retrieval path.
        """  # ruff: ignore[non-imperative-mood]
        return len(self._candidate_rows(self._require_query_tokens(query)))

    def _candidate_rows(self, query):
        """Return the set of rows that contain at least one query term."""
        rows = set()
        for term in query:
            rows.update(row for row, _ in self._postings.get(term, ()))
        return rows

    def _sparse_scores(self, query):
        """
        Return ``{row: score}`` for documents containing a query term.

        Notes
        -----
        **Developer.** Each candidate's score is the full :meth:`get_scores`
        value: every query term is evaluated, in query order, absent terms
        included. An absent term contributes ``_term_contribution(idf, 0, ...)``,
        which is zero for Okapi but positive for the delta recipes (BM25L, BM25+)
        that lower-bound every term. The previous version added only the terms a
        document contains, which dropped exactly those contributions; because
        they differ with *which* terms a document lacks, ``get_top_ids`` ranked
        differently from ``get_scores`` in about one random BM25L/BM25+ query in
        nine.

        Documents with no query term are not candidates. They all score the
        same zero-frequency baseline (a zero-frequency contribution does not
        depend on document length in any recipe here). For BM25L and BM25+
        every IDF is positive, so that baseline is the lowest score there is and
        leaving those documents out removes a tie at the bottom, not a ranked
        hit. Okapi's epsilon floor is negative when the corpus-average IDF is
        negative (tiny corpora where most terms occur in over half the
        documents); a matching document can then score below a non-matching
        one, and ``get_top_ids`` still returns matching documents only. The
        same holds for BM25-Adpt wherever its information-gain weight is
        negative; BM25T's ``log(N / df)`` is never negative.
        """
        doc_len = self.doc_len
        doc_freqs = self.doc_freqs
        idfs = [self.idf.get(term) or 0 for term in query]
        k1s = [self._k1_for(term) for term in query]
        scores: dict[int, float] = {}
        for row in self._candidate_rows(query):
            frequencies = doc_freqs[row]
            length = doc_len[row]
            score = 0.0
            for term, idf, k1 in zip(query, idfs, k1s):
                score += self._contribution(idf, frequencies.get(term) or 0, length, k1)
            scores[row] = score
        return scores

    def _term_contribution(self, idf, frequency, length):
        """
        Return one term's contribution to one document, per this recipe.

        Parameters
        ----------
        idf : float
            The term's inverse document frequency (0 for an unseen term).
        frequency : int or numpy.ndarray
            The term's frequency in the document(s); 0 where it is absent.
        length : int or numpy.ndarray
            The document length(s), in tokens.

        Returns
        -------
        float or numpy.ndarray
            Shaped like ``frequency``.

        Notes
        -----
        **Developer.** This is the only place a recipe's formula is written.
        Scalars and arrays evaluate the same expression tree, so the dense and
        sparse paths agree to the last bit rather than within a tolerance.
        """
        raise NotImplementedError

    def _k1_for(self, term):
        """
        Return the term-specific ``k1`` of ``term``, or ``None``.

        Notes
        -----
        **Developer.** ``None`` means the recipe has one ``k1`` for every term
        (or none at all) and :meth:`_term_contribution` takes three arguments.
        A recipe that estimates ``k1`` per term overrides this, and
        :meth:`_k1_columns`, and then receives ``k1`` as a fourth argument.
        ``term`` may be ``None`` (the engine's length probe) or a term the
        index has never seen; both have idf 0.
        """
        return

    def _k1_columns(self, terms):
        """Return ``k1`` per vocabulary column as an array, or ``None``."""
        return

    def _contribution(self, idf, frequency, length, k1=None):
        """
        Evaluate :meth:`_term_contribution`, passing ``k1`` only when it is set.

        Notes
        -----
        **Developer.** The single dispatch point every scoring path and the
        engine call, so the constant-``k1`` recipes keep their three-argument
        formula, and therefore their expression trees, untouched.
        """
        if k1 is None:
            return self._term_contribution(idf, frequency, length)
        return self._term_contribution(idf, frequency, length, k1)

    def _recipe_state(self):
        """Return recipe-specific persisted state; ``{}`` unless overridden."""
        return {}

    def _restore_term_statistics(self, root, state, terms):
        """
        Restore and validate recipe-specific per-term statistics, at load.

        Notes
        -----
        **Developer.** A no-op for recipes whose only per-term statistic is the
        idf. The adaptive recipes read their per-term ``k1`` here; it is
        persisted, not recomputed, for the same reason the idf is: its
        estimate uses ``log``/``exp``, whose last bit can differ between NumPy
        builds, and a reload must score exactly as the build did.
        """

    def _check_parameter_relations(self):
        """Check constraints between parameters; a no-op unless overridden."""

    def _length_norm(self, length):
        """
        Return the length normaliser ``1 - b + b * length / avgdl``, never 0.

        Parameters
        ----------
        length : int or numpy.ndarray
            The document length(s), in tokens.

        Returns
        -------
        float or numpy.ndarray
            Shaped like ``length``; ``1.0`` where the normaliser is 0.

        Notes
        -----
        **User.** An empty document scores the recipe's absent-term value for
        every query term (0 for Okapi, the delta lower bound for BM25L and
        BM25+), finite and without a warning, for every ``b`` in ``[0, 1]``.

        **Developer.** The normaliser is 0 only when ``b == 1`` and
        ``length == 0``: ``1 - b`` and ``b * length / avgdl`` are both
        non-negative, and a positive length cannot underflow the quotient
        because ``avgdl`` is at most the longest document. A document of length
        0 holds no term, so every frequency is 0 and the frequency-bearing part
        of each recipe is 0 for *any* positive normaliser; 1.0 is used, which
        turns the former ``0 / 0`` into ``0 / k1`` (or ``0 / 1``). Every other
        normaliser is returned unchanged -- the same expression tree the
        recipes evaluated inline before -- so the score of a non-empty document
        does not change by a bit.
        """
        norm = 1 - self.b + self.b * length / self.avgdl
        if isinstance(norm, np.ndarray):
            return np.where(norm == 0, 1.0, norm)
        return norm if norm != 0 else 1.0

    def _set_parameters(self, values):
        """
        Validate and set every scoring parameter of this recipe.

        Parameters
        ----------
        values : mapping of str to number
            Exactly the names of ``_PARAMETER_DOMAINS``.

        Raises
        ------
        ValueError
            If a name is missing or unknown, or a value is outside its domain.
        TypeError
            If a value is not a real number.

        Notes
        -----
        **Developer.** The one place parameter domains are applied, so an index
        built by a constructor and one reloaded from disk are held to the same
        rules (a persisted ``b=7`` is refused at load, not scored).
        """
        domains = type(self)._PARAMETER_DOMAINS
        if not isinstance(values, dict) or set(values) != set(domains):
            got = sorted(values) if isinstance(values, dict) else type(values).__name__
            raise ValueError(
                f"{type(self).__name__} parameters must be exactly "
                f"{sorted(domains)}, got {got}."
            )
        for name in domains:
            setattr(self, name, _check_parameter(name, values[name], **domains[name]))
        self._check_parameter_relations()

    # -- persistence -------------------------------------------------------

    def _state(self):
        """Return the JSON-serialisable state of this index."""
        analyzer = self.analyzer
        return {
            "schema": _INDEX_SCHEMA,
            "recipe": self.RECIPE_ID,
            "identity": self.identity,
            "parameters": self.parameters,
            "analyzer": (
                None
                if analyzer is None
                # Unpacking, not ``dict | dict``: the union operator needs
                # Python 3.9, and this package supports 3.8.
                else {
                    **dataclasses.asdict(analyzer),
                    "stopwords": sorted(analyzer.stopwords),
                }
            ),
            "corpus_size": self.corpus_size,
            "avgdl": self.avgdl,
            "doc_len": list(self.doc_len),
            "vocabulary": list(self._engine.vocabulary),
            "arrays": {
                name: _array_record(array) for name, array in self._persisted().items()
            },
            "idf": dict(self.idf),
            "average_idf": getattr(self, "average_idf", None),
            "doc_ids": None if self.doc_ids is None else list(self.doc_ids),
            **self._recipe_state(),
        }

    def _persisted(self):
        """
        Persist the postings in the narrowest exact integer width.

        Notes
        -----
        **Developer.** ``rows`` and ``tfs`` are stored as int32 when every
        value fits (fewer than 2**31 documents, counts below 2**31), else as
        int64: 8 bytes per stored (document, term) pair in the common case.
        """
        engine = self._engine
        out = {"indptr": engine.indptr}
        for name in ("rows", "tfs"):
            array = getattr(engine, name)
            narrow = array.size == 0 or int(array.max()) < 2**31
            out[name] = array.astype(np.int32) if narrow else array
        return out

    def save(self, directory):
        """
        Publish this index as a generation behind a pointer.

        Parameters
        ----------
        directory : str or path-like
            Index root. Created if absent.

        Returns
        -------
        pathlib.Path
            The generation directory written.

        Raises
        ------
        OSError
            If the generation or the pointer could not be written. Nothing is
            published in that case, and any previously published generation
            stays current: the pointer is replaced atomically.

        Notes
        -----
        **User.** A saved index reloads without the corpus: the statistics are
        what get published, not the documents.

        **Developer.** Same shape as the corpus artifact and the Annoy bundle:
        candidate, verify by reloading, then move the pointer. The three carry
        their own implementation rather than a shared one, which is the cost of
        each submodule standing alone; the shape is deliberately identical so a
        reader of one recognises the others.
        """
        if self.tokenizer is not None and self.analyzer is None:
            raise ValueError(
                "this index was built with a bare callable tokenizer, which has "
                "no identity that survives the process: two different "
                "tokenizers would produce one durable identity for two "
                "different indexes. Rebuild with an Analyzer before saving, or "
                "keep the index in memory."
            )
        root = pathlib.Path(os.fspath(directory))
        root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._state(), indent=2, sort_keys=True)
        # The generation is named for the state it holds, not for `identity`.
        # identity answers "how was this built" and deliberately excludes the
        # documents, so naming a generation after it made two different corpora
        # built the same way share one directory: the second save found the
        # directory present, wrote nothing, and pointed at the first build.
        build = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        generation = root / f"generation-{build}"
        if not generation.is_dir():
            candidate = root / f".candidate-{uuid.uuid4().hex}"
            try:
                candidate.mkdir(parents=True)
                for name, array in self._persisted().items():
                    np.save(candidate / f"{name}.npy", array)
                # The bytes hashed are the bytes written: write_text would
                # translate "\n" to "\r\n" on Windows, and load would then
                # refuse every index saved there as changed after publication.
                (candidate / _INDEX_NAME).write_bytes(payload.encode("utf-8"))
                type(self).load(candidate)
                os.replace(candidate, generation)
            except BaseException:
                shutil.rmtree(candidate, ignore_errors=True)
                raise
        pointer = json.dumps({"generation": generation.name}, indent=2)
        _replace_atomically(root / _POINTER_NAME, pointer)
        # Keep the current generation and the most recent other one, so a reader
        # that opened the previous build keeps it. Counting inside the loop while
        # removing directories, as an earlier version of this did, prunes a
        # different set depending on iteration order. The order is by integer
        # nanoseconds, then by name: equal times (a coarse filesystem clock, a
        # restored copy) previously fell back to the order the filesystem lists
        # the folder in, so the same saves kept different builds.
        others = sorted(
            (
                child
                for child in root.iterdir()
                if child.is_dir()
                and child.name.startswith("generation-")
                and child.name != generation.name
            ),
            key=lambda child: (child.stat().st_mtime_ns, child.name),
            reverse=True,
        )
        for stale in others[_RETAINED_GENERATIONS - 1 :]:
            shutil.rmtree(stale, ignore_errors=True)
        return generation

    @classmethod
    def load(  # ruff: ignore[too-many-branches]
        cls,
        directory,
        *,
        mmap_mode=None,
    ):
        """
        Load a published index, or a generation directory directly.

        Parameters
        ----------
        directory : str or path-like
            Index root, or a generation directory.
        mmap_mode : {None, "r"}, optional
            ``"r"`` memory-maps the arrays of a ``bm25-index/2`` generation
            read-only instead of reading them into memory.

        Returns
        -------
        BM25
            The reloaded index, ready to query.

        Raises
        ------
        TypeError
            If called on :class:`BM25` itself, which has no formula.
        ValueError
            If the root has no readable pointer, or its pointer does not name
            a ``generation-<sha256>`` folder in the root (a root with no
            pointer is refused rather than guessed at); a published
            generation's ``index.json`` does not hash to its folder's name;
            a required key is missing; the statistics contradict the postings
            (``corpus_size``, ``doc_len``, ``avgdl``, ``doc_ids``, or an
            invalid postings layout); the generation was written under
            another schema; its recipe is not this class's recipe (another
            scorer, or an earlier version of this one's formula); a parameter
            is missing, unknown or outside its domain; or the recorded
            ``identity`` does not match the recipe, analyzer and parameters
            the generation declares.

        Notes
        -----
        **User.** Load with the class that built the index. An index written by
        an earlier version of the formula (an earlier recipe version) is
        refused, not rescored with the current one: rebuild it from the corpus.

        **Developer.** Every check runs before the engine is rebuilt, so a
        wrong artifact fails here with a message naming the cause, never later
        inside the formula. ``identity`` is recomputed from what the generation
        declares and must equal the recorded value, so edited metadata is
        refused; the arrays are covered separately by their SHA-256 digests.
        A generation loaded through its root (or by its published folder
        name) is verified end to end: the folder name is the digest of
        ``index.json``, which records the digest of every array. Every load,
        including a renamed copy, also checks that the statistics agree with
        the postings, at a cost linear in the number of postings.
        """
        if cls._term_contribution is BM25._term_contribution:
            raise TypeError(
                f"{cls.__name__}.load: load an index with the scorer class that "
                f"built it (one of {', '.join(c.__name__ for c in _SCORERS)}); "
                f"{cls.__name__} has no scoring formula."
            )
        root = pathlib.Path(os.fspath(directory))
        if mmap_mode not in (None, "r"):
            raise ValueError(f"mmap_mode must be None or 'r', got {mmap_mode!r}.")
        if not (root / _INDEX_NAME).is_file():
            root = _current_generation(root)
        state, raw = _read_state(root)
        schema = state.get("schema")
        if schema not in _READABLE_SCHEMAS:
            raise ValueError(
                f"index at {root} was written under schema {schema!r}; this "
                f"version reads {_READABLE_SCHEMAS}. Rebuild the index from its "
                "corpus with this version."
            )
        _require_published_state(root, state, raw)
        recipe = state.get("recipe")
        if recipe != cls.RECIPE_ID:
            owner = _scorer_for_recipe(recipe)
            hint = (
                f"load it with {owner}"
                if owner is not None
                else "rebuild it from its corpus with this version"
            )
            raise ValueError(
                f"index at {root} was built with recipe {recipe!r}, and "
                f"{cls.__name__} scores with {cls.RECIPE_ID!r}; {hint}."
            )
        obj = cls.__new__(cls)
        obj.corpus_size = int(state["corpus_size"])
        obj.avgdl = state["avgdl"]
        obj.doc_len = list(state["doc_len"])
        obj.idf = dict(state["idf"])
        obj._engine_cache = None
        terms = list(state["vocabulary"])
        obj.doc_freqs = None  # rebuilt from the arrays only when needed
        for term in terms:
            if not isinstance(term, str):
                raise ValueError(  # ruff: ignore[type-check-without-type-error]
                    f"persisted term {term!r} is not a string; the index "
                    "was written by an incompatible writer."
                )
        arrays = {
            name: _load_array(root, name, state["arrays"][name], mmap_mode)
            for name in _ARRAYS
        }
        _require_consistent_state(root, state, terms, arrays)
        if set(terms) != set(obj.idf) or len(terms) != len(obj.idf):
            raise ValueError(f"index at {root}: vocabulary and idf disagree.")
        obj.tokenizer = None
        obj._postings_cache = None
        obj._backend = "auto"
        if state.get("average_idf") is not None:
            obj.average_idf = state["average_idf"]
        obj._set_parameters(state["parameters"])
        declared = state.get("analyzer")
        obj._analyzer = (
            None
            if declared is None
            else Analyzer(**{**declared, "stopwords": frozenset(declared["stopwords"])})
        )
        ids = state.get("doc_ids")
        obj._doc_ids = None if ids is None else tuple(ids)
        if obj.tokenizer is None and obj._analyzer is not None:
            obj.tokenizer = obj._analyzer.tokenize
        if state.get("identity") != obj.identity:
            raise ValueError(
                f"index at {root}: its recorded identity does not match the "
                "recipe, analyzer and parameters it declares; the metadata was "
                "edited or written by an incompatible writer."
            )
        obj._restore_term_statistics(root, state, terms)
        # Last: the recipe's parameters must be set before its formula runs.
        obj._engine_cache = SparseScoreEngine.from_arrays(
            obj, terms, arrays["indptr"], arrays["rows"], arrays["tfs"]
        )
        return obj

    def get_top_n(self, query, documents, n=5):
        """
        Return the ``n`` best entries of ``documents``, by row position.

        Parameters
        ----------
        query : sequence of str
            Query tokens.
        documents : sequence
            One entry per indexed document, in corpus order.
        n : int, optional
            Maximum number of entries.

        Returns
        -------
        list
            Entries of ``documents``, best first, ties in row order.

        Raises
        ------
        ValueError
            If ``documents`` does not have one entry per indexed document, or
            ``n`` is not a valid count.
        TypeError
            If ``query`` is a string or holds a non-string token.

        See Also
        --------
        get_top_ids : Bind hits to the identities the index holds instead.

        Notes
        -----
        **User.** Correct only while ``documents`` is in the order of the corpus
        the index was built from; the length is checked, the order cannot be.
        Prefer :meth:`get_top_ids`.
        """
        _require_matching_documents(self.corpus_size, documents)
        n = require_count(n, name="n")

        return [documents[p] for p in self._ranked_positions(query, n)]


class BM25Okapi(BM25):
    """
    Okapi BM25 with an epsilon floor on negative IDFs (ATIRE-style IDF).

    Notes
    -----
    The IDF is ``log((N - n + 0.5) / (n + 0.5))``; terms in more than half of
    the documents get a negative value, which is floored to
    ``epsilon * average_idf``. See Trotman, Jia and Crane, "Towards an
    Efficient and Effective Search Engine".
    """

    _PARAMETER_DOMAINS = MappingProxyType(
        {
            "k1": {"minimum": 0, "exclusive_minimum": True},
            "b": {"minimum": 0, "maximum": 1},
            "epsilon": {"minimum": 0},
        }
    )

    def _term_contribution(self, idf, frequency, length):
        """Okapi contribution; the expression tree of the historic dense formula."""
        return idf * (
            frequency
            * (self.k1 + 1)
            / (frequency + self.k1 * self._length_norm(length))
        )

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        k1=1.5,
        b=0.75,
        epsilon=0.25,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        self._set_parameters({"k1": k1, "b": b, "epsilon": epsilon})
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _calc_idf(self, nd):
        """
        Calculate frequencies of terms in documents and in corpus.

        This algorithm sets a floor on the idf values to eps * average_idf
        """
        # collect idf sum to calculate an average idf for epsilon value
        idf_sum = 0
        # collect words with negative idf to set them a special epsilon value.
        # idf can be negative if word is contained in more than half of documents
        negative_idfs = []
        for word, freq in nd.items():
            idf = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            self.idf[word] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(word)
        self.average_idf = idf_sum / len(self.idf)

        eps = self.epsilon * self.average_idf
        for word in negative_idfs:
            self.idf[word] = eps


class BM25L(BM25):
    """
    BM25L: a ``delta`` added to the length-normalised term frequency.

    Parameters
    ----------
    corpus, tokenizer, doc_ids, workers, backend
        As for :class:`BM25`.
    k1 : float, optional
        Term-frequency saturation, ``> 0``.
    b : float, optional
        Length-normalisation strength, in ``[0, 1]``.
    delta : float, optional
        Shift of the normalised term frequency, ``>= 0``.

    See Also
    --------
    BM25Plus : Shifts the whole term contribution instead.

    Notes
    -----
    **User.** The shift lifts long documents relative to Okapi BM25. The idf is
    ``log((N + 1) / (df + 0.5))``, positive for every term.

    References
    ----------
    .. [1] Lv, Y. and Zhai, C. "When documents are very long, BM25 fails!",
       SIGIR 2011.
    """

    RECIPE_ID: str = "bm25l-delta/2"

    _PARAMETER_DOMAINS = MappingProxyType(
        {
            "k1": {"minimum": 0, "exclusive_minimum": True},
            "b": {"minimum": 0, "maximum": 1},
            "delta": {"minimum": 0},
        }
    )

    def _term_contribution(self, idf, frequency, length):
        """BM25L contribution; positive even where ``frequency`` is 0."""
        ctd = frequency / self._length_norm(length)
        return idf * (self.k1 + 1) * (ctd + self.delta) / (self.k1 + ctd + self.delta)

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        k1=1.5,
        b=0.75,
        delta=0.5,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        # Algorithm specific parameters
        self._set_parameters({"k1": k1, "b": b, "delta": delta})
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            idf = math.log(self.corpus_size + 1) - math.log(freq + 0.5)
            self.idf[word] = idf


class BM25Plus(BM25):
    """
    BM25+: a ``delta`` lower bound on every term's contribution.

    Parameters
    ----------
    corpus, tokenizer, doc_ids, workers, backend
        As for :class:`BM25`.
    k1 : float, optional
        Term-frequency saturation, ``> 0``.
    b : float, optional
        Length-normalisation strength, in ``[0, 1]``.
    delta : float, optional
        Lower bound added to each term's frequency part, ``>= 0``.

    See Also
    --------
    BM25L : Shifts the normalised term frequency instead.

    Notes
    -----
    **User.** A document holding a query term always outscores one that does
    not. The idf is ``log((N + 1) / df)``, positive for every term.

    References
    ----------
    .. [1] Lv, Y. and Zhai, C. "Lower-bounding term frequency normalization",
       CIKM 2011.
    """

    RECIPE_ID: str = "bm25plus-delta/2"

    _PARAMETER_DOMAINS = MappingProxyType(
        {
            "k1": {"minimum": 0, "exclusive_minimum": True},
            "b": {"minimum": 0, "maximum": 1},
            "delta": {"minimum": 0},
        }
    )

    def _term_contribution(self, idf, frequency, length):
        """BM25+ contribution; ``idf * delta`` even where ``frequency`` is 0."""
        return idf * (
            self.delta
            + (frequency * (self.k1 + 1))
            / (self.k1 * self._length_norm(length) + frequency)
        )

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        k1=1.5,
        b=0.75,
        delta=1,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        # Algorithm specific parameters
        self._set_parameters({"k1": k1, "b": b, "delta": delta})
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            idf = math.log(self.corpus_size + 1) - math.log(freq)
            self.idf[word] = idf


class BM25Atire(BM25):
    """
    BM25 with the idf ``log(N / df)``, never negative.

    Parameters
    ----------
    corpus, tokenizer, doc_ids, workers, backend
        As for :class:`BM25`.
    k1 : float, optional
        Term-frequency saturation, ``> 0``.
    b : float, optional
        Length-normalisation strength, in ``[0, 1]``.

    See Also
    --------
    BM25Okapi : Floors negative idfs instead.
    BM25Lucene : A smoothed idf that is always positive.

    Notes
    -----
    **User.** Also available as :data:`BM25NonNegIdf`, the same class under a
    name that says what it does. The term part is the standard
    ``(k1 + 1) tf / (k1 norm + tf)``.
    A term in every document gets idf 0, so it neither raises nor lowers a
    score; no term gets a negative idf, so no floor is needed. The defaults
    are the values the variant is evaluated with in the literature.

    **Developer.** One ``k1`` for every term: the three-argument formula, so
    the precomputed engine applies, with an absent-term contribution of 0.

    References
    ----------
    .. [1] Trotman, A., Puurula, A. and Burgess, B. "Improvements to BM25 and
       language models examined", ADCS 2014.
    .. [2] Kamphuis, C., de Vries, A. P., Boytsov, L. and Lin, J. "Which BM25
       do you mean? A large-scale reproducibility study of scoring variants",
       ECIR 2020.

    Examples
    --------
    >>> from scikitplot.rank_bm25 import BM25Atire, BM25NonNegIdf
    >>> index = BM25Atire([["a", "b"], ["a"], ["a", "c"]])
    >>> index.idf["a"], round(index.idf["b"], 4)
    (0.0, 1.0986)
    >>> BM25NonNegIdf is BM25Atire
    True
    """

    RECIPE_ID: str = "bm25-atire/1"

    _PARAMETER_DOMAINS = MappingProxyType(
        {
            "k1": {"minimum": 0, "exclusive_minimum": True},
            "b": {"minimum": 0, "maximum": 1},
        }
    )

    def _term_contribution(self, idf, frequency, length):
        """``idf * (k1 + 1) tf / (tf + k1 norm)``; 0 where the term is absent."""
        return idf * (
            frequency
            * (self.k1 + 1)
            / (frequency + self.k1 * self._length_norm(length))
        )

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        k1=0.9,
        b=0.4,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        self._set_parameters({"k1": k1, "b": b})
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(self.corpus_size / freq)


class BM25Lucene(BM25):
    """
    BM25 with a smoothed, always positive idf.

    Parameters
    ----------
    corpus, tokenizer, doc_ids, workers, backend
        As for :class:`BM25`.
    k1 : float, optional
        Term-frequency saturation, ``> 0``.
    b : float, optional
        Length-normalisation strength, in ``[0, 1]``.

    See Also
    --------
    BM25Atire : The idf ``log(N / df)``, zero for a term in every document.

    Notes
    -----
    **User.** Also available as :data:`BM25SmoothIdf`, the same class under a
    name that says what it does. The idf is
    ``log(1 + (N - df + 0.5) / (df + 0.5))``, positive for
    every term, and the term part is ``tf / (tf + k1 norm)``: without the
    ``(k1 + 1)`` factor, which scales every score by the same constant and so
    changes no ranking. Document lengths are exact. The engine this variant
    is named for stores them approximately, so scores agree with it only
    where it records lengths exactly. The defaults are that engine's.

    **Developer.** One ``k1`` for every term: the three-argument formula, so
    the precomputed engine applies, with an absent-term contribution of 0.

    References
    ----------
    .. [1] Kamphuis, C., de Vries, A. P., Boytsov, L. and Lin, J. "Which BM25
       do you mean? A large-scale reproducibility study of scoring variants",
       ECIR 2020.

    Examples
    --------
    >>> from scikitplot.rank_bm25 import BM25Lucene, BM25SmoothIdf
    >>> index = BM25Lucene([["a", "b"], ["a"], ["a", "c"]])
    >>> round(index.idf["a"], 4), round(index.idf["b"], 4)
    (0.1335, 0.9808)
    >>> BM25SmoothIdf is BM25Lucene
    True
    """

    RECIPE_ID: str = "bm25-lucene/1"

    _PARAMETER_DOMAINS = MappingProxyType(
        {
            "k1": {"minimum": 0, "exclusive_minimum": True},
            "b": {"minimum": 0, "maximum": 1},
        }
    )

    def _term_contribution(self, idf, frequency, length):
        """``idf * tf / (tf + k1 norm)``; 0 where the term is absent."""
        return idf * (frequency / (frequency + self.k1 * self._length_norm(length)))

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        k1=1.2,
        b=0.75,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        self._set_parameters({"k1": k1, "b": b})
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _calc_idf(self, nd):
        for word, freq in nd.items():
            self.idf[word] = math.log(
                1 + (self.corpus_size - freq + 0.5) / (freq + 0.5)
            )


#: Descriptive alias of :class:`BM25Atire`: the same class.
BM25NonNegIdf = BM25Atire

#: Descriptive alias of :class:`BM25Lucene`: the same class.
BM25SmoothIdf = BM25Lucene


class _AdaptiveK1(BM25):
    """
    Shared machinery of the recipes that estimate ``k1`` per term.

    Notes
    -----
    **Developer.** The per-term ``k1`` and the per-term weight are pure
    functions of the postings, the document lengths and ``b``
    (:mod:`scikitplot.rank_bm25._adaptive`). They are computed once when the
    index is built and persisted with it (the weight as ``idf``, ``k1`` as
    ``term_k1``), so a reload scores bit for bit as the build did in any
    environment. A rebuild under another NumPy build can differ in the last
    bit of an estimate, because the estimators use ``log`` and ``exp``. The
    absent-term contribution is 0 for every length, so the precomputed engine
    applies unchanged.
    """

    #: ``k1`` used for a term the index has never seen. Its idf is 0, so the
    #: contribution is 0 for any positive value; 1.0 is used.
    _UNSEEN_K1 = 1.0

    @property
    def term_k1(self):
        """Mapping of str to float: The estimated ``k1`` of every term (read-only)."""
        return MappingProxyType(self._term_k1)

    def _k1_for(self, term):
        return self._term_k1.get(term, self._UNSEEN_K1)

    def _k1_columns(self, terms):
        return np.array([self._term_k1[term] for term in terms], dtype=np.float64)

    def _term_contribution(self, idf, frequency, length, k1):
        """Okapi's expression tree with a per-term ``k1``; 0 where absent."""
        return idf * (
            frequency * (k1 + 1) / (frequency + k1 * self._length_norm(length))
        )

    def _k1_in_domain(self, value):
        """Whether the estimator could have produced ``value``; any positive."""
        return True

    def _estimate(self, indptr, c):
        """Return ``(k1, weight)`` arrays, one entry per term column."""
        raise NotImplementedError

    def _fit(self, terms, indptr, rows, tfs):
        """Estimate per-term ``k1`` and weight from the postings."""
        c = normalised_counts(rows, tfs, self.doc_len, self.avgdl, self.b)
        k1, weight = self._estimate(indptr, c)
        return dict(zip(terms, k1.tolist())), dict(zip(terms, weight.tolist()))

    def _calc_idf(self, nd):
        terms = list(nd)
        indptr, rows, tfs = build_postings(self.doc_freqs, terms)
        self._term_k1, self.idf = self._fit(terms, indptr, rows, tfs)

    def _recipe_state(self):
        return {"term_k1": dict(self._term_k1)}

    def _restore_term_statistics(self, root, state, terms):
        term_k1 = state.get("term_k1")
        if not isinstance(term_k1, dict) or set(term_k1) != set(terms):
            raise ValueError(
                f"index at {root}: term_k1 is missing or does not cover exactly "
                "the vocabulary; the generation was edited or written by an "
                "incompatible writer. Rebuild it from its corpus."
            )
        for term, value in term_k1.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not (math.isfinite(value) and value > 0)
            ):
                raise ValueError(
                    f"index at {root}: term_k1[{term!r}] is {value!r}; every "
                    "k1 must be a positive finite number."
                )
            if not self._k1_in_domain(float(value)):
                raise ValueError(
                    f"index at {root}: term_k1[{term!r}] is {value!r}, which "
                    f"this recipe's parameters ({self.parameters}) cannot "
                    "produce; the generation was edited or written by an "
                    "incompatible writer."
                )
        self._term_k1 = {term: float(term_k1[term]) for term in terms}


class BM25Adpt(_AdaptiveK1):
    """
    BM25-Adpt: ``k1`` and term weight estimated per term by information gain.

    Parameters
    ----------
    corpus, tokenizer, doc_ids, workers, backend
        As for :class:`BM25`.
    b : float, optional
        Length-normalisation strength, in ``[0, 1]``. The default is the
        value the variant was evaluated with.
    k1_min, k1_max : float, optional
        Interval the per-term fit searches, ``0 < k1_min < k1_max``.
    k1_fallback : float, optional
        ``k1`` of a term whose fit is undefined, ``> 0``.

    Attributes
    ----------
    term_k1 : mapping of str to float
        The estimated ``k1`` of every term.
    idf : dict of str to float
        The information gain ``G_1`` of every term, used in place of an idf.

    See Also
    --------
    BM25T : Estimates ``k1`` with a log-logistic model instead.

    Notes
    -----
    **User.** There is no ``k1`` to tune: each term gets the ``k1`` whose
    saturation curve best matches how much information its repeated
    occurrences carry in this collection. A term that no document holds at
    ``c' >= 1.5`` has nothing to fit and takes ``k1_fallback``; in a natural
    vocabulary that is most terms. ``G_1`` is negative where
    ``(df_2 + 0.5) (N + 1) < (df + 1) (df + 0.5)``: for a never-repeated term
    in a very small corpus, or one held by nearly every document. It is used
    as defined, not floored, so such a match lowers a score:
    :meth:`get_top_ids` still returns only documents holding a query term,
    while :meth:`get_top_n`, which ranks every document, then places those
    matches below documents that hold no query term.

    **Developer.** The estimator, the points the definition leaves open and how
    they are settled are in :mod:`scikitplot.rank_bm25._adaptive`. Changing
    any of them changes scores, so it bumps :attr:`RECIPE_ID`.

    References
    ----------
    .. [1] Lv, Y. and Zhai, C. "Adaptive term frequency normalization for
       BM25", CIKM 2011.
    .. [2] Trotman, A., Puurula, A. and Burgess, B. "Improvements to BM25 and
       language models examined", ADCS 2014.

    Examples
    --------
    >>> from scikitplot.rank_bm25 import BM25Adpt
    >>> corpus = [
    ...     ["wind", "wind", "wind", "rain"],
    ...     ["wind", "sun"],
    ...     ["snow"],
    ...     ["sun", "sun"],
    ...     ["rain"],
    ...     ["fog"],
    ...     ["hail"],
    ...     ["frost"],
    ... ]
    >>> index = BM25Adpt(corpus, doc_ids=list("abcdefgh"))
    >>> [doc_id for doc_id, _ in index.get_top_ids(["wind"], n=2)]
    ['a', 'b']
    >>> round(index.idf["wind"], 4)  # G_1, the information gain
    0.848

    In a corpus of a handful of documents ``G_1`` is negative for a term that
    never repeats, so a match lowers the score:

    >>> BM25Adpt([["x"], ["y"], ["z"]]).idf["x"] < 0
    True
    >>> index.recipe.identifier
    'bm25adpt-information-gain/1'
    """

    RECIPE_ID: str = "bm25adpt-information-gain/1"

    _PARAMETER_DOMAINS = MappingProxyType(
        {
            "b": {"minimum": 0, "maximum": 1},
            "k1_min": {"minimum": 0, "exclusive_minimum": True},
            "k1_max": {"minimum": 0, "exclusive_minimum": True},
            "k1_fallback": {"minimum": 0, "exclusive_minimum": True},
        }
    )

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        b=0.3,
        k1_min=0.001,
        k1_max=10.0,
        k1_fallback=0.001,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        self._set_parameters(
            {"b": b, "k1_min": k1_min, "k1_max": k1_max, "k1_fallback": k1_fallback}
        )
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _k1_in_domain(self, value):
        return value == self.k1_fallback or self.k1_min <= value <= self.k1_max

    def _check_parameter_relations(self):
        if not self.k1_min < self.k1_max:
            raise ValueError(
                f"k1_min must be less than k1_max, got k1_min={self.k1_min!r} "
                f"and k1_max={self.k1_max!r}."
            )

    def _estimate(self, indptr, c):
        return estimate_information_gain_k1(
            indptr,
            c,
            self.corpus_size,
            k1_min=self.k1_min,
            k1_max=self.k1_max,
            k1_fallback=self.k1_fallback,
        )


class BM25T(_AdaptiveK1):
    """
    BM25T: ``k1`` estimated per term from a log-logistic model of its counts.

    Parameters
    ----------
    corpus, tokenizer, doc_ids, workers, backend
        As for :class:`BM25`.
    b : float, optional
        Length-normalisation strength, in ``[0, 1]``. The default is the
        value the variant was evaluated with.

    Attributes
    ----------
    term_k1 : mapping of str to float
        The estimated ``k1`` of every term.
    idf : dict of str to float
        ``log(N / df)`` of every term; 0 for a term in every document.

    See Also
    --------
    BM25Adpt : Estimates ``k1`` by information gain instead.

    Notes
    -----
    **User.** There is no ``k1`` to tune. Each term's ``k1`` is the unique
    solution of a moment equation over the documents that hold it, so it
    always exists; it is less stable for a term held by very few documents,
    because the moment is then taken over few values.

    **Developer.** The equation, the proof that its root is unique and the
    solver are in :mod:`scikitplot.rank_bm25._adaptive`.

    References
    ----------
    .. [1] Lv, Y. and Zhai, C. "A log-logistic model-based interpretation of
       TF normalization of BM25", ECIR 2012.
    .. [2] Trotman, A., Puurula, A. and Burgess, B. "Improvements to BM25 and
       language models examined", ADCS 2014.

    Examples
    --------
    >>> from scikitplot.rank_bm25 import BM25T
    >>> corpus = [
    ...     ["wind", "wind", "wind", "rain"],
    ...     ["wind", "sun"],
    ...     ["snow"],
    ...     ["sun", "sun"],
    ...     ["rain"],
    ...     ["fog"],
    ...     ["hail"],
    ...     ["frost"],
    ... ]
    >>> index = BM25T(corpus, doc_ids=list("abcdefgh"))
    >>> [doc_id for doc_id, _ in index.get_top_ids(["wind"], n=2)]
    ['a', 'b']
    >>> round(index.idf["wind"], 4)  # log(N / df) = log(8 / 2)
    1.3863
    >>> index.recipe.identifier
    'bm25t-log-logistic/1'
    """

    RECIPE_ID: str = "bm25t-log-logistic/1"

    _PARAMETER_DOMAINS = MappingProxyType({"b": {"minimum": 0, "maximum": 1}})

    def __init__(  # ruff: ignore[too-many-positional-arguments]
        self,
        corpus,
        tokenizer=None,
        b=0.2,
        doc_ids=None,
        workers=None,
        backend="auto",
    ):
        self._set_parameters({"b": b})
        super().__init__(
            corpus, tokenizer, doc_ids=doc_ids, workers=workers, backend=backend
        )

    def _estimate(self, indptr, c):
        k1 = estimate_log_logistic_k1(indptr, c)
        df = np.diff(np.asarray(indptr, dtype=np.int64)).tolist()
        # math.log, as the other recipes' idf, so the weight is the same double
        # whatever NumPy build computed the postings.
        weight = np.array([math.log(self.corpus_size / d) for d in df])
        return k1, weight


#: Every scorer class this module ships, in documentation order.
_SCORERS = (BM25Okapi, BM25L, BM25Plus, BM25Adpt, BM25T, BM25Atire, BM25Lucene)


def _scorer_for_recipe(recipe):
    """Return the name of the built-in scorer class of ``recipe``, or ``None``."""
    for scorer in _SCORERS:
        if recipe == scorer.RECIPE_ID:
            return scorer.__name__
    return None


#: Formulas whose engine evaluation is covered by the equivalence tests.
_AUDITED_FORMULAS = frozenset(cls._term_contribution for cls in _SCORERS)
