# scikitplot/corpus/_rerankers.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
A local reranker for the ``rerank`` stage: :class:`CrossEncoderReranker`.

A search compares a question with texts that were turned into words or vectors
before the question was known. A cross-encoder reads the question and one text
together and gives one number for the pair. That is slower and usually more
exact, so it is used on the first hits of a search only.

Notes
-----
**User.** Give a :class:`CrossEncoderReranker` to
:class:`~scikitplot.corpus.RetrievalExecutionPlan` as ``rerank=``.

**Developer.** The stage itself (depth, ties, failures, the scores kept in
each hit) belongs to :mod:`scikitplot.corpus._execution` and is not repeated
here. This module only turns a question and hits into one number for each hit.
"""

from __future__ import annotations

import threading
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from ._embeddings._embedding import _UnreadTextNotice
from ._execution import _positive_int, _positive_seconds

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__: list[str] = ["CrossEncoderReranker"]

#: Pairs scored at once, when the user does not say how many.
_BATCH_SIZE = 32


def _tokens_read(model: Any) -> Any:
    """
    Return how many tokens of a pair ``model`` reads.

    Parameters
    ----------
    model : object
        A loaded model.

    Returns
    -------
    object
        What the model states, ``None`` when it states nothing.

    Notes
    -----
    **Developer.** ``CrossEncoder.max_length`` is called ``max_seq_length``
    since sentence-transformers 5.4, where the old name warns. Before 4.0 it
    is ``None`` unless the user set it, and the tokenizer has the limit.
    """
    if hasattr(model, "max_seq_length"):
        limit = model.max_seq_length
    else:
        limit = getattr(model, "max_length", None)
    if limit is None:
        limit = getattr(getattr(model, "tokenizer", None), "model_max_length", None)
    return limit


class CrossEncoderReranker:
    """
    Score hits with a model that reads the question and a text together.

    Parameters
    ----------
    model : str or object
        The name of a cross-encoder on the Hugging Face hub or a local folder,
        loaded with ``sentence_transformers.CrossEncoder`` at the first call.
        Or an object with ``predict(pairs)``, which takes a list of
        ``(question, text)`` and returns one number for each pair. There is no
        default: no model is loaded that you did not name.
    revision : str or None, default=None
        The commit, tag or branch of a named model; ``None`` takes the current
        one, which can change.
    batch_size : int, default=32
        Pairs scored at once.
    max_length : int or None, default=None
        Tokens a named model reads of a pair; ``None`` takes its own limit.
    device : str or None, default=None
        Where a named model runs, such as ``"cpu"`` or ``"cuda"``; ``None``
        lets the library choose.
    max_seconds : float or None, default=None
        Seconds that one call may take, looked at before each batch. When they
        are over, the call raises :class:`TimeoutError`. The time to load the
        model does not count.

    Raises
    ------
    TypeError, ValueError
        For an argument of the wrong type or out of range, and for
        ``revision``, ``max_length`` or ``device`` with a model that is loaded
        already.

    See Also
    --------
    scikitplot.corpus.RetrievalExecutionPlan : Calls it, as ``rerank=``.
    scikitplot.corpus.evaluate_retrieval : Measures what it gains.
    scikitplot.corpus.resolve_hub_revision : The commit to give as
        ``revision``.

    Notes
    -----
    **User.**

    * It only sorts what the search has found. When the right text is not
      among the hits, no reranker helps: measure the recall of the search
      first.
    * The scores say which text fits better, for one question and one model.
      They are no probabilities, also when they lie between 0 and 1, and those
      of two models or two questions cannot be compared.
    * The model reads ``doc.text``, the text that a person reads, and not
      ``doc.normalized_text``.
    * Most models read about 512 tokens, question and text together, and drop
      the rest without a message. One warning for each reranker says how many
      pairs were too long. A fixed instruction that a model adds to every pair
      is not counted.
    * The time grows with the number of hits, so set ``rerank_depth`` in the
      plan. The plan looks at its ``deadline_seconds`` only before the stage
      begins; ``max_seconds`` is looked at between batches. Neither stops a
      batch that is running.
    * When the model cannot be loaded, gives something that is no number, or
      takes too long, the plan reports the stage as ``failed`` and keeps the
      order of the search. With ``on_error="raise"`` you see the error.
    * To repeat a result, give ``revision``. The model and its revision stand
      in the ``component`` of the stage's outcome.

    **Developer.** Each text is scored once, the longest first, so that a
    batch holds texts of like length and is not filled up to its longest one.
    The same hits always make the same batches, and two hits with the same
    text get the same number, so they keep their order.

    References
    ----------
    .. [1] R. Nogueira and K. Cho, "Passage Re-ranking with BERT",
       arXiv:1901.04085, 2019.

    Examples
    --------
    A small object in the place of a model, which counts shared words:

    >>> from scikitplot.corpus import (
    ...     CorpusDocument,
    ...     CrossEncoderReranker,
    ...     RetrievalConfig,
    ...     RetrievalExecutionPlan,
    ...     RetrievalIndex,
    ... )
    >>> class SharedWords:
    ...     def predict(self, pairs):
    ...         return [len(set(q.split()) & set(t.split())) for q, t in pairs]
    >>> texts = ["the cat", "the cat sat", "a dog sat on the mat"]
    >>> index = RetrievalIndex()
    >>> index.build(
    ...     [
    ...         CorpusDocument.create(input_path="a.txt", chunk_index=i, text=text)
    ...         for i, text in enumerate(texts)
    ...     ]
    ... )
    >>> plan = RetrievalExecutionPlan(
    ...     retrieval=RetrievalConfig(match_mode="keyword", top_k=50),
    ...     rerank=CrossEncoderReranker(SharedWords()),
    ...     rerank_depth=50,
    ...     top_k=2,
    ... )
    >>> [(hit.doc.text, hit.score) for hit in plan.run(index, "the dog sat")]
    [('a dog sat on the mat', 3.0), ('the cat sat', 2.0)]

    A real model, here with the licence Apache-2.0:

    >>> reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L6-v2")
    >>> reranker  # nothing is loaded yet
    CrossEncoderReranker('cross-encoder/ms-marco-MiniLM-L6-v2')
    """

    def __init__(
        self,
        model: Any,
        *,
        revision: str | None = None,
        batch_size: int = _BATCH_SIZE,
        max_length: int | None = None,
        device: str | None = None,
        max_seconds: float | None = None,
    ) -> None:
        owner = type(self).__name__
        named = isinstance(model, str)
        if named and not model.strip():
            raise ValueError(f"{owner}: model is an empty name.")
        if not named and (
            isinstance(model, type) or not callable(getattr(model, "predict", None))
        ):
            raise TypeError(
                f"{owner}: model must be the name of a model (str) or an object"
                f" with predict(pairs), got {model!r}."
            )
        for name, value in (("revision", revision), ("device", device)):
            if value is None:
                continue
            if not isinstance(value, str):
                raise TypeError(
                    f"{owner}.{name} must be a str or None, got {type(value).__name__}."
                )
            if not value.strip():
                raise ValueError(f"{owner}.{name} is empty.")
        self.batch_size = _positive_int(batch_size, f"{owner}.batch_size")
        if max_length is not None:
            _positive_int(max_length, f"{owner}.max_length")
        if max_seconds is not None:
            max_seconds = _positive_seconds(max_seconds, f"{owner}.max_seconds")
        load = {"revision": revision, "max_length": max_length, "device": device}
        self._load_kwargs = {k: v for k, v in load.items() if v is not None}
        if self._load_kwargs and not named:
            raise ValueError(
                f"{owner}: {', '.join(self._load_kwargs)} can only be set for a"
                " model that is loaded by its name; this one is loaded already."
            )
        self.model = model
        self.revision = revision
        self.max_length = max_length
        self.device = device
        self.max_seconds = max_seconds
        self._loaded = None if named else model
        self._lock = threading.Lock()
        self._unread = _UnreadTextNotice(
            model if named else type(model).__name__,
            owner=owner,
            unit="pairs",
            each="reranker",
        )

    def __repr__(self) -> str:
        """Return the call that makes it, without what is left at its default."""
        named = isinstance(self.model, str)
        parts = [repr(self.model) if named else type(self.model).__name__]
        parts += [f"{name}={value!r}" for name, value in self._load_kwargs.items()]
        if self.batch_size != _BATCH_SIZE:
            parts.append(f"batch_size={self.batch_size}")
        if self.max_seconds is not None:
            parts.append(f"max_seconds={self.max_seconds}")
        return f"{type(self).__name__}({', '.join(parts)})"

    @property
    def __name__(self) -> str:
        """What a plan writes down as the ``component`` of its rerank stage."""
        return repr(self)

    def __call__(self, query: str, hits: Sequence[Any]) -> list[float]:
        """
        Return one number for each hit, higher for a better fit.

        Parameters
        ----------
        query : str
            The question.
        hits : sequence of PlannedHit
            The hits; the text of each is ``hit.doc.text``.

        Returns
        -------
        list of float
            In the order of ``hits``.

        Raises
        ------
        ImportError
            If a model is named and sentence-transformers is not installed.
        TypeError
            If a hit has no text.
        ValueError
            If the model does not give one number for each pair.
        TimeoutError
            If ``max_seconds`` are over before every text has its number.
        """
        texts = [self._text(hit, position) for position, hit in enumerate(hits)]
        if not texts:
            return []
        model = self._load()
        started = perf_counter()
        self._unread.check(model, texts, query=query, limit=_tokens_read(model))
        distinct = sorted(dict.fromkeys(texts), key=len, reverse=True)
        scores: dict[str, float] = {}
        for start in range(0, len(distinct), self.batch_size):
            spent = perf_counter() - started
            if self.max_seconds is not None and spent >= self.max_seconds:
                raise TimeoutError(
                    f"{self!r}: {len(scores)} of {len(distinct)} texts have a"
                    f" score after {spent:.3g} s."
                )
            batch = distinct[start : start + self.batch_size]
            scores.update(zip(batch, self._score(model, query, batch)))
        return [scores[text] for text in texts]

    @staticmethod
    def _text(hit: Any, position: int) -> str:
        """Return the text of a hit, or say which hit has none."""
        text = getattr(hit.doc, "text", None)
        if not isinstance(text, str):
            raise TypeError(
                f"hit {position} ({getattr(hit, 'key', None)!r}): a reranker needs"
                f" doc.text as a str, got {type(text).__name__}."
            )
        return text

    def _load(self) -> Any:
        """Return the model; a named one is loaded at the first call."""
        if self._loaded is not None:
            return self._loaded
        with self._lock:
            if self._loaded is None:
                try:
                    from sentence_transformers import (  # type: ignore[] # noqa: PLC0415
                        CrossEncoder,
                    )
                except ModuleNotFoundError as exc:
                    if exc.name != "sentence_transformers":
                        raise  # it is there, and something it needs is not
                    raise ImportError(
                        f"sentence_transformers is required for"
                        f" {type(self).__name__} with a named model.\nInstall it"
                        " with: pip install sentence-transformers"
                    ) from exc
                self._loaded = CrossEncoder(self.model, **self._load_kwargs)
        return self._loaded

    def _score(self, model: Any, query: str, batch: list[str]) -> list[float]:
        """Return the numbers of one batch, checked for their count."""
        pairs = [(query, text) for text in batch]
        if isinstance(self.model, str):
            produced = model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            )
        else:
            produced = model.predict(pairs)
        numbers = np.asarray(produced)
        if numbers.shape != (len(batch),) or numbers.dtype.kind not in "fiu":
            raise ValueError(
                f"{self!r}: the model must give one number for each pair, got"
                f" {numbers.dtype} of shape {numbers.shape} for {len(batch)}"
                " pairs. A model that gives several numbers sorts into classes"
                " and is no reranker."
            )
        return [float(number) for number in numbers]
