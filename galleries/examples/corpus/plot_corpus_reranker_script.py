"""
Measure what a second look at the search results gains
======================================================

.. currentmodule:: scikitplot.corpus

A search by words knows which words a text contains, not how they belong
together. A cross-encoder reads the question and a text *together* and gives
one number for the pair. That costs more, so it reads only the first hits of a
search and sorts them again: :class:`CrossEncoderReranker` does this in the
``rerank`` stage of a :class:`RetrievalExecutionPlan`.

This example asks the same questions with and without that stage and prints
two numbers:

* **recall@50**: how often the right text is among the 50 candidates. No
  reranker can change it, because it only sorts what the search has found.
* **nDCG@10**: how good the order of the first ten is. This is what a reranker
  can improve.

It runs offline. A small object in this file stands in the place of a model;
it shows how the parts work together, not what a trained model gains. For
that, name a model (it is downloaded, and needs ``sentence-transformers``):

.. code-block:: bash

    SCIKITPLOT_GALLERY_RERANKER=cross-encoder/ms-marco-MiniLM-L6-v2 \\
        python plot_corpus_reranker_script.py

This one has the licence Apache-2.0. Read the licence of a model before you
use it.
"""

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import itertools
import os
import random

from scikitplot.corpus import (
    CorpusDocument,
    CrossEncoderReranker,
    RetrievalConfig,
    RetrievalExecutionPlan,
    RetrievalIndex,
    evaluate_retrieval,
)

# %%
# Texts and questions with known answers
# --------------------------------------
# An invented timetable: 182 bus lines between 14 stops, one line for each
# start and end, each by way of three other stops. Many lines name the two
# stops of a question, but only one goes from the first to the second.

STOPS = (
    "Alder Birch Cedar Elm Fir Hazel Juniper Larch Maple Oak Pine Rowan Spruce Willow"
).split()

rng = random.Random(0)
routes = list(itertools.permutations(STOPS, 2))
rng.shuffle(routes)

documents = []
for line, (start, end) in enumerate(routes, start=1):
    a, b, c = rng.sample([stop for stop in STOPS if stop not in (start, end)], 3)
    documents.append(
        CorpusDocument(
            doc_id=f"line-{line}",
            input_path="memory://timetable",
            chunk_index=line,
            text=f"Line {line} goes from {start} to {end} by way of {a}, {b} and {c}.",
        )
    )

# %%
# Each question has one right text. A rowan is also called mountain ash: who
# asks with that name uses a word that no text contains.

questions, answers = {}, {}
for number in range(1, len(routes) + 1, 4):
    start, end = (
        "Mountain Ash" if stop == "Rowan" else stop for stop in routes[number - 1]
    )
    questions[f"q{number}"] = f"Which line goes from {start} to {end}?"
    answers[f"q{number}"] = {f"line-{number}"}

index = RetrievalIndex()
index.build(documents)
print(len(documents), "texts,", len(questions), "questions")
print(questions["q1"], "->", documents[0].text)

# %%
# The model
# ---------
# A model is named, or it is an object with ``predict(pairs)``. This one
# counts how many neighbouring words of the question stand side by side in the
# text too, so for it "from Oak to Elm" is not "from Elm to Oak".


class SharedNeighbours:
    """Stands in the place of a cross-encoder."""

    @staticmethod
    def neighbours(text):
        words = "".join(c if c.isalnum() else " " for c in text.lower()).split()
        return set(zip(words, words[1:]))

    def predict(self, pairs):
        return [
            len(self.neighbours(question) & self.neighbours(text))
            for question, text in pairs
        ]


reranker = CrossEncoderReranker(
    os.environ.get("SCIKITPLOT_GALLERY_RERANKER") or SharedNeighbours()
)
print(reranker)

# %%
# With and without the stage
# --------------------------
# Both plans search in the same way and look at 50 candidates.

CANDIDATES = 50
search = RetrievalConfig(match_mode="keyword", top_k=CANDIDATES)


def measure(**plan):
    """Return the report of a plan for all questions."""
    return evaluate_retrieval(
        RetrievalExecutionPlan(retrieval=search, **plan).bind(index),
        questions,
        answers,
        metrics=(f"recall@{CANDIDATES}", "ndcg@10"),
    )


before = measure()
after = measure(rerank=reranker, rerank_depth=CANDIDATES, top_k=CANDIDATES)

print(f"{'':16}recall@{CANDIDATES}  nDCG@10")
for name, report in (("search", before), ("search, rerank", after)):
    print(
        f"{name:16}{report.metrics[f'recall@{CANDIDATES}']:9.2f}"
        f"{report.metrics['ndcg@10']:9.2f}"
    )

# %%
# The recall stays. It is not 1: for one question about the mountain ash the
# right text is not among the 50, and then no reranker can put it first. A
# better search helps there.
#
# One question, before and after
# ------------------------------
# Each hit keeps both numbers. They are no probabilities: they only say which
# text fits this question better, for this model.

question = questions["q73"]  # the search puts its answer at place 9
plain = RetrievalExecutionPlan(retrieval=search).run(index, question)
plan = RetrievalExecutionPlan(
    retrieval=search, rerank=reranker, rerank_depth=CANDIDATES, top_k=3
)
result = plan.run(index, question)

places = {hit.doc_id: place for place, hit in enumerate(plain, start=1)}
print(question)
for place, hit in enumerate(result, start=1):
    print(
        f"{places[hit.doc_id]:3} -> {place}  search {hit.hit.score:.2f}"
        f"  rerank {hit.rerank_score:.2f}  {hit.doc.text}"
    )
stage = result.stage("rerank")
print(stage.status.value, "-", stage.component)

# %%
# How deep?
# ---------
# The time grows with the depth: the model reads every pair. The plan returns
# at most ``rerank_depth`` hits, because the numbers of the search and those of
# the model cannot be compared; so depth 5 is measured with five hits. How much
# each step gains depends on the texts, the search and the model. Measure it
# with your own questions, and stop where the gain does.

print("depth  ms/question  nDCG@10")
for depth in (5, 10, 20, CANDIDATES):
    report = measure(rerank=reranker, rerank_depth=depth, top_k=min(depth, 10))
    milliseconds = 1000 * report.latency["mean"]
    print(f"{depth:5}{milliseconds:13.1f}{report.metrics['ndcg@10']:9.2f}")

# %%
#
# .. tags::
#
#    model-workflow: corpus
#    level: intermediate
#    purpose: showcase
