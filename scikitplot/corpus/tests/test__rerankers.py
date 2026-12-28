# scikitplot/corpus/tests/test__rerankers.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
A local reranker for the ``rerank`` stage: CrossEncoderReranker.

No test loads a real model or uses the network: small objects stand in the
place of the model and of the library.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
import threading
import types

import numpy as np
import pytest

from .. import (
    CorpusDocument,
    CrossEncoderReranker,
    RetrievalExecutionPlan,
    StageStatus,
    evaluate_retrieval,
)
from .. import _rerankers
from .._embeddings._embedding import logger as notice_logger

QUESTION = "who wrote the blue letter"
ANSWER = "the clerk wrote the blue letter at night"
#: Where the search puts the answer, counted from 0.
PLACE = 8
CANDIDATES = 50
DEPTH = 20


class SharedWords:
    """A model that counts the words a question and a text share."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        return np.array(
            [float(len(set(q.split()) & set(t.split()))) for q, t in pairs]
        )

    @property
    def pairs(self):
        return [pair for call in self.calls for pair in call]


class Gives:
    """A model that gives what it was told to."""

    def __init__(self, *produced):
        self.produced = list(produced)

    def predict(self, pairs):
        return self.produced.pop(0)


class FixedIndex:
    """A search that returns its documents in the order it got them."""

    def __init__(self, texts):
        self.hits = [
            types.SimpleNamespace(doc=document(i, text), score=1.0 - i / 100)
            for i, text in enumerate(texts)
        ]

    def search(self, query, **kwargs):
        return list(self.hits)


def document(number, text, **kwargs):
    return CorpusDocument(
        doc_id=f"d{number}",
        input_path="memory://texts",
        chunk_index=number,
        text=text,
        **kwargs,
    )


def hits_of(*texts):
    return FixedIndex(texts).hits


def ids(result):
    return [hit.doc_id for hit in result]


@pytest.fixture
def index():
    texts = [f"page {i} of the inventory" for i in range(CANDIDATES)]
    texts[PLACE] = ANSWER
    return FixedIndex(texts)


@pytest.fixture
def library(monkeypatch):
    """Put a small sentence_transformers in the place of the real one."""

    class CrossEncoder(SharedWords):
        made = []

        def __init__(self, name, **kwargs):
            super().__init__()
            self.name, self.kwargs, self.options = name, kwargs, []
            self.made.append(self)

        def predict(self, pairs, **kwargs):
            self.options.append(kwargs)
            return super().predict(pairs)

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = CrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return CrossEncoder


# ------------------------------------------------------------- in the plan


class TestInThePlan:
    def test_the_answer_goes_from_place_nine_to_the_first(self, index):
        before = RetrievalExecutionPlan().run(index, QUESTION)
        assert ids(before)[PLACE] == f"d{PLACE}"
        result = RetrievalExecutionPlan(
            rerank=CrossEncoderReranker(SharedWords()), rerank_depth=DEPTH, top_k=10
        ).run(index, QUESTION)
        assert result.stage("rerank").status is StageStatus.SUCCESS
        first = result[0]
        assert first.doc_id == f"d{PLACE}"
        assert first.doc is index.hits[PLACE].doc
        # Both numbers stay, so that a search can be measured afterwards.
        assert first.rerank_score == first.score == 4.0
        assert first.hit.score == index.hits[PLACE].score

    def test_only_the_first_hits_are_read(self, index):
        model = SharedWords()
        RetrievalExecutionPlan(
            rerank=CrossEncoderReranker(model), rerank_depth=DEPTH, top_k=10
        ).run(index, QUESTION)
        assert len(model.pairs) == DEPTH
        assert {q for q, _ in model.pairs} == {QUESTION}

    def test_equal_numbers_keep_the_order_from_before(self, index):
        result = RetrievalExecutionPlan(rerank=CrossEncoderReranker(SharedWords())).run(
            index, QUESTION
        )
        others = [i for i in ids(RetrievalExecutionPlan().run(index, "q"))]
        others.remove(f"d{PLACE}")
        assert ids(result) == [f"d{PLACE}", *others]

    @pytest.mark.parametrize(
        ("model", "message"),
        [
            (Gives([1.0, float("nan"), 2.0]), "not finite"),
            (Gives([1.0, 2.0]), "one number for each pair"),
        ],
    )
    def test_a_bad_answer_fails_and_the_order_stays(self, model, message):
        index = FixedIndex(["ccc", "bb", "a"])
        result = RetrievalExecutionPlan(rerank=CrossEncoderReranker(model)).run(
            index, QUESTION
        )
        stage = result.stage("rerank")
        assert stage.status is StageStatus.FAILED
        assert message in stage.error.message
        assert ids(result) == ["d0", "d1", "d2"]
        assert [hit.rerank_score for hit in result] == [None] * 3

    def test_a_missing_library_fails_and_the_order_stays(self, index, monkeypatch):
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        plan = RetrievalExecutionPlan(rerank=CrossEncoderReranker("some/model"))
        result = plan.run(index, QUESTION)
        stage = result.stage("rerank")
        assert stage.status is StageStatus.FAILED
        assert "pip install sentence-transformers" in stage.error.message
        assert ids(result) == ids(RetrievalExecutionPlan().run(index, QUESTION))

    def test_no_hits_load_no_model(self, library):
        reranker = CrossEncoderReranker("some/model")
        result = RetrievalExecutionPlan(rerank=reranker).run(FixedIndex([]), QUESTION)
        assert result.stage("rerank").status is StageStatus.SKIPPED
        assert reranker(QUESTION, []) == []
        assert library.made == []

    def test_one_hit(self):
        result = RetrievalExecutionPlan(rerank=CrossEncoderReranker(SharedWords())).run(
            FixedIndex([ANSWER]), QUESTION
        )
        assert [(hit.doc_id, hit.score) for hit in result] == [("d0", 4.0)]

    def test_the_report_names_the_model_and_its_revision(self, index, library):
        reranker = CrossEncoderReranker("some/model", revision="abc123")
        stage = (
            RetrievalExecutionPlan(rerank=reranker).run(index, "q").stage("rerank")
        )
        assert "'some/model'" in stage.component
        assert "revision='abc123'" in stage.component

    def test_it_is_measured_by_the_harness(self, index):
        def measured(plan):
            report = evaluate_retrieval(
                plan.bind(index),
                {"q": QUESTION},
                {"q": {f"d{PLACE}"}},
                metrics=("mrr@10", "recall@50"),
            )
            return dict(report.metrics)

        assert measured(RetrievalExecutionPlan()) == {
            "mrr@10": 1 / (PLACE + 1),
            "recall@50": 1.0,
        }
        reranker = CrossEncoderReranker(SharedWords())
        assert measured(RetrievalExecutionPlan(rerank=reranker)) == {
            "mrr@10": 1.0,
            "recall@50": 1.0,
        }


# --------------------------------------------------------------- one call


class TestOneCall:
    def test_the_numbers_come_in_the_order_of_the_hits(self):
        texts = ["blue", "the blue letter", "", "nothing here", "who wrote"]
        reranker = CrossEncoderReranker(SharedWords(), batch_size=2)
        assert reranker(QUESTION, hits_of(*texts)) == [1.0, 3.0, 0.0, 0.0, 2.0]

    def test_pairs_go_in_batches_the_longest_first(self):
        model = SharedWords()
        CrossEncoderReranker(model, batch_size=2)(
            "q", hits_of("aa", "a", "aaaaa", "aaa", "aaaa")
        )
        assert [[len(t) for _, t in call] for call in model.calls] == [
            [5, 4],
            [3, 2],
            [1],
        ]

    def test_the_same_text_is_scored_once(self):
        # A model gives a text another number in another batch, by rounding.
        model = Gives([0.5, 0.7])
        reranker = CrossEncoderReranker(model)
        assert reranker("q", hits_of("same", "x", "same")) == [0.5, 0.7, 0.5]

    def test_the_text_that_a_person_reads_is_sent(self):
        model = SharedWords()
        hit = types.SimpleNamespace(
            doc=document(0, "The Blue Letter", normalized_text="the blue letter")
        )
        CrossEncoderReranker(model)("q", [hit])
        assert model.pairs == [("q", "The Blue Letter")]

    def test_a_hit_without_text_is_named(self):
        hits = [*hits_of("fine"), types.SimpleNamespace(doc=object(), key="d7")]
        with pytest.raises(TypeError, match=r"hit 1 \('d7'\).*NoneType"):
            CrossEncoderReranker(SharedWords())("q", hits)

    @pytest.mark.parametrize(
        "produced",
        [
            np.zeros((2, 3)),
            np.zeros((2, 1)),
            [1.0],
            0.5,
            ["1.0", "2.0"],
            [True, False],
            [None, 1.0],
        ],
    )
    def test_anything_but_one_number_for_each_pair_is_refused(self, produced):
        with pytest.raises(ValueError, match="one number for each pair"):
            CrossEncoderReranker(Gives(produced))("q", hits_of("a", "b"))

    def test_the_numbers_are_plain_floats(self):
        for produced in (np.array([1, 2]), np.array([1, 2], dtype=np.float32), [1, 2]):
            scores = CrossEncoderReranker(Gives(produced))("q", hits_of("ab", "a"))
            assert scores == [1.0, 2.0]
            assert {type(score) for score in scores} == {float}


class TestTimeLimit:
    @pytest.fixture
    def clock(self, monkeypatch):
        """Let every batch take two seconds."""
        now = [0.0]
        monkeypatch.setattr(_rerankers, "perf_counter", lambda: now[0])

        class Slow(SharedWords):
            def predict(self, pairs):
                now[0] += 2.0
                return super().predict(pairs)

        return Slow

    def test_the_next_batch_does_not_begin(self, clock):
        model = clock()
        reranker = CrossEncoderReranker(model, batch_size=2, max_seconds=4)
        with pytest.raises(TimeoutError, match="4 of 6 texts have a score after 4 s"):
            reranker("q", hits_of(*"abcdef"))
        assert len(model.calls) == 2

    def test_a_finished_call_is_kept_also_when_it_took_longer(self, clock):
        reranker = CrossEncoderReranker(clock(), max_seconds=1)
        assert reranker("q", hits_of("a", "b")) == [0.0, 0.0]

    def test_without_a_limit_it_goes_on(self, clock):
        model = clock()
        CrossEncoderReranker(model, batch_size=1)("q", hits_of(*"abcdef"))
        assert len(model.calls) == 6

    def test_the_time_to_load_does_not_count(self, clock, library, monkeypatch):
        begin = library.__init__

        def slow_begin(self, *args, **kwargs):
            clock().predict([])
            begin(self, *args, **kwargs)

        monkeypatch.setattr(library, "__init__", slow_begin)
        reranker = CrossEncoderReranker("some/model", max_seconds=1)
        assert reranker("q", hits_of("a")) == [0.0]

    def test_the_plan_keeps_the_order(self, clock, index):
        reranker = CrossEncoderReranker(clock(), batch_size=5, max_seconds=3)
        result = RetrievalExecutionPlan(rerank=reranker).run(index, QUESTION)
        stage = result.stage("rerank")
        assert stage.status is StageStatus.FAILED
        assert "10 of 50 texts" in stage.error.message
        assert ids(result)[PLACE] == f"d{PLACE}"


# ------------------------------------------------------------ a named model


class TestNamedModel:
    def test_it_is_loaded_at_the_first_call_and_kept(self, library):
        reranker = CrossEncoderReranker("some/model")
        assert library.made == []
        for _ in range(2):
            assert reranker(QUESTION, hits_of(ANSWER)) == [4.0]
        (model,) = library.made
        assert model.name == "some/model"
        assert model.kwargs == {}  # an old library may not know the others

    def test_the_settings_reach_the_library(self, library):
        reranker = CrossEncoderReranker(
            "some/model", revision="abc", max_length=256, device="cpu", batch_size=64
        )
        reranker("q", hits_of("a"))
        (model,) = library.made
        assert model.kwargs == {"revision": "abc", "max_length": 256, "device": "cpu"}
        assert model.options == [{"batch_size": 64, "show_progress_bar": False}]

    def test_threads_load_it_once(self, library, monkeypatch):
        begin = library.__init__

        def slow_begin(self, *args, **kwargs):
            threading.Event().wait(0.1)  # so that the others arrive meanwhile
            begin(self, *args, **kwargs)

        monkeypatch.setattr(library, "__init__", slow_begin)
        reranker = CrossEncoderReranker("some/model")
        start = threading.Barrier(8)

        def work():
            start.wait()
            reranker("q", hits_of("a"))

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(library.made) == 1

    def test_a_model_that_does_not_load_is_tried_again(self, library, monkeypatch):
        begin = library.__init__

        def no_network(self, *args, **kwargs):
            raise OSError("some/model is not there")

        reranker = CrossEncoderReranker("some/model")
        monkeypatch.setattr(library, "__init__", no_network)
        with pytest.raises(OSError, match="is not there"):
            reranker("q", hits_of("a"))
        monkeypatch.setattr(library, "__init__", begin)
        assert reranker("q", hits_of("a")) == [0.0]

    def test_a_missing_library_says_what_to_install(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        with pytest.raises(ImportError, match="pip install sentence-transformers"):
            CrossEncoderReranker("some/model")("q", hits_of("a"))

    def test_a_broken_library_says_what_is_broken(self, monkeypatch, tmp_path):
        # It is installed, so "install it" would be the wrong advice.
        folder = tmp_path / "sentence_transformers"
        folder.mkdir()
        (folder / "__init__.py").write_text("import a_part_that_is_gone\n", encoding="utf-8")
        monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ModuleNotFoundError, match="a_part_that_is_gone") as caught:
            CrossEncoderReranker("some/model")("q", hits_of("a"))
        assert "pip install" not in str(caught.value)


# --------------------------------------------------- pairs that are cut off


class WordTokenizer:
    """One token for each word, and three around the two parts."""

    model_max_length = 10**30  # as transformers writes "no limit"

    def __init__(self):
        self.calls = []

    def __deepcopy__(self, memo):
        return self  # so that the test sees the calls

    def __call__(self, questions, texts, **kwargs):
        self.calls.append(kwargs)
        return {
            "input_ids": [
                [0, *q.split(), 0, *t.split(), 0] for q, t in zip(questions, texts)
            ]
        }


class TestPairsReadOnlyInPart:
    question = "one two"  # with a text of 5 words this makes 10 tokens
    fits = "a b c d e"
    too_long = "a b c d e f g"

    def model(self, **attributes):
        model = SharedWords()
        model.tokenizer = WordTokenizer()
        for name, value in attributes.items():
            setattr(model, name, value)
        return model

    @pytest.fixture
    def said(self, captured_logger, caplog):
        with captured_logger(logging.DEBUG, notice_logger):
            yield lambda: [
                (record.levelname, record.getMessage()) for record in caplog.records
            ]

    def test_one_warning_with_the_numbers(self, said):
        reranker = CrossEncoderReranker(self.model(max_seq_length=10))
        hits = hits_of(self.fits, self.too_long, "short", self.too_long + " h")
        for _ in range(3):
            reranker(self.question, hits)
        ((level, text),) = said()
        assert level == "WARNING"
        assert text.startswith("CrossEncoderReranker: 2 of 4 pairs are longer than")
        assert "the 10 tokens that model 'SharedWords' reads" in text
        assert "the longest has 13" in text
        assert "once for each reranker and counts only the pairs of this call" in text

    def test_the_question_counts_too(self, said):
        reranker = CrossEncoderReranker(self.model(max_seq_length=10))
        reranker(self.question, hits_of(self.fits))
        assert said() == []
        reranker(self.question + " three", hits_of(self.fits))
        assert len(said()) == 1

    def test_the_name_of_a_named_model_is_said(self, said, library):
        library.max_seq_length = 10
        library.tokenizer = WordTokenizer()
        CrossEncoderReranker("some/model")(self.question, hits_of(self.too_long))
        ((_, text),) = said()
        assert "model 'some/model' reads" in text

    def test_the_limit_of_every_version_is_found(self, said):
        class New(SharedWords):
            """sentence-transformers 5.4 and later: the old name warns."""

            max_seq_length = 10

            @property
            def max_length(self):
                raise AssertionError("the old name was read")

        new = New()
        new.tokenizer = WordTokenizer()
        old = self.model(max_length=10)
        oldest = self.model(max_length=None)
        oldest.tokenizer.model_max_length = 10
        for count, model in enumerate((new, old, oldest), start=1):
            CrossEncoderReranker(model)(self.question, hits_of(self.too_long))
            assert len(said()) == count

    @pytest.mark.parametrize("attributes", [{}, {"max_seq_length": None}])
    def test_a_model_without_a_limit_is_not_counted(self, said, attributes):
        model = self.model(**attributes)
        CrossEncoderReranker(model)(self.question, hits_of(self.too_long * 100))
        assert said() == []
        assert model.tokenizer.calls == []

    def test_a_model_that_names_nothing_is_not_counted(self, said):
        CrossEncoderReranker(SharedWords())(self.question, hits_of(self.too_long))
        assert said() == []

    def test_the_scores_come_when_counting_fails(self, said):
        model = self.model(max_seq_length=10)
        model.tokenizer = "no tokenizer"
        assert CrossEncoderReranker(model)("a", hits_of(self.fits)) == [1.0]
        ((level, text),) = said()
        assert level == "INFO"
        assert text.startswith("CrossEncoderReranker: the tokens of model")
        assert "pairs that it reads only in part are not reported" in text


# ------------------------------------------------------- arguments, import


class TestArguments:
    @pytest.mark.parametrize("model", [None, 3, object(), SharedWords, b"name"])
    def test_a_model_is_a_name_or_has_predict(self, model):
        with pytest.raises(TypeError, match="name of a model"):
            CrossEncoderReranker(model)

    def test_there_is_no_default_model(self):
        with pytest.raises(TypeError):
            CrossEncoderReranker()

    @pytest.mark.parametrize(
        ("kwargs", "error", "message"),
        [
            ({"model": " "}, ValueError, "empty name"),
            ({"revision": ""}, ValueError, "revision is empty"),
            ({"revision": 3}, TypeError, "revision must be a str"),
            ({"device": ""}, ValueError, "device is empty"),
            ({"device": 0}, TypeError, "device must be a str"),
            ({"batch_size": 0}, ValueError, "batch_size"),
            ({"batch_size": True}, TypeError, "batch_size"),
            ({"max_length": 0}, ValueError, "max_length"),
            ({"max_length": 1.5}, TypeError, "max_length"),
            ({"max_seconds": 0}, ValueError, "max_seconds"),
            ({"max_seconds": float("inf")}, ValueError, "max_seconds"),
            ({"max_seconds": "1"}, TypeError, "max_seconds"),
        ],
    )
    def test_a_wrong_argument_is_named(self, kwargs, error, message):
        with pytest.raises(error, match=message):
            CrossEncoderReranker(**{"model": "some/model", **kwargs})

    @pytest.mark.parametrize(
        "kwargs", [{"revision": "abc"}, {"max_length": 5}, {"device": "cpu"}]
    )
    def test_what_only_a_named_model_takes_is_refused(self, kwargs):
        with pytest.raises(ValueError, match=f"{next(iter(kwargs))} can only be set"):
            CrossEncoderReranker(SharedWords(), **kwargs)

    def test_repr(self):
        assert repr(CrossEncoderReranker(SharedWords())) == (
            "CrossEncoderReranker(SharedWords)"
        )
        full = CrossEncoderReranker(
            "some/model",
            revision="abc",
            batch_size=8,
            max_length=256,
            device="cpu",
            max_seconds=2,
        )
        assert repr(full) == (
            "CrossEncoderReranker('some/model', revision='abc', max_length=256,"
            " device='cpu', batch_size=8, max_seconds=2.0)"
        )
        assert CrossEncoderReranker.__name__ == "CrossEncoderReranker"


def test_the_import_loads_no_model_library(tmp_path):
    """A new process: this one may have loaded them for another test.

    Empty modules with their names are found first, so that the test says the
    same where the libraries are not installed.
    """
    heavy = ("sentence_transformers", "torch", "transformers")
    for name in heavy:
        (tmp_path / f"{name}.py").write_text("", encoding="utf-8")
    package = CrossEncoderReranker.__module__.rpartition(".")[0]
    code = f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})
        import {package} as corpus
        corpus.CrossEncoderReranker("some/model")
        print(sorted(set({heavy!r}) & set(sys.modules)))
    """
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
