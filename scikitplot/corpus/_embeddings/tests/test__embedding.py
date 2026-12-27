# corpus/_embeddings/tests/test__embedding.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for scikitplot.corpus._embeddings._embedding.

Covers
------
- Module constants: DEFAULT_MODEL, DEFAULT_CACHE_DIR, _FLOAT_DTYPES
- _make_cache_key: determinism, uniqueness per parameter, hex format
- _cache_path: path construction and extension
- _save_to_cache: file creation, atomic write, parent dir creation, error cleanup
- _load_from_cache: hit/miss/corrupt/wrong-shape/wrong-ndim/wrong-dtype
- _make_sentence_transformers_fn: ImportError guard, lazy load, model reuse
- _make_openai_fn: ImportError guard, batching logic, result shape
- EmbeddingEngine.__post_init__: all validation branches (backend, batch_size, dtype)
- EmbeddingEngine.embed: empty raises, shape/dtype validation, custom fn, logging
- EmbeddingEngine.embed_with_cache: hit, miss, disabled, stat failure, write failure
- EmbeddingEngine.embed_documents: empty, populates embedding, normalized_text fallback
- EmbeddingEngine._get_embed_fn: lazy init, thread-safe caching, all backend branches
- EmbeddingEngine.__repr__: content and format
- EmbeddingEngine.VALID_BACKENDS: membership
- Import-skip guards for sentence_transformers and openai heavy deps
"""

from __future__ import annotations

import gc
import pathlib
import sys
import tempfile
import threading
import time
import types
import logging
import weakref
from typing import Any
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from .. import _embedding
from .._embedding import (
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL,
    EmbeddingEngine,
    _FLOAT_DTYPES,
    _cache_path,
    _load_from_cache,
    _make_cache_key,
    _make_openai_fn,
    _make_sentence_transformers_fn,
    _save_to_cache,
)

logger = _embedding.logger  # logging.getLogger(_embedding.__name__)


# ---------------------------------------------------------------------------
# Minimal CorpusDocument stub (avoids importing the full schema)
# ---------------------------------------------------------------------------


class _Doc:
    """Minimal CorpusDocument stub for embedding tests."""

    def __init__(
        self,
        text: str = "Sample text.",
        normalized_text: str | None = None,
        embedding: Any = None,
    ) -> None:
        self.text = text
        self.normalized_text = normalized_text
        self.embedding = embedding

    def replace(self, **kwargs: Any) -> "_Doc":
        d = _Doc(self.text, self.normalized_text, self.embedding)
        for k, v in kwargs.items():
            setattr(d, k, v)
        return d


def _make_custom_engine(dim: int = 32, **kwargs: Any) -> EmbeddingEngine:
    """Return an EmbeddingEngine backed by a zero-vector custom_fn.

    The provider carries a stable identity (``zeros/<dim>``): it is a truthful
    one -- the function returns zeros of a fixed width -- and only an
    identified custom provider is disk-cached. Pass ``custom_fn_id=None`` for
    an unidentified one.
    """
    def _fn(texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), dim), dtype=np.float32)

    kwargs.setdefault("custom_fn_id", f"zeros/{dim}")
    return EmbeddingEngine(backend="custom", custom_fn=_fn, **kwargs)


# ===========================================================================
# Module constants
# ===========================================================================


class TestConstants:
    def test_default_model_is_string(self) -> None:
        assert isinstance(DEFAULT_MODEL, str)
        assert len(DEFAULT_MODEL) > 0

    def test_default_cache_dir_is_path(self) -> None:
        assert isinstance(DEFAULT_CACHE_DIR, pathlib.Path)

    def test_default_cache_dir_under_home(self) -> None:
        assert "scikitplot" in str(DEFAULT_CACHE_DIR)

    def test_float_dtypes_contains_float32(self) -> None:
        arr = np.zeros(1, dtype=np.float32)
        assert arr.dtype in _FLOAT_DTYPES

    def test_float_dtypes_contains_float64(self) -> None:
        arr = np.zeros(1, dtype=np.float64)
        assert arr.dtype in _FLOAT_DTYPES

    def test_float_dtypes_contains_float16(self) -> None:
        arr = np.zeros(1, dtype=np.float16)
        assert arr.dtype in _FLOAT_DTYPES

    def test_float_dtypes_excludes_int32(self) -> None:
        arr = np.zeros(1, dtype=np.int32)
        assert arr.dtype not in _FLOAT_DTYPES

    def test_float_dtypes_is_tuple(self) -> None:
        assert isinstance(_FLOAT_DTYPES, tuple)
        assert len(_FLOAT_DTYPES) == 3  # noqa: PLR2004


# ===========================================================================
# _make_cache_key
# ===========================================================================


class TestMakeCacheKey:
    def _k(self, **kw):
        return _make_cache_key(
            kw.get("model", "model"),
            kw.get("texts", ["hello world"]),
            normalize=kw.get("normalize", True),
            dtype=kw.get("dtype", "float32"),
            backend=kw.get("backend", ""),
            model_revision=kw.get("rev", ""),
        )

    def test_returns_the_full_sha256_hex_digest(self) -> None:
        # The package rule for durable identities is the full digest; the key
        # used to be truncated to 32 hex characters.
        key = self._k()
        assert len(key) == 64  # noqa: PLR2004
        assert all(c in "0123456789abcdef" for c in key)

    def test_provider_identity_changes_key(self) -> None:
        # Two custom providers used to share one key and so one cache entry.
        a = _make_cache_key("m", ["t"], normalize=True, dtype="float32", provider_id="a/1")
        b = _make_cache_key("m", ["t"], normalize=True, dtype="float32", provider_id="b/1")
        assert a != b

    def test_deterministic_same_inputs(self) -> None:
        assert self._k() == self._k()

    def test_different_text_different_key(self) -> None:
        # CORPUS-CACHE-001: the actual content must drive the key, not a
        # path/mtime/count proxy.
        assert self._k(texts=["alpha"]) != self._k(texts=["beta"])

    def test_different_model_different_key(self) -> None:
        assert self._k(model="model-a") != self._k(model="model-b")

    def test_different_revision_different_key(self) -> None:
        assert self._k(rev="r1") != self._k(rev="r2")

    def test_different_backend_different_key(self) -> None:
        assert self._k(backend="sentence_transformers") != self._k(backend="openai")

    def test_normalize_flag_changes_key(self) -> None:
        assert self._k(normalize=True) != self._k(normalize=False)

    def test_dtype_changes_key(self) -> None:
        assert self._k(dtype="float32") != self._k(dtype="float64")

    def test_count_changes_key(self) -> None:
        assert self._k(texts=["a"]) != self._k(texts=["a", "b"])

    def test_order_changes_key(self) -> None:
        assert self._k(texts=["a", "b"]) != self._k(texts=["b", "a"])

    def test_no_field_boundary_collision(self) -> None:
        # Length-prefixing prevents ["ab","c"] colliding with ["a","bc"].
        assert self._k(texts=["ab", "c"]) != self._k(texts=["a", "bc"])

    def test_content_addressed_is_path_independent(self) -> None:
        # No path input at all; identical texts -> identical key.
        assert self._k(texts=["x", "y"]) == self._k(texts=["x", "y"])

    def test_empty_texts_ok(self) -> None:
        key = self._k(texts=[])
        assert isinstance(key, str) and len(key) == 64  # noqa: PLR2004

    def test_unicode_texts_ok(self) -> None:
        key = self._k(texts=["café ☕", "naïve"])
        assert isinstance(key, str) and len(key) == 64  # noqa: PLR2004


# ===========================================================================
# _cache_path
# ===========================================================================


class TestCachePath:
    def test_returns_path(self) -> None:
        p = _cache_path(pathlib.Path("/cache"), "abc123xyz456789012345678")
        assert isinstance(p, pathlib.Path)

    def test_extension_is_npy(self) -> None:
        p = _cache_path(pathlib.Path("/cache"), "abc123xyz456789012345678")
        assert p.suffix == ".npy"

    def test_filename_matches_key(self) -> None:
        key = "abc123xyz456789012345678"
        p = _cache_path(pathlib.Path("/cache"), key)
        assert p.name == f"{key}.npy"

    def test_parent_is_cache_dir(self) -> None:
        cache_dir = pathlib.Path("/my/cache/dir")
        p = _cache_path(cache_dir, "key12345678901234567890x")
        assert p.parent == cache_dir


# ===========================================================================
# _save_to_cache
# ===========================================================================


class TestSaveToCache:
    def test_creates_file(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones((3, 64), dtype=np.float32)
        path = tmp_path / "embeddings.npy"
        _save_to_cache(arr, path)
        assert path.exists()

    def test_saves_correct_data(self, tmp_path: pathlib.Path) -> None:
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        path = tmp_path / "test.npy"
        _save_to_cache(arr, path)
        loaded = np.load(str(path), allow_pickle=False)
        np.testing.assert_array_equal(loaded, arr)

    def test_creates_nested_parent_dirs(self, tmp_path: pathlib.Path) -> None:
        arr = np.zeros((2, 4), dtype=np.float32)
        path = tmp_path / "a" / "b" / "c" / "test.npy"
        _save_to_cache(arr, path)
        assert path.exists()

    def test_no_temp_file_left_after_success(self, tmp_path: pathlib.Path) -> None:
        arr = np.zeros((2, 4), dtype=np.float32)
        path = tmp_path / "test.npy"
        _save_to_cache(arr, path)
        # Unique temp names (mkstemp) -> assert none of the staging files remain.
        assert list(tmp_path.glob("*.tmp.npy")) == []
        assert path.exists()

    def test_overwrites_existing_file(self, tmp_path: pathlib.Path) -> None:
        path = tmp_path / "test.npy"
        old = np.ones((2, 3), dtype=np.float32)
        _save_to_cache(old, path)
        new = np.zeros((2, 3), dtype=np.float32) + 99
        _save_to_cache(new, path)
        loaded = np.load(str(path), allow_pickle=False)
        np.testing.assert_array_equal(loaded, new)

    def test_float32_preserved(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones((4, 8), dtype=np.float32)
        path = tmp_path / "test.npy"
        _save_to_cache(arr, path)
        loaded = np.load(str(path), allow_pickle=False)
        assert loaded.dtype == np.float32


# ===========================================================================
# _load_from_cache
# ===========================================================================


class TestLoadFromCache:
    def test_returns_none_missing_file(self, tmp_path: pathlib.Path) -> None:
        path = tmp_path / "not_existing.npy"
        result = _load_from_cache(path, 5)
        assert result is None

    def test_returns_none_empty_file(self, tmp_path: pathlib.Path) -> None:
        path = tmp_path / "empty.npy"
        path.write_bytes(b"")
        result = _load_from_cache(path, 1)
        assert result is None

    def test_returns_none_corrupt_file(self, tmp_path: pathlib.Path) -> None:
        path = tmp_path / "corrupt.npy"
        path.write_bytes(b"this is not valid numpy data !!!")
        result = _load_from_cache(path, 1)
        assert result is None

    def test_returns_none_wrong_n_rows(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones((3, 64), dtype=np.float32)
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 5)  # expected 5, got 3
        assert result is None

    def test_returns_none_wrong_ndim(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones(64, dtype=np.float32)  # 1-D, not 2-D
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 64)
        assert result is None

    def test_returns_none_non_float_dtype(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones((3, 64), dtype=np.int32)  # int32 not in _FLOAT_DTYPES
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 3)
        assert result is None

    def test_loads_valid_float32(self, tmp_path: pathlib.Path) -> None:
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 3)
        assert result is not None
        np.testing.assert_array_equal(result, arr)

    def test_loads_float64_without_losing_precision(self, tmp_path: pathlib.Path) -> None:
        # The key includes the dtype, so the stored dtype is the requested one.
        # Load used to force float32: a float64 hit came back rounded.
        arr = np.full((3, 4), 1.0 + 1e-12, dtype=np.float64)
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 3)
        assert result is not None
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, arr)

    def test_loads_float16_in_its_stored_dtype(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones((2, 8), dtype=np.float16)
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 2)
        assert result is not None
        assert result.dtype == np.float16

    def test_shape_preserved_after_load(self, tmp_path: pathlib.Path) -> None:
        arr = np.zeros((5, 128), dtype=np.float32)
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 5)
        assert result is not None
        assert result.shape == (5, 128)

    def test_returns_none_row_count_zero(self, tmp_path: pathlib.Path) -> None:
        arr = np.ones((4, 32), dtype=np.float32)
        path = tmp_path / "test.npy"
        np.save(str(path), arr, allow_pickle=False)
        result = _load_from_cache(path, 0)  # expected 0 rows, got 4
        assert result is None


# ===========================================================================
# _make_sentence_transformers_fn
# ===========================================================================


class TestMakeSentenceTransformersFn:
    def test_raises_import_error_when_not_installed(self) -> None:
        fn = _make_sentence_transformers_fn("model", 32, True, False, None)
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            with pytest.raises(ImportError, match="sentence_transformers"):
                fn(["hello"])

    def test_calls_encode_with_texts(self) -> None:
        mock_st_mod = MagicMock()
        mock_model = MagicMock()
        mock_model.encode.return_value = np.zeros((2, 128), dtype=np.float32)
        mock_st_mod.SentenceTransformer.return_value = mock_model

        fn = _make_sentence_transformers_fn("test-model", 32, True, False, None)
        with patch.dict("sys.modules", {"sentence_transformers": mock_st_mod}):
            result = fn(["text1", "text2"])

        mock_model.encode.assert_called_once()
        assert result.shape == (2, 128)

    def test_model_loaded_only_once(self) -> None:
        """Model must be initialised lazily and reused on subsequent calls."""
        mock_st_mod = MagicMock()
        mock_model = MagicMock()
        mock_model.encode.return_value = np.zeros((1, 64), dtype=np.float32)
        mock_st_mod.SentenceTransformer.return_value = mock_model

        fn = _make_sentence_transformers_fn("model-x", 8, False, False, None)
        with patch.dict("sys.modules", {"sentence_transformers": mock_st_mod}):
            fn(["a"])
            fn(["b"])
            fn(["c"])

        # SentenceTransformer() called once even after three fn calls
        assert mock_st_mod.SentenceTransformer.call_count == 1

    def test_result_is_float32(self) -> None:
        mock_st_mod = MagicMock()
        mock_model = MagicMock()
        mock_model.encode.return_value = np.ones((3, 16), dtype=np.float64)
        mock_st_mod.SentenceTransformer.return_value = mock_model

        fn = _make_sentence_transformers_fn("m", 32, False, False, None)
        with patch.dict("sys.modules", {"sentence_transformers": mock_st_mod}):
            result = fn(["a", "b", "c"])

        assert result.dtype == np.float32

    def test_device_kwarg_forwarded(self) -> None:
        mock_st_mod = MagicMock()
        mock_model = MagicMock()
        mock_model.encode.return_value = np.zeros((1, 8), dtype=np.float32)
        mock_st_mod.SentenceTransformer.return_value = mock_model

        fn = _make_sentence_transformers_fn("m", 32, False, False, "cpu")
        with patch.dict("sys.modules", {"sentence_transformers": mock_st_mod}):
            fn(["text"])

        mock_st_mod.SentenceTransformer.assert_called_once_with("m", device="cpu")

    def test_no_device_kwarg_when_none(self) -> None:
        mock_st_mod = MagicMock()
        mock_model = MagicMock()
        mock_model.encode.return_value = np.zeros((1, 8), dtype=np.float32)
        mock_st_mod.SentenceTransformer.return_value = mock_model

        fn = _make_sentence_transformers_fn("m", 32, False, False, None)
        with patch.dict("sys.modules", {"sentence_transformers": mock_st_mod}):
            fn(["text"])

        # device kwarg must NOT be present when device=None
        _call_kwargs = mock_st_mod.SentenceTransformer.call_args[1]
        assert "device" not in _call_kwargs


# ===========================================================================
# Texts that a model reads only in part
# ===========================================================================


class _WordTokenizer:
    """One token for each word, and two that frame the text."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.slices: list[list[str]] = []
        self.copies: list[_WordTokenizer] = []

    def __deepcopy__(self, memo: dict) -> _WordTokenizer:
        self.copies.append(_WordTokenizer())
        return self.copies[-1]

    def __call__(self, texts: list[str], **kwargs: Any) -> dict:
        self.calls.append(kwargs)
        self.slices.append(list(texts))
        return {"input_ids": [[0, *text.split(), 0] for text in texts]}

    @property
    def sizes(self) -> list[int]:
        """How many texts came in each call."""
        return [len(texts) for texts in self.slices]


class _ShortModel:
    """A sentence-transformers model that reads 8 tokens."""

    def __init__(self, limit: Any = 8, tokenizer: Any = None) -> None:
        if limit != "missing":
            self.max_seq_length = limit
        self.tokenizer = _WordTokenizer() if tokenizer is None else tokenizer

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        read = [text.split()[:6] for text in texts]
        return np.array([[len(words), 1.0] for words in read], dtype=np.float32)


class TestTextsReadOnlyInPart:
    """The engine says when a model does not see the end of a text."""

    fits = "one two three four five six"
    too_long = fits + " seven"

    @pytest.fixture
    def make(self, monkeypatch: pytest.MonkeyPatch):
        """Return a maker of engines that load the given model."""

        def make(model: Any, name: str = "short-model") -> EmbeddingEngine:
            module = types.ModuleType("sentence_transformers")
            module.SentenceTransformer = lambda *args, **kwargs: model
            monkeypatch.setitem(sys.modules, "sentence_transformers", module)
            return EmbeddingEngine(model_name=name, enable_cache=False)

        return make

    @pytest.fixture
    def said(self, captured_logger, caplog: pytest.LogCaptureFixture):
        """Return the messages of the engine, as ``(level, text)``."""
        with captured_logger(logging.DEBUG, logger):
            yield lambda: [
                (record.levelname, record.getMessage())
                for record in caplog.records
                if "tokens" in record.getMessage()
            ]

    def test_one_warning_with_the_numbers(self, make, said) -> None:
        make(_ShortModel()).embed(["short", self.too_long + " eight", self.too_long])
        ((level, text),) = said()
        assert level == "WARNING"
        assert "2 of 3 texts are longer than the 8 tokens" in text
        assert "'short-model'" in text
        assert "the longest has 10" in text

    def test_a_text_of_exactly_the_limit_is_read_whole(self, make, said) -> None:
        engine = make(_ShortModel())
        engine.embed([self.fits])
        assert said() == []
        engine.embed([self.too_long])
        assert len(said()) == 1

    def test_it_is_said_once_for_each_engine(self, make, said) -> None:
        model = _ShortModel()
        engine = make(model)
        for _ in range(3):
            engine.embed([self.too_long])
        assert len(said()) == 1
        (counter,) = model.tokenizer.copies
        assert len(counter.calls) == 1
        make(_ShortModel()).embed([self.too_long])
        assert len(said()) == 2

    def test_the_message_says_that_its_numbers_are_of_one_call(
        self, make, said
    ) -> None:
        # A pipeline sends each file in a call of its own.
        engine = make(_ShortModel())
        for long_texts in (1, 5, 9):
            engine.embed(["short"] + [self.too_long] * long_texts)
        ((_, text),) = said()
        assert "1 of 2 texts" in text
        assert "counts only the texts of this call" in text

    def test_many_texts_are_counted_in_slices(self, make, said) -> None:
        # The tokens of all texts at once need far more memory than the texts.
        size = _embedding._COUNTED_AT_ONCE
        model = _ShortModel()
        engine = make(model)
        engine.embed([self.fits] * (2 * size + 1))
        (counter,) = model.tokenizer.copies
        assert counter.sizes == [size, size, 1]
        engine.embed([self.too_long + " eight"] + [self.fits] * size + [self.too_long])
        assert model.tokenizer.copies == [counter]
        assert counter.sizes[3:] == [size, 2]
        ((_, text),) = said()
        assert f"2 of {size + 2} texts" in text
        assert "the longest has 10" in text

    def test_long_texts_are_counted_in_smaller_slices(self, make, said) -> None:
        # 1,000 whole documents in one slice needed 2 GB. Even 1,000,000
        # characters can need 500 MB, when each of them is four tokens.
        limit = _embedding._CHARACTERS_AT_ONCE
        assert limit < 1_000_000
        half = limit // 2
        lengths = [limit + 1, 10, half, half - 10, limit + 2, 5, limit, 7, half]
        lengths.append(half + 1)
        texts = [f"{i} ".ljust(length, "x") for i, length in enumerate(lengths)]
        texts.append(self.too_long)
        model = _ShortModel()
        make(model).embed(texts)
        (counter,) = model.tokenizer.copies
        assert [text for part in counter.slices for text in part] == texts
        for part in counter.slices:
            assert len(part) == 1 or sum(map(len, part)) <= limit
        assert counter.sizes == [1, 3, 1, 1, 1, 2, 2]
        ((_, text),) = said()
        assert "1 of 11 texts" in text

    @pytest.mark.parametrize("fails", [False, True])
    def test_the_copy_is_let_go_when_nothing_is_counted_any_more(
        self, make, said, monkeypatch: pytest.MonkeyPatch, fails: bool
    ) -> None:
        # A copy of a tokenizer with 250,000 entries weighs some 270 MB.
        if fails:
            monkeypatch.setattr(_WordTokenizer, "__call__", lambda *a, **kw: {})
        model = _ShortModel()
        engine = make(model)
        engine.embed([self.too_long])
        copy = weakref.ref(model.tokenizer.copies.pop())
        gc.collect()
        assert len(said()) == 1
        assert copy() is None

    def test_threads_say_it_once(
        self, make, said, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        count = _WordTokenizer.__call__

        def slow_count(*args: Any, **kwargs: Any) -> dict:
            time.sleep(0.1)  # so that the other threads arrive meanwhile
            return count(*args, **kwargs)

        monkeypatch.setattr(_WordTokenizer, "__call__", slow_count)
        engine = make(_ShortModel())
        engine.embed([self.fits])
        start = threading.Barrier(8)

        def work() -> None:
            start.wait()
            engine.embed([self.too_long])

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(said()) == 1

    def test_a_silent_logger_does_not_use_the_warning_up(
        self, make, captured_logger, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = _ShortModel()
        engine = make(model)
        with captured_logger(logging.ERROR, logger):
            engine.embed([self.too_long])
        assert model.tokenizer.copies == []
        with captured_logger(logging.WARNING, logger):
            engine.embed([self.too_long])
        assert [record.levelname for record in caplog.records] == ["WARNING"]

    @pytest.mark.parametrize(
        ("text", "search_text", "messages"),
        [("short", too_long, 1), (too_long, "short", 0), (too_long, None, 1)],
    )
    def test_the_text_that_is_sent_is_counted(
        self, make, said, text: str, search_text: str | None, messages: int
    ) -> None:
        make(_ShortModel()).embed_documents([_Doc(text, normalized_text=search_text)])
        assert len(said()) == messages

    def test_the_tokenizer_of_the_model_is_left_alone(self, make) -> None:
        # Its setting "cut or do not cut" is shared by all threads.
        model = _ShortModel()
        make(model).embed([self.too_long])
        assert model.tokenizer.calls == []
        (counter,) = model.tokenizer.copies
        assert counter.calls == [
            {"truncation": False, "padding": False, "verbose": False}
        ]

    # transformers writes "no limit" as int(1e30).
    @pytest.mark.parametrize("limit", ["missing", None, float("inf"), int(1e30)])
    def test_no_known_limit_no_warning(self, make, said, limit: Any) -> None:
        model = _ShortModel(limit)
        assert make(model).embed([self.too_long]).shape == (1, 2)
        assert said() == []
        assert model.tokenizer.copies == []

    def test_only_a_number_above_ten_to_the_twentieth_is_no_limit(self, make) -> None:
        # As in transformers: ``model_max_length > LARGE_INTEGER``.
        for limit, copies in ((10**20, 1), (10**20 + 1, 0)):
            model = _ShortModel(limit)
            make(model).embed([self.too_long])
            assert len(model.tokenizer.copies) == copies

    @pytest.mark.parametrize("tokenizer", ["no tokenizer", lambda texts, **kw: {}])
    def test_the_vectors_come_when_counting_fails(
        self, make, said, tokenizer: Any
    ) -> None:
        engine = make(_ShortModel(tokenizer=tokenizer))
        for _ in range(2):
            assert engine.embed([self.too_long]).shape == (1, 2)
        ((level, text),) = said()
        assert level == "INFO"
        assert "'short-model' cannot be counted" in text

    def test_the_vectors_are_those_of_the_model(self, make) -> None:
        texts = ["short", self.fits, self.too_long]
        np.testing.assert_array_equal(
            make(_ShortModel()).embed(texts), _ShortModel().encode(texts)
        )

    def test_a_custom_provider_is_not_counted(self, said) -> None:
        _make_custom_engine().embed([self.too_long * 100])
        assert said() == []


# ===========================================================================
# _make_openai_fn
# ===========================================================================


class TestMakeOpenAiFn:
    def _mock_openai(self, n: int, dim: int) -> MagicMock:
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client
        items = [MagicMock(embedding=[float(j) for j in range(dim)]) for _ in range(n)]
        mock_client.embeddings.create.return_value.data = items
        return mock_openai

    def test_raises_import_error_when_not_installed(self) -> None:
        fn = _make_openai_fn("text-embedding-3-small", 10)
        with patch.dict("sys.modules", {"openai": None}):
            with pytest.raises(ImportError, match="openai"):
                fn(["hello"])

    def test_returns_correct_shape(self) -> None:
        mock_openai = self._mock_openai(n=3, dim=8)
        fn = _make_openai_fn("text-embedding-3-small", 100)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            result = fn(["a", "b", "c"])
        assert result.shape == (3, 8)

    def test_result_is_float32(self) -> None:
        mock_openai = self._mock_openai(n=2, dim=4)
        fn = _make_openai_fn("text-embedding-3-small", 100)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            result = fn(["x", "y"])
        assert result.dtype == np.float32

    def test_batching_multiple_api_calls(self) -> None:
        """batch_size=2 with 5 texts → ceil(5/2)=3 API calls."""
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_openai.OpenAI.return_value = mock_client

        def _create(input, model):  # noqa: A002
            items = [MagicMock(embedding=[1.0]) for _ in input]
            resp = MagicMock()
            resp.data = items
            return resp

        mock_client.embeddings.create.side_effect = _create

        fn = _make_openai_fn("text-embedding-3-small", batch_size=2)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            result = fn(["a", "b", "c", "d", "e"])

        assert mock_client.embeddings.create.call_count == 3  # noqa: PLR2004
        assert result.shape == (5, 1)

    def test_single_text_single_api_call(self) -> None:
        mock_openai = self._mock_openai(n=1, dim=4)
        fn = _make_openai_fn("text-embedding-3-small", 10)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            result = fn(["only one text"])
        assert result.shape == (1, 4)


# ===========================================================================
# EmbeddingEngine — construction & validation
# ===========================================================================


class TestEmbeddingEngineValidation:
    def test_defaults(self) -> None:
        e = _make_custom_engine()
        assert e.backend == "custom"
        assert e.batch_size == 64  # noqa: PLR2004
        assert e.normalize is True
        assert e.enable_cache is True

    def test_default_model_name(self) -> None:
        e = _make_custom_engine()
        assert e.model_name == DEFAULT_MODEL

    def test_invalid_backend_raises(self) -> None:
        with pytest.raises(ValueError, match="backend"):
            EmbeddingEngine(backend="unknown_backend")

    def test_custom_backend_requires_custom_fn(self) -> None:
        with pytest.raises(ValueError, match="custom_fn"):
            EmbeddingEngine(backend="custom", custom_fn=None)

    def test_batch_size_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            _make_custom_engine(batch_size=0)

    def test_batch_size_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            _make_custom_engine(batch_size=-1)

    def test_invalid_dtype_raises(self) -> None:
        with pytest.raises(ValueError, match="dtype"):
            _make_custom_engine(dtype=np.int32)

    def test_float32_dtype_accepted(self) -> None:
        e = _make_custom_engine(dtype=np.float32)
        assert e.dtype == np.float32

    def test_float64_dtype_accepted(self) -> None:
        e = _make_custom_engine(dtype=np.float64)
        assert e.dtype == np.float64

    def test_float16_dtype_accepted(self) -> None:
        e = _make_custom_engine(dtype=np.float16)
        assert e.dtype == np.float16

    def test_cache_dir_defaults_when_none(self) -> None:
        e = _make_custom_engine()
        assert e.cache_dir is not None
        assert isinstance(e.cache_dir, pathlib.Path)

    def test_custom_cache_dir_preserved(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(cache_dir=tmp_path)
        assert e.cache_dir == tmp_path

    def test_valid_backends_class_var(self) -> None:
        assert "sentence_transformers" in EmbeddingEngine.VALID_BACKENDS
        assert "openai" in EmbeddingEngine.VALID_BACKENDS
        assert "custom" in EmbeddingEngine.VALID_BACKENDS

    def test_sentence_transformers_backend_accepted(self) -> None:
        # Must not raise during construction (only raises at call-time if lib absent)
        e = EmbeddingEngine(backend="sentence_transformers")
        assert e.backend == "sentence_transformers"

    def test_openai_backend_accepted(self) -> None:
        e = EmbeddingEngine(backend="openai")
        assert e.backend == "openai"


# ===========================================================================
# EmbeddingEngine.embed
# ===========================================================================


class TestEmbeddingEngineEmbed:
    def test_empty_texts_raises(self) -> None:
        e = _make_custom_engine()
        with pytest.raises(ValueError, match="non-empty"):
            e.embed([])

    def test_custom_fn_returns_correct_shape(self) -> None:
        e = _make_custom_engine(dim=128)
        result = e.embed(["hello", "world", "test"])
        assert result.shape == (3, 128)

    def test_output_dtype_matches_config(self) -> None:
        e = _make_custom_engine(dim=16, dtype=np.float32)
        result = e.embed(["text"])
        assert result.dtype == np.float32

    def test_output_cast_to_float64_when_configured(self) -> None:
        e = _make_custom_engine(dim=8, dtype=np.float64)
        result = e.embed(["text"])
        assert result.dtype == np.float64

    def test_raises_when_backend_returns_wrong_ndim(self) -> None:
        def _bad_fn(texts: list[str]) -> np.ndarray:
            return np.zeros(len(texts), dtype=np.float32)  # 1-D, not 2-D

        e = EmbeddingEngine(backend="custom", custom_fn=_bad_fn)
        with pytest.raises(TypeError, match="2-D"):
            e.embed(["hello"])

    def test_raises_when_backend_returns_wrong_row_count(self) -> None:
        def _bad_fn(texts: list[str]) -> np.ndarray:
            return np.zeros((len(texts) + 1, 8), dtype=np.float32)  # extra row

        e = EmbeddingEngine(backend="custom", custom_fn=_bad_fn)
        with pytest.raises(ValueError, match="vectors"):
            e.embed(["hello"])

    def test_single_text(self) -> None:
        e = _make_custom_engine(dim=4)
        result = e.embed(["single sentence."])
        assert result.shape == (1, 4)

    def test_many_texts(self) -> None:
        e = _make_custom_engine(dim=64)
        texts = [f"sentence {i}" for i in range(100)]
        result = e.embed(texts)
        assert result.shape == (100, 64)

    def test_returns_ndarray(self) -> None:
        e = _make_custom_engine()
        result = e.embed(["test"])
        assert isinstance(result, np.ndarray)

    def test_sentence_transformers_backend_via_injected_fn(self) -> None:
        """Test EmbeddingEngine.embed flow using directly injected embed fn."""
        expected = np.arange(6, dtype=np.float32).reshape(2, 3)
        e = EmbeddingEngine(backend="sentence_transformers")
        object.__setattr__(e, "_embed_fn", lambda texts: expected)
        result = e.embed(["a", "b"])
        np.testing.assert_array_equal(result, expected)

    def test_openai_backend_via_injected_fn(self) -> None:
        expected = np.ones((1, 16), dtype=np.float32)
        e = EmbeddingEngine(backend="openai", normalize=False)
        object.__setattr__(e, "_embed_fn", lambda texts: expected)
        result = e.embed(["openai text"])
        np.testing.assert_array_equal(result, expected)

    def test_openai_backend_is_normalised_when_asked(self) -> None:
        e = EmbeddingEngine(backend="openai")  # normalize=True by default
        object.__setattr__(e, "_embed_fn", lambda texts: np.ones((1, 16), dtype=np.float32))
        np.testing.assert_allclose(np.linalg.norm(e.embed(["t"]), axis=1), [1.0], rtol=1e-6)


# ===========================================================================
# EmbeddingEngine.embed_with_cache
# ===========================================================================


class TestEmbeddingEngineEmbedWithCache:
    def test_empty_texts_raises(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("dummy", encoding="utf-8")
        with pytest.raises(ValueError, match="non-empty"):
            e.embed_with_cache([], src)

    def test_disabled_cache_always_recomputes(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(cache_dir=tmp_path, enable_cache=False)
        src = tmp_path / "src.txt"
        src.write_text("content", encoding="utf-8")
        r1, flag1 = e.embed_with_cache(["a"], src)
        r2, flag2 = e.embed_with_cache(["a"], src)
        assert flag1 is False
        assert flag2 is False

    def test_cache_miss_returns_false_flag(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("hello", encoding="utf-8")
        _, flag = e.embed_with_cache(["text"], src)
        assert flag is False

    def test_cache_hit_returns_true_flag(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(dim=8, cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("hello", encoding="utf-8")
        e.embed_with_cache(["text"], src)  # miss — writes cache
        _, flag = e.embed_with_cache(["text"], src)  # hit
        assert flag is True

    def test_cache_file_created_on_miss(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(dim=16, cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("hello", encoding="utf-8")
        e.embed_with_cache(["text1", "text2"], src)
        npy_files = list(tmp_path.glob("*.npy"))
        assert len(npy_files) == 1

    def test_cached_values_match_computed(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(dim=4, cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("hello", encoding="utf-8")
        r1, _ = e.embed_with_cache(["one", "two"], src)
        r2, _ = e.embed_with_cache(["one", "two"], src)
        np.testing.assert_array_equal(r1, r2)

    def test_missing_path_does_not_bypass_cache(self, tmp_path: pathlib.Path) -> None:
        # CORPUS-CACHE-001: content-addressed key -> a missing/unstattable path
        # must NOT disable caching (it used to bypass on stat failure).
        e = _make_custom_engine(cache_dir=tmp_path)
        non_existent = tmp_path / "no_such_file.txt"
        _, miss = e.embed_with_cache(["text"], non_existent)
        _, hit = e.embed_with_cache(["text"], non_existent)
        assert miss is False
        assert hit is True

    def test_changed_text_is_not_a_stale_hit(self, tmp_path: pathlib.Path) -> None:
        # The finding's reproduction: same source path + same count, changed
        # text must MISS (never reuse stale vectors) and get its own entry.
        e = _make_custom_engine(cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("x", encoding="utf-8")
        _, cached1 = e.embed_with_cache(["original"], src)
        _, cached2 = e.embed_with_cache(["changed!"], src)  # same path, same count
        _, cached3 = e.embed_with_cache(["changed!"], src)  # now cached
        assert cached1 is False  # first content -> miss
        assert cached2 is False  # changed content -> MISS (no stale hit)
        assert cached3 is True   # changed content got its own cache entry
        # two distinct contents -> two distinct content-addressed cache files
        assert len(list(tmp_path.glob("*.npy"))) == 2  # noqa: PLR2004

    def test_cache_write_failure_logs_warning(
        self, tmp_path: pathlib.Path, captured_logger, caplog: pytest.LogCaptureFixture
    ) -> None:
        e = _make_custom_engine(cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("data", encoding="utf-8")

        failing_save = patch.object(
            _embedding, "_save_to_cache", autospec=True, side_effect=OSError("disk full")
        )
        with failing_save, captured_logger(logging.WARNING, logger):
            result, flag = e.embed_with_cache(["text"], src)

        assert flag is False
        assert result is not None
        (record,) = caplog.records
        assert "could not write cache" in record.getMessage()
        assert "disk full" in record.getMessage()

    def test_returns_correct_shape_from_cache(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(dim=32, cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("data", encoding="utf-8")
        e.embed_with_cache(["a", "b", "c"], src)
        r2, _ = e.embed_with_cache(["a", "b", "c"], src)
        assert r2.shape == (3, 32)


# ===========================================================================
# EmbeddingEngine.embed_documents
# ===========================================================================


class TestEmbeddingEngineEmbedDocuments:
    def test_empty_returns_empty_list(self) -> None:
        e = _make_custom_engine()
        result = e.embed_documents([])
        assert result == []

    def test_populates_embedding_field(self) -> None:
        e = _make_custom_engine(dim=8)
        docs = [_Doc("Hello world."), _Doc("Second sentence.")]
        out = e.embed_documents(docs)
        assert all(d.embedding is not None for d in out)
        assert all(d.embedding.shape == (8,) for d in out)

    def test_preserves_doc_count(self) -> None:
        e = _make_custom_engine()
        docs = [_Doc(f"text {i}") for i in range(5)]
        out = e.embed_documents(docs)
        assert len(out) == 5  # noqa: PLR2004

    def test_uses_normalized_text_when_available(self) -> None:
        """normalized_text takes priority over text for embedding input."""
        captured: list[list[str]] = []

        def _tracking_fn(texts: list[str]) -> np.ndarray:
            captured.append(list(texts))
            return np.zeros((len(texts), 4), dtype=np.float32)

        e = EmbeddingEngine(backend="custom", custom_fn=_tracking_fn)
        docs = [
            _Doc("raw text", normalized_text="clean text"),
            _Doc("other raw", normalized_text=None),
        ]
        e.embed_documents(docs)
        assert captured[0][0] == "clean text"
        assert captured[0][1] == "other raw"

    def test_falls_back_to_text_when_no_normalized(self) -> None:
        captured: list[list[str]] = []

        def _fn(texts: list[str]) -> np.ndarray:
            captured.append(list(texts))
            return np.zeros((len(texts), 4), dtype=np.float32)

        e = EmbeddingEngine(backend="custom", custom_fn=_fn)
        docs = [_Doc("fallback text", normalized_text=None)]
        e.embed_documents(docs)
        assert captured[0][0] == "fallback text"

    def test_original_docs_not_mutated(self) -> None:
        e = _make_custom_engine(dim=4)
        docs = [_Doc("text")]
        out = e.embed_documents(docs)
        assert docs[0].embedding is None  # original unchanged
        assert out[0].embedding is not None

    def test_with_input_path_uses_cache(self, tmp_path: pathlib.Path) -> None:
        e = _make_custom_engine(dim=4, cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("data", encoding="utf-8")
        docs = [_Doc("hello")]
        out = e.embed_documents(docs, input_path=src)
        assert out[0].embedding is not None
        # A .npy cache file should have been created
        assert len(list(tmp_path.glob("*.npy"))) == 1

    def test_without_input_path_still_caches(self, tmp_path: pathlib.Path) -> None:
        # The key is content-addressed, so a URL or in-memory source (no path)
        # is cached like a file. ``input_path=None`` used to disable the cache
        # on the obsolete assumption that the key held a path and mtime.
        e = _make_custom_engine(dim=4, cache_dir=tmp_path)
        docs = [_Doc("hello")]
        e.embed_documents(docs, input_path=None)
        assert len(list(tmp_path.glob("*.npy"))) == 1

    def test_single_doc(self) -> None:
        e = _make_custom_engine(dim=16)
        out = e.embed_documents([_Doc("only doc")])
        assert len(out) == 1
        assert out[0].embedding.shape == (16,)


# ===========================================================================
# EmbeddingEngine._get_embed_fn
# ===========================================================================


class TestEmbeddingEngineGetEmbedFn:
    def test_custom_fn_returned_directly(self) -> None:
        my_fn = lambda t: np.zeros((len(t), 4), dtype=np.float32)  # noqa: E731
        e = EmbeddingEngine(backend="custom", custom_fn=my_fn)
        fn = e._get_embed_fn()
        assert fn is my_fn

    def test_fn_cached_on_second_call(self) -> None:
        my_fn = lambda t: np.zeros((len(t), 4), dtype=np.float32)  # noqa: E731
        e = EmbeddingEngine(backend="custom", custom_fn=my_fn)
        fn1 = e._get_embed_fn()
        fn2 = e._get_embed_fn()
        assert fn1 is fn2

    def test_sentence_transformers_fn_constructed(self) -> None:
        """_get_embed_fn must build a callable for sentence_transformers backend."""
        e = EmbeddingEngine(backend="sentence_transformers")
        assert e._embed_fn is None  # before call
        # Inject a pre-built fn to skip actual library load
        object.__setattr__(e, "_embed_fn", lambda t: np.zeros((len(t), 8), np.float32))
        fn = e._get_embed_fn()
        assert callable(fn)

    def test_openai_fn_constructed(self) -> None:
        e = EmbeddingEngine(backend="openai")
        object.__setattr__(e, "_embed_fn", lambda t: np.zeros((len(t), 8), np.float32))
        fn = e._get_embed_fn()
        assert callable(fn)

    def test_thread_safety_concurrent_init(self) -> None:
        """Multiple threads must not initialise _embed_fn more than once."""
        call_count = [0]
        original_fn = lambda t: np.zeros((len(t), 4), np.float32)  # noqa: E731

        def _slow_fn(texts: list[str]) -> np.ndarray:
            call_count[0] += 1
            return original_fn(texts)

        e = EmbeddingEngine(backend="custom", custom_fn=_slow_fn)
        # Pre-set to None to simulate the not-yet-initialised state
        object.__setattr__(e, "_embed_fn", None)

        errors: list[Exception] = []
        results: list[Any] = []

        def _worker() -> None:
            try:
                fn = e._get_embed_fn()
                results.append(fn)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert all(r is results[0] for r in results)


# ===========================================================================
# EmbeddingEngine.__repr__
# ===========================================================================


class TestEmbeddingEngineRepr:
    def test_repr_contains_backend(self) -> None:
        e = _make_custom_engine()
        assert "custom" in repr(e)

    def test_repr_contains_model_name(self) -> None:
        e = _make_custom_engine()
        assert DEFAULT_MODEL in repr(e)

    def test_repr_contains_batch_size(self) -> None:
        e = _make_custom_engine(batch_size=16)
        assert "16" in repr(e)

    def test_repr_shows_cache_enabled(self) -> None:
        e = _make_custom_engine(enable_cache=True)
        assert "enabled" in repr(e)

    def test_repr_shows_cache_disabled(self) -> None:
        e = _make_custom_engine(enable_cache=False)
        assert "disabled" in repr(e)

    def test_repr_is_string(self) -> None:
        e = _make_custom_engine()
        assert isinstance(repr(e), str)

    def test_repr_contains_normalize(self) -> None:
        e = _make_custom_engine(normalize=False)
        assert "False" in repr(e)

    def test_repr_sentence_transformers_backend(self) -> None:
        e = EmbeddingEngine(backend="sentence_transformers")
        assert "sentence_transformers" in repr(e)

    def test_repr_openai_backend(self) -> None:
        e = EmbeddingEngine(backend="openai")
        assert "openai" in repr(e)


# ===========================================================================
# Integration: custom fn full round-trip
# ===========================================================================


class TestEmbeddingEngineIntegration:
    def test_custom_fn_end_to_end(self) -> None:
        rng = np.random.default_rng(42)

        def realistic_fn(texts: list[str]) -> np.ndarray:
            return rng.standard_normal((len(texts), 384)).astype(np.float32)

        e = EmbeddingEngine(backend="custom", custom_fn=realistic_fn, normalize=False)
        docs = [_Doc(f"document {i}") for i in range(10)]
        out = e.embed_documents(docs)
        assert all(d.embedding.shape == (384,) for d in out)

    def test_embed_consistent_shape_across_batch_sizes(self) -> None:
        dim = 64

        def _fn(texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), dim), dtype=np.float32)

        for bs in (1, 2, 5, 10, 100):
            e = EmbeddingEngine(backend="custom", custom_fn=_fn, batch_size=bs)
            result = e.embed([f"text {i}" for i in range(7)])
            assert result.shape == (7, dim)

    def test_cache_invalidated_by_model_name_change(
        self, tmp_path: pathlib.Path
    ) -> None:
        def _fn(texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32)

        src = tmp_path / "src.txt"
        src.write_text("hello", encoding="utf-8")

        e1 = EmbeddingEngine(
            backend="custom", custom_fn=_fn,
            model_name="model-a", cache_dir=tmp_path
        )
        e2 = EmbeddingEngine(
            backend="custom", custom_fn=_fn,
            model_name="model-b", cache_dir=tmp_path
        )
        e1.embed_with_cache(["text"], src)
        # model-b has a different cache key → miss, not hit
        _, flag = e2.embed_with_cache(["text"], src)
        assert flag is False  # cache miss for different model

    def test_embed_documents_with_cache_round_trip(
        self, tmp_path: pathlib.Path
    ) -> None:
        dim = 8
        e = _make_custom_engine(dim=dim, cache_dir=tmp_path)
        src = tmp_path / "src.txt"
        src.write_text("data", encoding="utf-8")
        docs = [_Doc(f"doc {i}") for i in range(4)]
        out1 = e.embed_documents(docs, input_path=src)
        out2 = e.embed_documents(docs, input_path=src)
        for d1, d2 in zip(out1, out2):
            np.testing.assert_array_equal(d1.embedding, d2.embedding)


# ===========================================================================
# Provider identity, normalisation, precision and provenance (Run 1)
# ===========================================================================


class TestCustomProviderIdentity:
    """A custom provider is known by ``custom_fn_id``, or not cached at all."""

    @staticmethod
    def _counting(value: float, calls: dict, name: str):
        def fn(texts: list[str]) -> np.ndarray:
            calls[name] = calls.get(name, 0) + 1
            return np.full((len(texts), 2), value, dtype=np.float32)

        return fn

    def test_two_identified_providers_never_share_vectors(self, tmp_path: pathlib.Path) -> None:
        # The reproduction: B used to receive A's cached vector and never run.
        calls: dict = {}
        a = EmbeddingEngine(backend="custom", custom_fn=self._counting(1.0, calls, "a"),
                            custom_fn_id="a/1", cache_dir=tmp_path, normalize=False)
        b = EmbeddingEngine(backend="custom", custom_fn=self._counting(9.0, calls, "b"),
                            custom_fn_id="b/1", cache_dir=tmp_path, normalize=False)
        va, _ = a.embed_with_cache(["hello"])
        vb, hit = b.embed_with_cache(["hello"])
        assert hit is False
        assert calls == {"a": 1, "b": 1}
        np.testing.assert_array_equal(va, [[1.0, 1.0]])
        np.testing.assert_array_equal(vb, [[9.0, 9.0]])

    def test_an_identified_provider_is_served_from_cache(self, tmp_path: pathlib.Path) -> None:
        calls: dict = {}
        e = EmbeddingEngine(backend="custom", custom_fn=self._counting(1.0, calls, "a"),
                            custom_fn_id="a/1", cache_dir=tmp_path)
        e.embed_with_cache(["hello"])
        _, hit = e.embed_with_cache(["hello"])
        assert hit is True
        assert calls == {"a": 1}

    def test_an_unidentified_provider_is_computed_never_cached(
        self, tmp_path: pathlib.Path, captured_logger, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls: dict = {}
        e = EmbeddingEngine(
            backend="custom",
            custom_fn=self._counting(1.0, calls, "a"),
            cache_dir=tmp_path,
        )
        with captured_logger("INFO", logger):
            for _ in range(3):
                _, hit = e.embed_with_cache(["hello"])
                assert hit is False

        assert calls == {"a": 3}
        assert list(tmp_path.glob("*.npy")) == []
        notices = [r for r in caplog.records if "custom_fn_id" in r.getMessage()]
        assert len(notices) == 1  # said once, not per call

    @pytest.mark.parametrize("bad", ["", "   "])
    def test_an_empty_identity_is_refused(self, bad: str) -> None:
        with pytest.raises(ValueError, match="custom_fn_id"):
            EmbeddingEngine(backend="custom", custom_fn=lambda t: None, custom_fn_id=bad)

    def test_an_identity_for_a_named_backend_is_refused(self) -> None:
        with pytest.raises(ValueError, match="custom_fn_id"):
            EmbeddingEngine(backend="openai", custom_fn_id="x/1")


class TestNormalisationContract:
    """``normalize=True`` holds for every backend, as the key and manifest say."""

    def test_custom_vectors_are_unit_length(self) -> None:
        e = EmbeddingEngine(backend="custom",
                            custom_fn=lambda t: np.full((len(t), 2), 3.0, dtype=np.float32))
        np.testing.assert_allclose(np.linalg.norm(e.embed(["x", "y"]), axis=1), [1.0, 1.0],
                                   rtol=1e-6)

    def test_zero_vectors_stay_zero(self) -> None:
        e = EmbeddingEngine(backend="custom",
                            custom_fn=lambda t: np.zeros((len(t), 3), dtype=np.float32))
        out = e.embed(["", "x"])
        assert np.all(out == 0)
        assert not np.isnan(out).any()

    def test_normalize_false_returns_raw_vectors(self) -> None:
        e = EmbeddingEngine(backend="custom", normalize=False,
                            custom_fn=lambda t: np.full((len(t), 2), 3.0, dtype=np.float32))
        np.testing.assert_array_equal(e.embed(["x"]), [[3.0, 3.0]])

    def test_float16_is_normalised_before_the_cast(self) -> None:
        # The norm was taken in float16: a sum of squares above 65504 (here
        # 768 * 10**2) overflowed, and every such row came back as zeros.
        e = EmbeddingEngine(backend="custom", dtype=np.float16,
                            custom_fn=lambda t: np.full((len(t), 768), 10.0))
        out = e.embed(["x", "y"])
        assert out.dtype == np.float16
        np.testing.assert_allclose(
            np.linalg.norm(out.astype(np.float64), axis=1), [1.0, 1.0], rtol=1e-2
        )

    def test_a_non_finite_vector_is_not_hidden(self) -> None:
        # A NaN row used to come back as zeros, which the index's finiteness
        # check accepts; it must stay non-finite so the index refuses it.
        e = EmbeddingEngine(backend="custom",
                            custom_fn=lambda t: np.array([[np.nan, 1.0], [3.0, 4.0]]))
        out = e.embed(["x", "y"])
        assert not np.isfinite(out[0]).all()
        np.testing.assert_allclose(out[1], [0.6, 0.8], rtol=1e-6)


class TestConstructionAndRevision:
    """Field order and the pinned model revision."""

    def test_positional_construction_keeps_its_meaning(
        self, tmp_path: pathlib.Path
    ) -> None:
        # ``custom_fn_id`` was inserted before ``cache_dir`` and took the
        # fourth positional argument; it is now the last field.
        e = EmbeddingEngine("m", "custom", lambda t: np.ones((len(t), 2)), tmp_path)
        assert (e.cache_dir, e.custom_fn_id) == (tmp_path, None)

    @pytest.mark.parametrize(
        ("revision", "expected"), [("abc123", {"revision": "abc123"}), ("", {})]
    )
    def test_the_pinned_revision_is_the_one_loaded(
        self, monkeypatch: pytest.MonkeyPatch, revision: str, expected: dict
    ) -> None:
        # The revision used to reach the cache key and the manifest only; the
        # model loaded was the hub's current one.
        loaded = []

        class _Model:
            def __init__(self, name: str, **kwargs: Any) -> None:
                loaded.append(kwargs)

            def encode(self, texts: list, **kwargs: Any) -> Any:
                return np.ones((len(texts), 2), dtype=np.float32)

        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = _Model
        monkeypatch.setitem(sys.modules, "sentence_transformers", module)
        e = EmbeddingEngine(model_revision=revision, enable_cache=False)
        e.embed(["x"])
        assert loaded == [expected]


class TestCachePrecision:
    def test_a_float64_hit_equals_the_miss(self, tmp_path: pathlib.Path) -> None:
        value = 1.0 + 1e-12
        e = EmbeddingEngine(backend="custom", custom_fn_id="f64/1", dtype=np.float64,
                            normalize=False, cache_dir=tmp_path,
                            custom_fn=lambda t: np.full((len(t), 1), value, dtype=np.float64))
        miss, cached_miss = e.embed_with_cache(["p"])
        hit, cached_hit = e.embed_with_cache(["p"])
        assert (cached_miss, cached_hit) == (False, True)
        assert hit.dtype == np.float64
        np.testing.assert_array_equal(hit, miss)
        assert hit[0, 0] == value


class TestEmbeddingManifestProvenance:
    """``embed_documents`` stamps the generation every vector belongs to."""

    def test_documents_carry_the_engine_manifest(self) -> None:
        e = _make_custom_engine(dim=4)
        out = e.embed_documents([_Doc("a"), _Doc("b")])
        expected = e.embedding_manifest(4).fingerprint
        assert [d.embedding_manifest_id for d in out] == [expected, expected]

    def test_the_manifest_describes_the_vectors(self) -> None:
        e = _make_custom_engine(dim=4, normalize=False, dtype=np.float64)
        m = e.embedding_manifest(4)
        assert (m.provider, m.model, m.dimension, m.dtype, m.normalization) == (
            "custom", "zeros/4", 4, "float64", "none"
        )
        assert m.revision is None

    def test_identified_engines_share_one_generation(self) -> None:
        a, b = _make_custom_engine(dim=4), _make_custom_engine(dim=4)
        assert a.embedding_manifest(4).fingerprint == b.embedding_manifest(4).fingerprint

    def test_unidentified_engines_are_different_generations(self) -> None:
        def fn(texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2), dtype=np.float32)

        a = EmbeddingEngine(backend="custom", custom_fn=fn)
        b = EmbeddingEngine(backend="custom", custom_fn=fn)
        assert a.embedding_manifest(2).fingerprint == a.embedding_manifest(2).fingerprint
        assert a.embedding_manifest(2).fingerprint != b.embedding_manifest(2).fingerprint

    @pytest.mark.parametrize("bad", [0, -1, 2.0, True, None])
    def test_a_bad_dimension_is_refused(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="dimension"):
            _make_custom_engine().embedding_manifest(bad)

    def test_an_index_refuses_two_providers_vectors(self) -> None:
        # The R05 guard only compares tagged vectors. Engine output used to be
        # untagged, so two providers' vectors were indexed and ranked together.
        # Local imports: this module avoids the full schema at import time.
        from ... import CorpusDocument, RetrievalConfig, RetrievalIndex  # noqa: PLC0415
        from ..._embedding_manifest import IncompatibleEmbeddingsError  # noqa: PLC0415

        first = EmbeddingEngine(backend="custom",
                                custom_fn=lambda t: np.tile([1.0, 0.0], (len(t), 1)))
        second = EmbeddingEngine(backend="custom",
                                 custom_fn=lambda t: np.tile([0.0, 1.0], (len(t), 1)))
        docs = first.embed_documents([CorpusDocument.create("p.txt", 0, "alpha")])
        docs += second.embed_documents([CorpusDocument.create("p.txt", 1, "gamma")])
        index = RetrievalIndex(config=RetrievalConfig(match_mode="semantic",
                                                      backend="bruteforce"))
        with pytest.raises(IncompatibleEmbeddingsError):
            index.build(docs)
