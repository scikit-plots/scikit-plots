"""
bm25-index/2: arrays persisted; recipe, parameters and identity verified on load.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib

import numpy as np
import pytest

from .._rank_bm25 import BM25, BM25L, BM25Okapi, BM25Plus

CORPUS = [
    ["alpha", "beta"],
    ["beta", "gamma", "gamma"],
    [],
    ["delta"],
    ["alpha", "alpha"],
]
IDS = list("abcde")
QUERIES = [["alpha"], ["gamma", "beta"], ["zeta"], ["alpha", "alpha", "delta"]]
V1 = pathlib.Path(__file__).parent / "data" / "v1-index"


def _generation(root):
    return (
        root
        / json.loads((root / "current.json").read_text(encoding="utf-8"))["generation"]
    )


@pytest.mark.parametrize("cls", [BM25Okapi, BM25L, BM25Plus])
@pytest.mark.parametrize("mmap_mode", [None, "r"])
def test_v2_round_trip_is_bit_identical(tmp_path, cls, mmap_mode):
    built = cls(CORPUS, doc_ids=IDS, b=0.6)
    built.save(tmp_path / "i")
    loaded = cls.load(tmp_path / "i", mmap_mode=mmap_mode)
    for query in QUERIES:
        assert np.array_equal(loaded.get_scores(query), built.get_scores(query))
        assert loaded.get_top_ids(query, n=5) == built.get_top_ids(query, n=5)
        assert loaded.get_batch_scores(query, [0, 3]) == built.get_batch_scores(
            query, [0, 3]
        )
    assert loaded.identity == built.identity


def test_the_json_holds_no_per_document_dicts(tmp_path):
    BM25Okapi(CORPUS, doc_ids=IDS).save(tmp_path / "i")
    generation = _generation(tmp_path / "i")
    state = json.loads((generation / "index.json").read_text(encoding="utf-8"))
    assert state["schema"] == "bm25-index/2" and "doc_freqs" not in state
    assert sorted(p.name for p in generation.glob("*.npy")) == [
        "indptr.npy",
        "rows.npy",
        "tfs.npy",
    ]
    assert np.load(generation / "rows.npy").dtype == np.int32


def test_dicts_are_rebuilt_only_when_needed(tmp_path):
    built = BM25Plus(CORPUS, doc_ids=IDS)
    built.save(tmp_path / "i")
    loaded = BM25Plus.load(tmp_path / "i")
    loaded.get_top_ids(["alpha"], n=2)
    assert loaded.__dict__.get("_doc_freqs") is None  # the engine answered
    assert loaded.doc_freqs == built.doc_freqs  # rebuilt on demand, equal
    reference = BM25Plus.load(tmp_path / "i")
    reference._backend = "reference"
    assert np.array_equal(reference.get_scores(["gamma"]), built.get_scores(["gamma"]))


@pytest.mark.parametrize("name", ["rows", "tfs", "indptr"])
def test_a_changed_array_is_refused(tmp_path, name):
    BM25Okapi(CORPUS, doc_ids=IDS).save(tmp_path / "i")
    path = _generation(tmp_path / "i") / f"{name}.npy"
    array = np.load(path)
    array[0] = array[0] + 1
    np.save(path, array)
    with pytest.raises(ValueError, match="does not match what was saved"):
        BM25Okapi.load(tmp_path / "i")


def test_a_pickled_array_is_refused(tmp_path):
    BM25Okapi(CORPUS, doc_ids=IDS).save(tmp_path / "i")
    path = _generation(tmp_path / "i") / "tfs.npy"
    np.save(path, np.array([object()], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="not a plain array"):
        BM25Okapi.load(tmp_path / "i")


def test_a_missing_array_is_refused(tmp_path):
    BM25Okapi(CORPUS, doc_ids=IDS).save(tmp_path / "i")
    (_generation(tmp_path / "i") / "tfs.npy").unlink()
    with pytest.raises(ValueError, match="missing tfs.npy"):
        BM25Okapi.load(tmp_path / "i")


def test_a_generation_from_before_this_version_is_refused():
    """``bm25-index/1`` (recipe ``bm25plus-delta/1``) is rebuilt, never rescored."""
    if not V1.is_dir():  # pragma: no cover - fixture not shipped
        pytest.skip("v1 fixture not present")
    with pytest.raises(ValueError, match=r"schema 'bm25-index/1'.*Rebuild"):
        BM25Plus.load(V1)


# -- what load verifies -------------------------------------------------------


def _saved(tmp_path, cls=BM25Plus, **params):
    cls(CORPUS, doc_ids=IDS, **params).save(tmp_path / "i")
    return tmp_path / "i", _generation(tmp_path / "i") / "index.json"


def _edit(index_json, **changes):
    """
    Edit a published state and publish it again under its new digest.

    An edit in place is refused by the digest alone; republishing (as a
    writer that produces inconsistent content would) reaches the checks
    each test is about. Returns the new ``index.json``.
    """
    state = json.loads(index_json.read_text(encoding="utf-8"))
    state.update(changes)
    return _publish(index_json, state)


def _publish(index_json, state):
    """Write ``state`` and rename its generation for the new digest."""
    payload = json.dumps(state).encode("utf-8")
    generation = index_json.parent
    root = generation.parent
    target = root / ("generation-" + hashlib.sha256(payload).hexdigest())
    index_json.write_bytes(payload)
    generation.rename(target)
    (root / "current.json").write_text(
        json.dumps({"generation": target.name}), encoding="utf-8"
    )
    return target / "index.json"


@pytest.mark.parametrize(
    ("built", "loader", "owner"),
    [(BM25Okapi, BM25Plus, "BM25Okapi"), (BM25Plus, BM25L, "BM25Plus")],
)
def test_another_scorers_index_is_refused_naming_its_class(
    tmp_path, built, loader, owner
):
    root, _ = _saved(tmp_path, built)
    with pytest.raises(ValueError, match=f"load it with {owner}"):
        loader.load(root)


def test_an_earlier_recipe_version_is_refused(tmp_path):
    root, index_json = _saved(tmp_path)
    _edit(index_json, recipe="bm25plus-delta/1")
    with pytest.raises(ValueError, match=r"'bm25plus-delta/1'.*rebuild it"):
        BM25Plus.load(root)


def test_the_generation_directory_is_checked_like_the_root(tmp_path):
    _root, index_json = _saved(tmp_path)
    edited = _edit(index_json, recipe="unknown/9")
    with pytest.raises(ValueError, match="'unknown/9'"):
        BM25Plus.load(edited.parent)


@pytest.mark.parametrize(
    "change",
    [
        {"parameters": {"k1": 1.5, "b": 0.6, "delta": 2.0}},
        {
            "analyzer": {
                "name": "edited",
                "version": "1",
                "language": None,
                "stopwords": [],
                "stemmer": None,
                "lowercase": True,
            }
        },
        {"identity": "0" * 64},
    ],
    ids=["parameter", "analyzer", "identity"],
)
def test_edited_metadata_is_refused_by_the_identity(tmp_path, change):
    root, index_json = _saved(tmp_path)
    _edit(index_json, **change)
    with pytest.raises(ValueError, match="recorded identity does not match"):
        BM25Plus.load(root)


@pytest.mark.parametrize(
    ("parameters", "error", "match"),
    [
        ({"k1": 1.5, "b": 7.0, "delta": 1.0}, ValueError, "b"),
        ({"k1": 1.5, "b": 0.5}, ValueError, "exactly"),
        ({"k1": 1.5, "b": 0.5, "delta": 1.0, "epsilon": 0.2}, ValueError, "exactly"),
        ({"k1": "1.5", "b": 0.5, "delta": 1.0}, TypeError, "k1"),
    ],
)
def test_parameters_are_validated_at_load(tmp_path, parameters, error, match):
    """A consistent but out-of-domain declaration is refused before identity."""
    root, index_json = _saved(tmp_path)
    _edit(index_json, parameters=parameters)
    with pytest.raises(error, match=match):
        BM25Plus.load(root)


# -- the pointer, the digest and the generation's own consistency --------------


@pytest.mark.parametrize(
    "pointer",
    [
        '{"generation": "../elsewhere"}',
        '{"generation": "generation-' + "0" * 64 + '"}',
        '{"generation": "generation-ABC"}',
        '{"other": 1}',
        '["generation"]',
        "not json",
    ],
    ids=["outside", "absent", "malformed", "no-key", "not-object", "not-json"],
)
def test_the_pointer_must_name_a_generation_in_the_root(tmp_path, pointer):
    root, index_json = _saved(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    for item in index_json.parent.iterdir():
        (tmp_path / "elsewhere" / item.name).write_bytes(item.read_bytes())
    (root / "current.json").write_text(pointer, encoding="utf-8")
    with pytest.raises(ValueError, match="current.json"):
        BM25Plus.load(root)


@pytest.mark.parametrize("via", ["root", "generation"])
def test_a_published_state_edited_in_place_is_refused(tmp_path, via):
    root, index_json = _saved(tmp_path)
    state = json.loads(index_json.read_text(encoding="utf-8"))
    state["avgdl"] = state["avgdl"] * 2
    index_json.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="does not hash to the digest"):
        BM25Plus.load(root if via == "root" else index_json.parent)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"corpus_size": 99}, "doc_len does not hold 99"),
        ({"corpus_size": 0}, "corpus_size is 0"),
        ({"corpus_size": True}, "corpus_size is True"),
        ({"avgdl": 1e-9}, "avgdl"),
        ({"doc_len": [500, 1, 2, 1, 2]}, "doc_len differs"),
        ({"doc_len": [-1, 1, 2, 1, 2]}, "non-negative integer"),
        ({"doc_len": [True, 1, 2, 1, 2]}, "non-negative integer"),
        ({"doc_ids": ["a"]}, "doc_ids"),
        ({"doc_ids": list("aabcd")}, "doc_ids"),
        ({"doc_ids": list("abcdea")}, "doc_ids"),
        ({"doc_ids": [1, 2, 3, 4, 5]}, "doc_ids"),
    ],
)
def test_statistics_that_contradict_the_postings_are_refused(tmp_path, change, match):
    _root, index_json = _saved(tmp_path)
    state = json.loads(index_json.read_text(encoding="utf-8"))
    if "doc_len" in change and change["doc_len"][0] == 500:
        # Keep avgdl consistent with the edited lengths: the postings check
        # must be what refuses it.
        change["avgdl"] = sum(change["doc_len"]) / len(change["doc_len"])
    if "corpus_size" in change and change["corpus_size"] == 99:
        assert state["corpus_size"] == 5
    edited = _edit(index_json, **change)
    with pytest.raises(ValueError, match=match):
        BM25Plus.load(edited.parent.parent)


@pytest.mark.parametrize("key", ["doc_len", "vocabulary", "doc_ids"])
def test_a_missing_key_is_a_value_error(tmp_path, key):
    _root, index_json = _saved(tmp_path)
    state = json.loads(index_json.read_text(encoding="utf-8"))
    del state[key]
    edited = _publish(index_json, state)
    with pytest.raises(ValueError, match="lacks"):
        BM25Plus.load(edited.parent.parent)


def _replace_array(index_json, name, mutate):
    """Change one array and record its new digest, then republish."""
    from .._rank_bm25 import _array_record

    path = index_json.parent / f"{name}.npy"
    array = np.load(path)
    array = mutate(array.copy())
    np.save(path, array)
    state = json.loads(index_json.read_text(encoding="utf-8"))
    arrays = dict(state["arrays"])
    arrays[name] = _array_record(array)
    return _edit(index_json, arrays=arrays)


@pytest.mark.parametrize(
    ("name", "mutate", "match"),
    [
        ("rows", lambda a: a + 100, "outside the corpus"),
        ("tfs", lambda a: a * 0, "count below 1"),
        ("indptr", lambda a: a + 1, "from 0"),
        ("indptr", lambda a: a[:-1], "one offset per term"),
    ],
)
def test_postings_that_are_not_a_valid_layout_are_refused(tmp_path, name, mutate, match):
    _root, index_json = _saved(tmp_path)
    edited = _replace_array(index_json, name, mutate)
    with pytest.raises(ValueError, match=match):
        BM25Plus.load(edited.parent.parent)


def test_a_column_that_repeats_a_row_is_refused(tmp_path):
    # Columns a and b each hold rows [0, 1]. Rewritten as a -> [0, 0] and
    # b -> [1, 1], every row keeps its token total, so only the layout check
    # can refuse it.
    BM25Plus([["a", "b"], ["a", "b"]]).save(tmp_path / "i")
    index_json = _generation(tmp_path / "i") / "index.json"
    edited = _replace_array(index_json, "rows", lambda rows: rows * 0 + [0, 0, 1, 1])
    with pytest.raises(ValueError, match="repeats a row"):
        BM25Plus.load(edited.parent.parent)


def test_a_renamed_copy_is_still_checked_for_consistency(tmp_path):
    _root, index_json = _saved(tmp_path)
    copy = tmp_path / "copy"
    copy.mkdir()
    for item in index_json.parent.iterdir():
        (copy / item.name).write_bytes(item.read_bytes())
    state = json.loads((copy / "index.json").read_text(encoding="utf-8"))
    state["corpus_size"] = 4
    (copy / "index.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="doc_len does not hold 4"):
        BM25Plus.load(copy)


def test_the_base_class_cannot_load(tmp_path):
    root, _ = _saved(tmp_path)
    with pytest.raises(TypeError, match="scorer class"):
        BM25.load(root)


def test_a_valid_index_still_loads_from_root_and_generation(tmp_path):
    root, index_json = _saved(tmp_path, b=0.4)
    built = BM25Plus(CORPUS, doc_ids=IDS, b=0.4)
    for where in (root, index_json.parent):
        loaded = BM25Plus.load(where)
        assert loaded.identity == built.identity
        assert np.array_equal(loaded.get_scores(["alpha"]), built.get_scores(["alpha"]))


def test_v2_is_smaller_than_the_json_it_replaces(tmp_path):
    rng = np.random.default_rng(0)
    corpus = [[f"w{x}" for x in rng.integers(0, 2000, 60)] for _ in range(3000)]
    BM25Okapi(corpus).save(tmp_path / "i")
    size = sum(p.stat().st_size for p in _generation(tmp_path / "i").iterdir())
    as_v1 = len(json.dumps([dict(f) for f in BM25Okapi(corpus).doc_freqs], indent=2))
    assert size < as_v1


def test_unknown_mmap_mode_is_refused(tmp_path):
    BM25Okapi(CORPUS, doc_ids=IDS).save(tmp_path / "i")
    with pytest.raises(ValueError, match="mmap_mode"):
        BM25Okapi.load(tmp_path / "i", mmap_mode="w+")


# -- the pointer is replaced atomically -----------------------------------------


def _fail_fsync(_fd):
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize("where", ["while writing", "while swapping"])
def test_a_save_that_fails_at_the_pointer_keeps_the_previous_index(
    tmp_path, monkeypatch, where
):
    from .. import _rank_bm25 as module

    root = tmp_path / "i"
    first = BM25Okapi(CORPUS, doc_ids=IDS)
    first.save(root)
    pointer = (root / "current.json").read_bytes()
    if where == "while writing":
        monkeypatch.setattr(module.os, "fsync", _fail_fsync)
    else:
        real = module.os.replace

        def replace(src, dst):
            if pathlib.Path(dst).name == "current.json":
                raise OSError(28, "No space left on device")
            return real(src, dst)

        monkeypatch.setattr(module.os, "replace", replace)
    with pytest.raises(OSError, match="No space left"):
        BM25Okapi([["other", "words"], ["here"]]).save(root)
    monkeypatch.undo()
    assert (root / "current.json").read_bytes() == pointer
    loaded = BM25Okapi.load(root)
    assert loaded.get_scores(["alpha"]).tobytes() == first.get_scores(["alpha"]).tobytes()
    assert not list(root.glob(".current.json.*"))


def test_a_successful_save_leaves_no_temporary_pointer(tmp_path):
    root = tmp_path / "i"
    BM25Okapi(CORPUS).save(root)
    BM25Okapi(CORPUS[:3]).save(root)
    assert sorted(p.name for p in root.iterdir() if not p.name.startswith("generation-")) == [
        "current.json"
    ]


# -- which earlier generation a save keeps ---------------------------------------


@pytest.mark.parametrize("listing", ["ascending", "descending"])
def test_the_generation_kept_does_not_depend_on_listing_order(
    tmp_path, monkeypatch, listing
):
    root = tmp_path / "i"
    older = [BM25Okapi(c).save(root) for c in ([["a"], ["b"]], [["c"], ["d"]])]
    same = 1_000_000_000_000_000_000
    for generation in older:
        os.utime(generation, ns=(same, same))
    real = pathlib.Path.iterdir
    reverse = listing == "descending"
    monkeypatch.setattr(
        pathlib.Path, "iterdir", lambda self: iter(sorted(real(self), reverse=reverse))
    )
    current = BM25Okapi([["e"], ["f"]]).save(root)
    monkeypatch.undo()
    kept = sorted(p.name for p in root.glob("generation-*"))
    # Equal times: the later name sorts first, so it is the one kept.
    expected = sorted([current.name, max(g.name for g in older)])
    assert kept == expected


def test_the_most_recent_earlier_generation_is_kept(tmp_path):
    root = tmp_path / "i"
    first = BM25Okapi([["a"], ["b"]]).save(root)
    second = BM25Okapi([["c"], ["d"]]).save(root)
    os.utime(first, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
    os.utime(second, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
    current = BM25Okapi([["e"], ["f"]]).save(root)
    assert sorted(p.name for p in root.glob("generation-*")) == sorted(
        [first.name, current.name]
    )


# -- the bytes hashed are the bytes written -------------------------------------


def test_the_saved_index_json_hashes_to_its_folder_name(tmp_path):
    generation = BM25Okapi(CORPUS, doc_ids=IDS).save(tmp_path / "i")
    raw = (generation / "index.json").read_bytes()
    assert generation.name == "generation-" + hashlib.sha256(raw).hexdigest()
    assert b"\r" not in raw


def test_a_save_under_windows_newlines_still_loads(tmp_path, monkeypatch):
    # Text-mode writes on Windows turn "\n" into "\r\n". Reproduced here on
    # every platform by translating whatever is written as text.
    real = pathlib.Path.write_text

    def windows_text(self, data, *args, **kwargs):
        return real(self, data.replace("\n", "\r\n"), *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", windows_text)
    built = BM25Okapi(CORPUS, doc_ids=IDS)
    built.save(tmp_path / "i")
    loaded = BM25Okapi.load(tmp_path / "i")
    assert loaded.get_scores(["alpha"]).tobytes() == built.get_scores(["alpha"]).tobytes()
