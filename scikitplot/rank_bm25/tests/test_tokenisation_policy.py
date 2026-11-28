"""
Tokenisation execution regressions (slice S-19).

Building with a tokenizer always created ``Pool(cpu_count())``, whatever the
corpus size, so a two-document build paid for a process pool and a lambda
tokenizer failed on pickling. Parallelism is now something a caller asks for.

See Also
--------
scikitplot.rank_bm25._rank_bm25.BM25
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from .._identity import Analyzer
from .._rank_bm25 import BM25Okapi

ROOT = str(Path(__file__).resolve().parents[3])


def _in_child(body):
    """Run ``body`` in a fresh interpreter and return its JSON result."""
    script = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        from scikitplot.rank_bm25._rank_bm25 import BM25Okapi
        """
    ) + textwrap.dedent(body)
    proc = subprocess.run([sys.executable, "-c", script, ROOT],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_no_process_pool_is_created_by_default():
    """A small build must not pay for a pool it never asked for."""
    result = _in_child(
        """
        import multiprocessing
        before = len(multiprocessing.active_children())
        index = BM25Okapi(["a b", "b c"], tokenizer=str.split)
        print(json.dumps({"built": index.corpus_size,
                          "children": len(multiprocessing.active_children()) - before}))
        """
    )
    assert result["built"] == 2
    assert result["children"] == 0


def test_a_lambda_tokenizer_works_in_process():
    """Picklability is a requirement of parallelism, not of tokenising."""
    index = BM25Okapi(["a b", "b c"], tokenizer=lambda text: text.split())
    assert index.doc_len == [2, 2]


def test_an_analyzer_works_in_process():
    """A declared analyzer is a bound method, which a pool could not pickle either."""
    index = BM25Okapi(["a b"], tokenizer=Analyzer(name="whitespace"))
    assert index.doc_len == [2]


def test_parallel_tokenisation_is_opt_in():
    """The caller asks for workers, and gets the same tokens either way."""
    serial = BM25Okapi(["a b", "b c", "c d"], tokenizer=str.split)
    parallel = BM25Okapi(["a b", "b c", "c d"], tokenizer=str.split, workers=2)
    assert parallel.doc_len == serial.doc_len
    assert parallel.idf.keys() == serial.idf.keys()


def test_workers_is_validated():
    """A worker count is a count, held to the shared contract."""
    with pytest.raises(ValueError):
        BM25Okapi(["a b"], tokenizer=str.split, workers=-1)
    with pytest.raises(TypeError):
        BM25Okapi(["a b"], tokenizer=str.split, workers=True)


def test_workers_one_stays_in_process():
    """Asking for one worker is asking for no pool."""
    result = _in_child(
        """
        import multiprocessing
        before = len(multiprocessing.active_children())
        BM25Okapi(["a b"], tokenizer=str.split, workers=1)
        print(json.dumps({"children": len(multiprocessing.active_children()) - before}))
        """
    )
    assert result["children"] == 0


def test_an_unpicklable_tokenizer_under_workers_says_why():
    """Opting into parallelism is opting into its requirement, and the error says so."""
    with pytest.raises(TypeError, match="needs a picklable tokenizer"):
        BM25Okapi(["a b"], tokenizer=lambda t: t.split(), workers=2)


def _decode_strictly(text):
    """Module-level, so picklable: fails like a strict byte decoder."""
    if "bad" in text:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    return text.split()


def _lookup(text):
    return {"known": ["known"]}[text]


@pytest.mark.parametrize(
    ("tokenizer", "error", "match"),
    [
        (_decode_strictly, UnicodeDecodeError, "invalid start byte"),
        (_lookup, KeyError, "bad text"),
    ],
)
def test_a_tokenizer_error_in_a_worker_is_raised_unchanged(tokenizer, error, match):
    with pytest.raises(error, match=match) as excinfo:
        BM25Okapi(["known", "bad text"], tokenizer=tokenizer, workers=2)
    assert "picklable" not in str(excinfo.value)


def test_a_picklable_tokenizer_gives_the_same_index_in_workers():
    texts = ["a b a", "b c", "c c d"]
    serial = BM25Okapi(texts, tokenizer=str.split)
    parallel = BM25Okapi(texts, tokenizer=str.split, workers=2)
    assert parallel.doc_freqs == serial.doc_freqs
    assert parallel.get_scores(["a", "c"]).tobytes() == serial.get_scores(["a", "c"]).tobytes()


# -- Unicode case folding -------------------------------------------------------

DOTTED_I = "\u0130"  # LATIN CAPITAL LETTER I WITH DOT ABOVE
DOTLESS_I = "\u0131"  # LATIN SMALL LETTER DOTLESS I
ISTANBUL_DOCS = [
    DOTTED_I + "stanbul b\u00fcy\u00fck bir \u015fehir",
    "Ankara ba\u015fkent",
    "ISTANBUL traffic",
]


@pytest.mark.parametrize(
    ("analyzer", "text", "expected"),
    [
        (Analyzer("w"), "Stra\u00dfe STRASSE", ["strasse", "strasse"]),
        (Analyzer("w"), "\u039f\u0394\u039f\u03a3 \u03bf\u03b4\u03bf\u03c2", ["\u03bf\u03b4\u03bf\u03c3"] * 2),
        (Analyzer("w"), "\uff26\uff35\uff2c\uff2c full", ["full", "full"]),
        (Analyzer("w"), "cafe\u0301 caf\u00e9", ["caf\u00e9", "caf\u00e9"]),
        (Analyzer("w"), DOTTED_I + "stanbul", ["i\u0307stanbul"]),
        (Analyzer("w", language="tr"), DOTTED_I + "stanbul ISTANBUL", ["istanbul", DOTLESS_I + "stanbul"]),
        (Analyzer("w", language="az-Latn-AZ"), DOTTED_I + "I", ["i" + DOTLESS_I]),
        (Analyzer("w", language="tr_TR"), DOTTED_I, ["i"]),
        (Analyzer("w", language="en"), DOTTED_I, ["i\u0307"]),
        (Analyzer("w", strip_accents=True), DOTTED_I + "stanbul ISTANBUL caf\u00e9", ["istanbul", "istanbul", "cafe"]),
        (Analyzer("w", normalization="NFC"), "\uff26 cafe\u0301", ["\uff46", "caf\u00e9"]),
        (Analyzer("w", normalization=None), "cafe\u0301", ["cafe\u0301"]),
        (Analyzer("w", lowercase=False), "Stra\u00dfe", ["Stra\u00dfe"]),
    ],
)
def test_folding_follows_unicode(analyzer, text, expected):
    assert analyzer.tokenize(text) == expected


def test_str_lower_misses_the_turkish_probe_and_folding_finds_it():
    query = ["istanbul"]
    lowered = BM25Okapi(ISTANBUL_DOCS, tokenizer=lambda s: s.lower().split())
    assert lowered.get_scores(query)[0] == 0
    turkish = BM25Okapi(ISTANBUL_DOCS, tokenizer=Analyzer("w", language="tr"))
    scores = turkish.get_scores(Analyzer("w", language="tr").tokenize("istanbul"))
    # Turkish rules: the dotted capital matches "istanbul"; "ISTANBUL" is
    # "\u0131stanbul", a different word, as a Turkish reader takes it.
    assert scores[0] > 0 and scores[2] == 0
    insensitive = Analyzer("w", strip_accents=True)
    scores = BM25Okapi(ISTANBUL_DOCS, tokenizer=insensitive).get_scores(query)
    assert scores[0] > 0 and scores[2] > 0 and scores[1] == 0


@pytest.mark.parametrize("normalization", ["NFKC", "NFC", None])
@pytest.mark.parametrize("language", [None, "tr"])
@pytest.mark.parametrize("strip_accents", [False, True])
def test_folding_is_idempotent(normalization, language, strip_accents):
    analyzer = Analyzer(
        "w", language=language, normalization=normalization, strip_accents=strip_accents
    )
    # Every code point of the BMP outside the surrogates; the full range was
    # checked when the design was settled.
    text = "".join(chr(cp) for cp in range(0x10000) if not 0xD800 <= cp <= 0xDFFF)
    once = analyzer.fold(text)
    assert analyzer.fold(once) == once


@pytest.mark.parametrize("normalization", ["NFKC", "NFC"])
def test_text_is_normalized_again_after_folding(normalization):
    # U+01F0 (j with caron) case-folds to "j" + U+030C; the second
    # normalization composes it back, so both spellings give one token.
    analyzer = Analyzer("w", normalization=normalization)
    assert analyzer.tokenize("\u01f0 j\u030c") == ["\u01f0", "\u01f0"]


def test_ascii_text_folds_as_before():
    text = "Hello there GOOD man! It is quite windy in London"
    assert Analyzer("w").tokenize(text) == text.lower().split()


def test_stopwords_match_however_they_are_cased():
    analyzer = Analyzer("w", stopwords={"The", "STRASSE"})
    assert analyzer.tokenize("the Stra\u00dfe end") == ["end"]
    assert analyzer.stopwords == frozenset({"The", "STRASSE"})


@pytest.mark.parametrize(
    "change",
    [{"normalization": "NFC"}, {"normalization": None}, {"strip_accents": True}, {"language": "tr"}],
)
def test_every_folding_option_moves_the_fingerprint(change):
    assert Analyzer("w").fingerprint != Analyzer("w", **change).fingerprint


def test_a_non_turkic_language_tag_folds_like_no_tag():
    assert Analyzer("w", language="de").tokenize(DOTTED_I) == Analyzer("w").tokenize(DOTTED_I)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"normalization": "NFD"}, ValueError),
        ({"normalization": "nfkc"}, ValueError),
        ({"strip_accents": 1}, TypeError),
        ({"lowercase": "yes"}, TypeError),
    ],
)
def test_folding_options_are_validated(kwargs, error):
    with pytest.raises(error):
        Analyzer("w", **kwargs)


def test_folding_options_survive_save_and_load(tmp_path):
    analyzer = Analyzer("w", language="tr", normalization="NFC", strip_accents=True)
    built = BM25Okapi(ISTANBUL_DOCS, tokenizer=analyzer)
    built.save(tmp_path)
    loaded = BM25Okapi.load(tmp_path)
    assert loaded.analyzer == analyzer
    assert loaded.identity == built.identity
    query = analyzer.tokenize("ISTANBUL")
    assert loaded.get_scores(query).tobytes() == built.get_scores(query).tobytes()
