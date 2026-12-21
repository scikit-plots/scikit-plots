"""
The examples in the corpus docstrings run and give the output they show.

CI collects ``--doctest-rst`` files, not module doctests, so nothing ran these
examples and they drifted (examples of 48 of 95 modules failed when this test was added). This
test runs every example of each module in :data:`DOCTESTED`, in a fresh
temporary folder (an example that needs a file writes it) and with the reader
registry restored afterwards (an example may define a reader).

:data:`PENDING` lists the modules whose examples do not all run yet. It only
shrinks: fix a module's examples, then move it to :data:`DOCTESTED`. A new
module goes to :data:`DOCTESTED`; :func:`test_every_module_is_listed_once`
fails until it is listed.

Examples that need the network or an optional dependency carry
``# doctest: +SKIP`` with the reason beside them.
"""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import scikitplot.corpus as corpus

from .._base import DocumentReader

#: Modules whose examples all run. Grows only.
DOCTESTED = (
    "scikitplot.corpus._base",
    "scikitplot.corpus._canonical",
    "scikitplot.corpus._catalog",
    "scikitplot.corpus._chunkers",
    "scikitplot.corpus._chunkers._chunker_bridge",
    "scikitplot.corpus._chunkers._multilang_mixin",
    "scikitplot.corpus._chunkers._recursive",
    "scikitplot.corpus._chunkers._semantic",
    "scikitplot.corpus._chunkers._sentence",
    "scikitplot.corpus._chunkers._structure",
    "scikitplot.corpus._correction",
    "scikitplot.corpus._cut",
    "scikitplot.corpus._diagnostics",
    "scikitplot.corpus._embedding_manifest",
    "scikitplot.corpus._embeddings._cache_policy",
    "scikitplot.corpus._embeddings._hashing",
    "scikitplot.corpus._enrichers._nlp_enricher",
    "scikitplot.corpus._enrichers._simple",
    "scikitplot.corpus._execution",
    "scikitplot.corpus._export._export",
    "scikitplot.corpus._filters",
    "scikitplot.corpus._fusion",
    "scikitplot.corpus._generation",
    "scikitplot.corpus._hierarchy",
    "scikitplot.corpus._identity",
    "scikitplot.corpus._logodds_fusion",
    "scikitplot.corpus._metrics._agreement",
    "scikitplot.corpus._metrics._answers",
    "scikitplot.corpus._metrics._calibration",
    "scikitplot.corpus._metrics._evaluate",
    "scikitplot.corpus._metrics._inputs",
    "scikitplot.corpus._metrics._judge",
    "scikitplot.corpus._metrics._llm",
    "scikitplot.corpus._metrics._ranking",
    "scikitplot.corpus._metrics._scorer",
    "scikitplot.corpus._metrics._text",
    "scikitplot.corpus._plan",
    "scikitplot.corpus._readers._lean",
    "scikitplot.corpus._readers._tar",
    "scikitplot.corpus._registry._registry",
    "scikitplot.corpus._retrieval",
    "scikitplot.corpus._routing",
    "scikitplot.corpus._serialize",
    "scikitplot.corpus._similarity._backends",
    "scikitplot.corpus._similarity._pairwise",
    "scikitplot.corpus._similarity._similarity",
    "scikitplot.corpus._types",
    "scikitplot.corpus._validation",
)

#: Modules whose examples do not all run yet. Shrinks only.
PENDING = (
    "scikitplot.corpus._adapters",
    "scikitplot.corpus._archive_handler",
    "scikitplot.corpus._chunkers._custom_tokenizer",
    "scikitplot.corpus._chunkers._fixed_window",
    "scikitplot.corpus._chunkers._language_data",
    "scikitplot.corpus._chunkers._paragraph",
    "scikitplot.corpus._chunkers._word",
    "scikitplot.corpus._chunkers._writing_system",
    "scikitplot.corpus._corpus_builder",
    "scikitplot.corpus._downloader._base",
    "scikitplot.corpus._downloader._downloader",
    "scikitplot.corpus._downloader._gdrive",
    "scikitplot.corpus._downloader._github",
    "scikitplot.corpus._downloader._web",
    "scikitplot.corpus._downloader._youtube",
    "scikitplot.corpus._embeddings._embedding",
    "scikitplot.corpus._embeddings._multimodal_embedding",
    "scikitplot.corpus._metadata._metadata",
    "scikitplot.corpus._normalizers._normalizer",
    "scikitplot.corpus._normalizers._text_normalizer",
    "scikitplot.corpus._pipeline",
    "scikitplot.corpus._readers",
    "scikitplot.corpus._readers._alto",
    "scikitplot.corpus._readers._audio",
    "scikitplot.corpus._readers._chm",
    "scikitplot.corpus._readers._code",
    "scikitplot.corpus._readers._custom",
    "scikitplot.corpus._readers._html",
    "scikitplot.corpus._readers._image",
    "scikitplot.corpus._readers._mhtml",
    "scikitplot.corpus._readers._notebook",
    "scikitplot.corpus._readers._office",
    "scikitplot.corpus._readers._pdf",
    "scikitplot.corpus._readers._structured",
    "scikitplot.corpus._readers._subtitle",
    "scikitplot.corpus._readers._table",
    "scikitplot.corpus._readers._text",
    "scikitplot.corpus._readers._video",
    "scikitplot.corpus._readers._web",
    "scikitplot.corpus._readers._xml",
    "scikitplot.corpus._readers._zip",
    "scikitplot.corpus._registry",
    "scikitplot.corpus._schema",
    "scikitplot.corpus._sources",
    "scikitplot.corpus._sources._source",
    "scikitplot.corpus._storage._storage",
    "scikitplot.corpus._url_handler",
)

_FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


def _modules_with_examples() -> list:
    """Return every corpus module (tests left out) that has a doctest example."""
    names = []
    finder = doctest.DocTestFinder(exclude_empty=True)
    for info in pkgutil.walk_packages(corpus.__path__, corpus.__name__ + "."):
        if ".tests" in info.name or info.name.rsplit(".", 1)[-1].startswith("test"):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:  # an optional dependency of that module
            continue
        if any(t.examples for t in finder.find(module, info.name)):
            names.append(info.name)
    return sorted(names)


@pytest.mark.parametrize("name", DOCTESTED)
def test_the_examples_run(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    registry = DocumentReader._registry
    before = dict(registry)
    monkeypatch.setattr(DocumentReader, "_registry", dict(registry))
    module = importlib.import_module(name)
    finder = doctest.DocTestFinder(exclude_empty=True)
    runner = doctest.DocTestRunner(optionflags=_FLAGS)
    report = []
    for test in sorted(finder.find(module, name), key=lambda t: t.name):
        runner.run(test, out=report.append)
    results = runner.summarize(verbose=False)
    assert registry == before, "an example changed the real reader registry"
    assert results.failed == 0, "".join(report)
    assert results.attempted > 0, f"{name} has no examples; take it off DOCTESTED"


def test_every_module_is_listed_once():
    listed = DOCTESTED + PENDING
    assert len(set(listed)) == len(listed), "a module is listed twice"
    assert list(DOCTESTED) == sorted(DOCTESTED) and list(PENDING) == sorted(PENDING)
    found = set(_modules_with_examples())
    assert not found - set(listed), f"new module with examples: add it to DOCTESTED: {sorted(found - set(listed))}"
    assert not set(listed) - found, f"listed but has no examples or is gone: {sorted(set(listed) - found)}"
