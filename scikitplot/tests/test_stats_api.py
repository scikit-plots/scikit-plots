"""Public API of :mod:`scikitplot.stats` (optional backends)."""

import importlib
import logging
import sys

import pytest

import scikitplot.stats as pkg


def test_all_lists_only_names_that_resolve():
    """A backend that fails to import adds no names to ``__all__``."""
    assert len(pkg.__all__) == len(set(pkg.__all__))
    assert [name for name in pkg.__all__ if not hasattr(pkg, name)] == []


def test_star_import_does_not_leak_module_internals():
    namespace: dict = {}
    exec("from scikitplot.stats import *", namespace)  # noqa: S102
    assert {"logger", "suppress", "annotations"}.isdisjoint(namespace)
    assert set(namespace) - {"__builtins__"} == set(pkg.__all__)


BACKENDS = ["scikitplot.externals._tweedie", "scikitplot.cexternals._astropy.stats"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_bundled_backend_imports_and_contributes_all_its_names(backend):
    # Bundled, so no skip: an import failure here is the defect that hid the
    # astropy functions on Python 3.8-3.10.
    module = importlib.import_module(backend)
    assert set(module.__all__) <= set(pkg.__all__)
    assert "sigma_clip" in pkg.__all__ or backend != BACKENDS[1]


@pytest.mark.parametrize(
    ("backend", "words"),
    [(BACKENDS[0], "tweedie"), (BACKENDS[1], "astropy statistics")],
)
def test_a_backend_that_fails_to_import_is_logged_with_its_cause(backend, words, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, backend, None)  # makes the import raise ImportError
    try:
        with caplog.at_level(logging.WARNING, logger="scikitplot.stats"):
            reloaded = importlib.reload(pkg)
        messages = [r.getMessage() for r in caplog.records if r.name == "scikitplot.stats"]
        assert any(words in m and backend in m for m in messages), messages
        assert [name for name in reloaded.__all__ if not hasattr(reloaded, name)] == []
    finally:
        monkeypatch.undo()
        importlib.reload(pkg)
