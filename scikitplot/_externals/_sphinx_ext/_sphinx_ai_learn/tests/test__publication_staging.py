"""The publication check stages its copy where the content guard accepts it."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from .. import _publication


def test_projected_tree_is_staged_without_a_symlinked_ancestor(tmp_path, monkeypatch):
    """
    macOS keeps the temp dir below ``/var``, a symlink to ``/private/var``.

    ``load_content_tree`` refuses a root with a symlinked ancestor, so the
    publication check must stage under the resolved temp root. Every
    ``publication_plan`` (and so every review bundle) failed there before.
    """
    real = tmp_path / "real-tmp"
    real.mkdir()
    link = tmp_path / "link-tmp"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this platform cannot create a directory symlink here")
    seen = []

    def load(root):
        seen.append(root)
        assert (root / "topics" / "a.json").read_bytes() == b"{}"
        return "tree"

    monkeypatch.setattr(tempfile, "tempdir", str(link))
    monkeypatch.setattr(_publication, "load_content_tree", load)
    assert _publication._validate_projected_tree({Path("topics/a.json"): b"{}"}) == "tree"
    (root,) = seen
    assert not root.is_symlink() and not any(parent.is_symlink() for parent in root.parents)
    assert list(real.iterdir()) == []  # the staging directory is removed again
