"""Tests for the maintainer script that refreshes ``_space/_page_feedback``."""

from __future__ import annotations

import filecmp
from pathlib import Path

from ....._hf_spaces_proxy._space._utils import sync_page_feedback_runtime as mod
from ...._paths import RUNTIME_ROOT, STACK_ROOT

SPHINX_EXT = STACK_ROOT
SPACE = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space"


def test_the_script_reads_the_authoritative_backend() -> None:
    assert mod.SOURCE == SPHINX_EXT / "_sphinx_feedback"
    assert (mod.SOURCE / "__init__.py").is_file()


def test_the_script_writes_the_mirror_the_image_ships() -> None:
    assert mod.DEST == SPACE / "_page_feedback"


def test_a_sync_reproduces_the_committed_mirror(tmp_path: Path) -> None:
    mod.sync(dest=tmp_path)
    names = [*mod.TOP_LEVEL_FILES, *(f"_service/{n}" for n in mod.SERVICE_FILES)]
    match, mismatch, errors = filecmp.cmpfiles(tmp_path, mod.DEST, names, shallow=False)
    assert (mismatch, errors) == ([], [])
    assert sorted(match) == sorted(names)
