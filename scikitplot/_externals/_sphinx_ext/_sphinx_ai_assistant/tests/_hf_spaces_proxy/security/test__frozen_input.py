"""Tests for ``security._frozen_input.frozen_copy``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ...._hf_spaces_proxy.security import _frozen_input as mod


class Refused(Exception):
    pass


def _fail(code: str) -> None:
    raise Refused(code)


def _tree(root: Path) -> Path:
    (root / "sub").mkdir(parents=True)
    (root / "a.json").write_bytes(b'{"a": 1}')
    (root / "sub" / "b.json").write_bytes(b"[]")
    return root


def _files(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_the_copy_has_the_same_name_layout_and_bytes(tmp_path: Path) -> None:
    src = _tree(tmp_path / "run")
    with mod.frozen_copy(src, fail=_fail, code="X") as copy:
        assert copy.name == "run" and copy != src
        assert _files(copy) == _files(src)
        assert {p.name for p in copy.iterdir()} == {"a.json", "sub"}


def test_a_change_to_the_source_does_not_reach_the_copy(tmp_path: Path) -> None:
    src = _tree(tmp_path / "run")
    with mod.frozen_copy(src, fail=_fail, code="X") as copy:
        (src / "a.json").write_bytes(b'{"a": 2}')
        (src / "new.json").write_bytes(b"{}")
        assert (copy / "a.json").read_bytes() == b'{"a": 1}'
        assert not (copy / "new.json").exists()


def test_the_copy_is_private_and_removed_afterwards(tmp_path: Path) -> None:
    src = _tree(tmp_path / "run")
    with mod.frozen_copy(src, fail=_fail, code="X") as copy:
        if os.name == "posix":
            assert copy.parent.stat().st_mode & 0o077 == 0
    assert not copy.parent.exists()


def test_the_copy_is_removed_when_the_gate_fails(tmp_path: Path) -> None:
    src = _tree(tmp_path / "run")
    with pytest.raises(Refused):
        with mod.frozen_copy(src, fail=_fail, code="X") as copy:
            _fail("GATE")
    assert not copy.parent.exists()


@pytest.mark.parametrize("kind", ["missing", "file", "link"])
def test_the_source_must_be_a_real_directory(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "x"
    if kind == "file":
        target.write_text("x", encoding="utf-8")
    elif kind == "link":
        (tmp_path / "real").mkdir()
        try:
            target.symlink_to(tmp_path / "real", target_is_directory=True)
        except OSError:
            pytest.skip("no symlinks here")
    with pytest.raises(Refused, match="^X_INVALID$"):
        with mod.frozen_copy(target, fail=_fail, code="X"):
            pass


@pytest.mark.parametrize("what", ["file", "dir"])
def test_a_link_inside_is_refused_not_followed(tmp_path: Path, what: str) -> None:
    src = _tree(tmp_path / "run")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("s", encoding="utf-8")
    try:
        if what == "file":
            (src / "l.json").symlink_to(outside / "secret")
        else:
            (src / "ldir").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("no symlinks here")
    with pytest.raises(Refused, match="^X_INVALID$"):
        with mod.frozen_copy(src, fail=_fail, code="X"):
            pass


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
def test_a_special_file_is_refused(tmp_path: Path) -> None:
    src = _tree(tmp_path / "run")
    os.mkfifo(src / "pipe")
    with pytest.raises(Refused, match="^X_INVALID$"):
        with mod.frozen_copy(src, fail=_fail, code="X"):
            pass


def test_limits_bound_a_hostile_directory(tmp_path: Path) -> None:
    src = _tree(tmp_path / "run")
    with pytest.raises(Refused, match="^X_TOO_LARGE$"):
        with mod.frozen_copy(src, fail=_fail, code="X", max_files=1):
            pass
    with pytest.raises(Refused, match="^X_TOO_LARGE$"):
        with mod.frozen_copy(src, fail=_fail, code="X", max_bytes=9):
            pass
    with mod.frozen_copy(src, fail=_fail, code="X", max_files=2, max_bytes=10):
        pass
    with pytest.raises(ValueError):
        with mod.frozen_copy(src, fail=_fail, code="X", max_files=0):
            pass


def test_a_fail_that_returns_still_stops(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="fail\\(\\) returned"):
        with mod.frozen_copy(tmp_path / "missing", fail=lambda code: None, code="X"):
            pass
