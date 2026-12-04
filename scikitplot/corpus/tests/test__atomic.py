# corpus/tests/test__atomic.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Atomic publication primitive gate (CORPUS-TMP-001)
==================================================

``scikitplot.corpus._atomic`` is the single publish primitive that every
cache/export/storage writer funnels through instead of rolling its own
predictable ``path + ".tmp"`` scheme. These are the permanent regressions:
unique staging temps, durable + atomic publish, failure cleanup, and — the
finding's exit criterion — a concurrent-publication stress test that must leave
exactly one complete payload and no orphan temporary files.

Run with::

    pytest scikitplot/corpus/tests/test__atomic.py -v
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
import stat
import errno
import logging
import time

import pytest

from .. import _atomic
from .._atomic import atomic_write_bytes, atomic_write_path

logger = _atomic.logger  # logging.getLogger(_atomic.__name__)


#: Publishers that race for one target, the size of each payload (large
#: enough that writes overlap once every publisher starts at the same time),
#: and how many races one test runs (a torn write shows in most races, not
#: all).
_PUBLISHERS, _PAYLOAD_BYTES, _RACES = 8, 65536, 4
#: Seconds the parent waits for every publisher to start (a forkserver or
#: spawn child imports this module and scikitplot first: slow on a loaded
#: CI runner). The parent releases every publisher once all have started,
#: or when it gives up, so a publisher's own wait is only a safety net
#: longer than that: no timing in the test depends on start-up speed.
_READY_TIMEOUT = 600.0
_RELEASE_SAFETY = _READY_TIMEOUT + 60.0


# Top-level so multiprocessing can pickle it under spawn or forkserver.
def _publish_together(ready, go, target, payload) -> None:
    ready.release()  # imported and in position
    if not go.wait(timeout=_RELEASE_SAFETY):
        raise TimeoutError("publisher was never released")
    atomic_write_bytes(target, payload)


def _wait_until_ready(ready, procs, timeout: float) -> None:
    """Wait until every publisher has started; fail fast if one dies first."""
    deadline = time.monotonic() + timeout
    for count in range(len(procs)):
        while not ready.acquire(timeout=0.5):
            dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
            if dead:
                raise AssertionError(f"a publisher died before starting: exit codes {dead}")
            if time.monotonic() > deadline:
                raise AssertionError(f"{count} of {len(procs)} publishers started within {timeout} s")


class TestAtomicWriteBytes:
    def test_publishes_content(self, tmp_path: pathlib.Path) -> None:
        t = tmp_path / "out.bin"
        atomic_write_bytes(t, b"hello")
        assert t.read_bytes() == b"hello"

    def test_no_predictable_temp_left(self, tmp_path: pathlib.Path) -> None:
        t = tmp_path / "out.bin"
        atomic_write_bytes(t, b"data")
        assert list(tmp_path.glob("*.tmp")) == []
        assert not (tmp_path / "out.bin.tmp").exists()

    def test_atomic_overwrite(self, tmp_path: pathlib.Path) -> None:
        t = tmp_path / "out.bin"
        atomic_write_bytes(t, b"first")
        atomic_write_bytes(t, b"second-longer")
        assert t.read_bytes() == b"second-longer"

    def test_creates_parent_dirs(self, tmp_path: pathlib.Path) -> None:
        t = tmp_path / "a" / "b" / "c.bin"
        atomic_write_bytes(t, b"x")
        assert t.read_bytes() == b"x"


class TestAtomicWritePath:
    def test_writer_based_publish(self, tmp_path: pathlib.Path) -> None:
        t = tmp_path / "file.dat"
        atomic_write_path(t, lambda p: p.write_text("payload", encoding="utf-8"), suffix=".dat")
        assert t.read_text(encoding="utf-8") == "payload"

    def test_staging_suffix_is_used(self, tmp_path: pathlib.Path) -> None:
        seen: list[str] = []
        t = tmp_path / "f"
        atomic_write_path(t, lambda p: seen.append(p.suffix) or p.write_text("ok", encoding="utf-8"), suffix=".npy")
        assert seen == [".npy"]
        assert t.read_text(encoding="utf-8") == "ok"

    def test_failure_cleanup_and_reraise(self, tmp_path: pathlib.Path) -> None:
        t = tmp_path / "target.bin"

        def _boom(p: pathlib.Path) -> None:
            p.write_bytes(b"partial")
            raise RuntimeError("writer failed")

        with pytest.raises(RuntimeError):
            atomic_write_path(t, _boom)
        assert not t.exists()
        assert list(tmp_path.iterdir()) == []  # no orphan temp

    def test_a_writer_may_publish_a_directory(self, tmp_path: pathlib.Path) -> None:
        """The staging path can become a directory, which is then the target."""
        t = tmp_path / "generation"

        def _directory(p: pathlib.Path) -> None:
            p.unlink()
            p.mkdir()
            (p / "payload").write_text("ok", encoding="utf-8")

        atomic_write_path(t, _directory)
        assert (t / "payload").read_text(encoding="utf-8") == "ok"

    def test_a_directory_is_published_where_one_cannot_be_opened(
        self,
        tmp_path: pathlib.Path,
        monkeypatch,
        caplog: pytest.LogCaptureFixture,
        captured_logger,
    ) -> None:
        """
        Windows refuses to open a directory; that must not fail the publication.

        The refusal is a platform limit on *syncing* a directory, so it is
        reported as a durability downgrade. Treating the staged directory as a
        file made every artifact publication fail on Windows with
        "Permission denied".
        """
        real_open = os.open

        def _open(path, flags, *args, **kwargs):
            if os.path.isdir(path):
                raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", _open)
        t = tmp_path / "generation"

        def _directory(p: pathlib.Path) -> None:
            p.unlink()
            p.mkdir()
            (p / "payload").write_text("ok", encoding="utf-8")

        with captured_logger(
            logging.WARNING,
            logger.name,
        ):
            atomic_write_path(t, _directory)

        assert (t / "payload").read_text(encoding="utf-8") == "ok"
        assert any("durability downgraded" in r.getMessage() for r in caplog.records)

    def test_a_file_that_cannot_be_opened_to_sync_still_fails(
        self, tmp_path: pathlib.Path, monkeypatch
    ) -> None:
        """The tolerance is for directories only: a file's EACCES is a real failure."""
        real_open = os.open

        def _open(path, flags, *args, **kwargs):
            if str(path).endswith(".tmp") and flags == os.O_RDONLY:
                raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", _open)
        t = tmp_path / "file.bin"
        with pytest.raises(PermissionError):
            atomic_write_path(t, lambda p: p.write_bytes(b"x"))
        assert not t.exists()

    def test_unique_staging_names(self, tmp_path: pathlib.Path, monkeypatch) -> None:
        seen: list[str] = []
        orig = _atomic._create_staging_file

        def _spy(*a, **k):
            path = orig(*a, **k)
            seen.append(str(path))
            return path

        monkeypatch.setattr(_atomic, "_create_staging_file", _spy)
        t = tmp_path / "same.bin"
        atomic_write_bytes(t, b"a")
        atomic_write_bytes(t, b"b")
        assert len(seen) == 2 and seen[0] != seen[1]
        assert t.read_bytes() == b"b"


class TestConcurrentPublication:
    def test_contended_target_stays_consistent(self, tmp_path: pathlib.Path) -> None:
        target = tmp_path / "contended.bin"
        payloads = [bytes([i]) * _PAYLOAD_BYTES for i in range(_PUBLISHERS)]

        # Never fork this process: other tests in the same worker may have left
        # threads running, CPython 3.12+ warns on such a fork (an error under
        # this suite's filters, seen on 3.15) and the child can deadlock.
        # forkserver forks from a clean server process; spawn starts afresh.
        # Every publisher is released at once, so their writes overlap: with
        # a pool they started one by one and a torn write was never seen
        # (finding CX-10). Two phases, not one barrier: a barrier's timeout
        # also covered the slowest publisher's start-up, and broke on a
        # loaded runner before any write (CI run 47429989209).
        methods = mp.get_all_start_methods()
        ctx = mp.get_context("forkserver" if "forkserver" in methods else "spawn")
        for race in range(_RACES):
            ready, go = ctx.Semaphore(0), ctx.Event()
            procs = [
                ctx.Process(target=_publish_together, args=(ready, go, str(target), p))
                for p in payloads
            ]
            for proc in procs:
                proc.start()
            try:
                _wait_until_ready(ready, procs, _READY_TIMEOUT)
            finally:
                go.set()  # also lets every started publisher end if one failed
            for proc in procs:
                proc.join(timeout=_RELEASE_SAFETY)
            codes = [proc.exitcode for proc in procs]
            assert codes == [0] * _PUBLISHERS, (race, codes)
            # Exactly one publisher's full payload: never a mix or a partial write.
            assert target.read_bytes() in payloads, race
        # No orphan temporary files, only the published target remains.
        assert list(tmp_path.glob("*.tmp")) == []
        assert [p.name for p in tmp_path.iterdir()] == ["contended.bin"]


class TestRefusedReplace:
    """A replace that the platform refuses for an instant is repeated, bounded."""

    @pytest.fixture
    def refusals(self, monkeypatch):
        """Make ``os.replace`` refuse a set number of times; record the pauses."""
        state = {"refuse": 0, "calls": 0, "pauses": []}
        real = os.replace

        def replace(source, target):
            state["calls"] += 1
            if state["calls"] <= state["refuse"]:
                raise PermissionError(13, "Access is denied", str(source))
            return real(source, target)

        monkeypatch.setattr(os, "replace", replace)
        monkeypatch.setattr(time, "sleep", state["pauses"].append)
        return state

    def test_a_transient_refusal_is_repeated_where_the_platform_has_them(
        self, tmp_path, monkeypatch, refusals
    ):
        from .. import _atomic

        monkeypatch.setattr(_atomic, "_RETRY_REFUSED_REPLACE", True)
        refusals["refuse"] = 3
        target = tmp_path / "t.bin"
        _atomic.atomic_write_bytes(target, b"new")
        assert target.read_bytes() == b"new"
        assert refusals["calls"] == 4
        assert refusals["pauses"] == list(_atomic._REPLACE_PAUSES[:3])
        assert [p.name for p in tmp_path.iterdir()] == ["t.bin"]

    def test_a_lasting_refusal_is_raised_and_leaves_the_old_file(
        self, tmp_path, monkeypatch, refusals
    ):
        monkeypatch.setattr(_atomic, "_RETRY_REFUSED_REPLACE", True)
        target = tmp_path / "t.bin"
        target.write_bytes(b"old")
        refusals["refuse"] = 10**6
        with pytest.raises(PermissionError):
            _atomic.atomic_write_bytes(target, b"new")
        assert refusals["calls"] == len(_atomic._REPLACE_PAUSES) + 1
        assert target.read_bytes() == b"old"
        assert [p.name for p in tmp_path.iterdir()] == ["t.bin"]

    def test_no_repetition_where_the_platform_has_no_such_refusal(
        self, tmp_path, monkeypatch, refusals
    ):
        monkeypatch.setattr(_atomic, "_RETRY_REFUSED_REPLACE", False)
        refusals["refuse"] = 1
        with pytest.raises(PermissionError):
            _atomic.atomic_write_bytes(tmp_path / "t.bin", b"new")
        assert refusals["calls"] == 1 and refusals["pauses"] == []

    def test_another_error_is_never_repeated(self, tmp_path, monkeypatch):
        calls = []

        def replace(source, target):
            calls.append(source)
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(_atomic, "_RETRY_REFUSED_REPLACE", True)
        monkeypatch.setattr(os, "replace", replace)
        with pytest.raises(OSError, match="No space"):
            _atomic.atomic_write_bytes(tmp_path / "t.bin", b"new")
        assert len(calls) == 1

    def test_the_pauses_are_bounded(self):
        assert all(pause > 0 for pause in _atomic._REPLACE_PAUSES)
        assert sum(_atomic._REPLACE_PAUSES) <= 2.0



#: Modes under umask 022: a new file, a deliberately restricted file, a directory.
NEW_FILE_MODE = 0o644
RESTRICTED_MODE = 0o640
NEW_DIR_MODE = 0o755


@pytest.fixture
def umask_022():
    """Run with umask 022 and restore the caller's umask afterwards."""
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.mark.thread_unsafe  # the umask is process-wide
@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
class TestPermissions:
    """A published file has the mode a plain open() would give it."""

    def test_new_file_follows_the_umask(self, tmp_path: pathlib.Path, umask_022) -> None:
        target = atomic_write_bytes(tmp_path / "new.bin", b"x")
        assert stat.S_IMODE(target.stat().st_mode) == NEW_FILE_MODE

    def test_replaced_file_keeps_its_mode(self, tmp_path: pathlib.Path, umask_022) -> None:
        target = tmp_path / "kept.bin"
        target.write_bytes(b"old")
        target.chmod(RESTRICTED_MODE)
        atomic_write_bytes(target, b"new")
        assert stat.S_IMODE(target.stat().st_mode) == RESTRICTED_MODE
        assert target.read_bytes() == b"new"

    def test_directory_publication_is_unaffected(self, tmp_path: pathlib.Path, umask_022) -> None:
        def writer(staging: pathlib.Path) -> None:
            staging.unlink()
            staging.mkdir()
            (staging / "part").write_bytes(b"x")

        target = atomic_write_path(tmp_path / "artifact", writer)
        assert (target / "part").read_bytes() == b"x"
        assert stat.S_IMODE(target.stat().st_mode) == NEW_DIR_MODE
