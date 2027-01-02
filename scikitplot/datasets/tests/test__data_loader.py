"""Tests for scikitplot.datasets._data_loader: archive, upload and database dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import logging
import os
import sqlite3
import subprocess
import sys
import zipfile

import pytest

from .. import _data_loader as dl

pd = pytest.importorskip("pandas")


class _Upload(io.BytesIO):
    """A file-like upload: bytes plus the ``name`` a web framework gives it."""

    def __init__(self, data: bytes, name: str) -> None:
        super().__init__(data)
        self.name = name


@pytest.fixture
def sqlite_db(tmp_path):
    path = tmp_path / "data.db"
    # ``with connect()`` ends only the transaction; the file would stay open.
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t (a INTEGER, b TEXT)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, "x"), (2, "y")])
        conn.commit()
    return path


def test_zip_input_reads_the_member_not_the_archive(tmp_path):
    # DSET-ZIP-001: the member stream was discarded and the archive reopened.
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("folder/", "")
        zf.writestr("folder/data.csv", "a,b\n1,x\n")
    with dl.get_file_data(archive) as stream:
        assert stream.read() == b"a,b\n1,x\n"


def test_an_empty_zip_is_refused(tmp_path):
    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w"):
        pass
    with pytest.raises(ValueError, match="no files"):
        dl.get_file_data(archive)


def test_a_default_csv_upload_loads():
    # DSET-UPL-001: query=None reached clean_sql and every default upload failed.
    frame = dl.upload_handler(_Upload(b"a,b\n1,x\n2,y\n", "data.csv"), return_file=False, clean_tmp=True)
    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (2, 2)


def test_clean_tmp_keeps_a_returned_path():
    # DSET-UPL-002: the returned path was deleted before the caller could use it.
    path = dl.upload_handler(_Upload(b"a\n1\n", "data.csv"), return_file=True, clean_tmp=True)
    try:
        assert os.path.exists(path)
    finally:
        os.remove(path)


def test_clean_tmp_removes_the_file_after_a_load(monkeypatch):
    seen = []

    def loader(path):
        seen.append(path)
        return "loaded"

    assert dl.upload_handler(_Upload(b"x", "data.bin"), return_file=False, clean_tmp=True, loader_func=loader) == "loaded"
    assert len(seen) == 1
    assert not os.path.exists(seen[0])


def test_a_failed_upload_is_logged_and_returns_none(caplog):
    def loader(path):
        raise ValueError("bad data")

    with caplog.at_level(logging.WARNING):
        assert dl.upload_handler(_Upload(b"x", "data.bin"), return_file=False, clean_tmp=True, loader_func=loader) is None
    assert "could not process 'data.bin': bad data" in caplog.text


def test_an_upload_needs_a_file_like_object():
    with pytest.raises(NotImplementedError):
        dl.upload_handler(b"just bytes")


def test_a_database_without_a_query_runs_the_default(sqlite_db):
    # DSET-DB-001: query=None reached clean_sql, so the default was unreachable.
    frame = dl.load_data(sqlite_db)
    assert frame.shape == (1, 1)
    assert frame.iloc[0, 0] == 1
    meta = dl.load_data_meta(sqlite_db)
    assert meta["query"] == dl.DEFAULT_QUERY


def test_a_database_query_is_cleaned_and_run(sqlite_db):
    query = "/* all rows */ SELECT a, b FROM t ORDER BY a; -- in order"
    meta = dl.load_data_meta(sqlite_db, query=query)
    assert meta["data"]["b"].tolist() == ["x", "y"]
    assert meta["query"] == dl.clean_sql(query)


def test_a_database_upload_without_a_query_runs_the_default(sqlite_db):
    frame = dl.upload_handler(_Upload(sqlite_db.read_bytes(), "data.db"), return_file=False, clean_tmp=True)
    assert frame.iloc[0, 0] == 1


def test_db_type_without_a_query_passes_the_default(monkeypatch):
    calls = []
    monkeypatch.setattr(dl, "load_sqlalchemy", lambda path, **kw: calls.append(kw) or pd.DataFrame())
    meta = dl.load_data_meta("postgresql://example", db_type="postgresql")
    assert calls[0]["query"] == dl.DEFAULT_QUERY
    assert meta["query"] == dl.DEFAULT_QUERY


def test_a_non_database_file_reports_no_query(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a\n1\n", encoding="utf-8")
    assert dl.load_data_meta(path)["query"] is False


def test_clean_sql_still_refuses_a_non_string():
    with pytest.raises(TypeError):
        dl.clean_sql(None)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT 1 -- note", "SELECT 1"),
        ("-- header\nSELECT 1\n\n", "SELECT 1"),
        ("SELECT '--keep' AS a -- note", "SELECT '--keep' AS a"),
        ("SELECT '/*keep*/' AS a /* drop */", "SELECT '/*keep*/' AS a"),
        ("SELECT 'it''s -- kept' AS a", "SELECT 'it''s -- kept' AS a"),
        ('SELECT 1 AS "--col"', 'SELECT 1 AS "--col"'),
        ("SELECT/*c*/1", "SELECT 1"),
        ("SELECT 1-/**/-1", "SELECT 1- -1"),
        ("/* multi\nline */\nSELECT 1", "SELECT 1"),
    ],
)
def test_clean_sql_removes_comments_outside_quoted_text(query, expected):
    # A comment marker inside quotes is text; the old line splitter cut it.
    assert dl.clean_sql(query) == expected
    assert dl.clean_sql(expected) == expected  # idempotent


def test_clean_sql_can_keep_comments():
    query = "  /*+ hint */ SELECT 1 -- note\n"
    assert dl.clean_sql(query, remove_comment=False) == "/*+ hint */ SELECT 1 -- note"


@pytest.mark.parametrize("query", ["", "   ", "-- only a comment", "/* only */"])
def test_clean_sql_refuses_an_empty_query(query):
    with pytest.raises(ValueError, match="empty"):
        dl.clean_sql(query)


def test_clean_sql_refuses_an_unterminated_block_comment():
    with pytest.raises(ValueError, match="Unterminated"):
        dl.clean_sql("SELECT 1 /* open")


def test_a_comment_marker_inside_a_value_survives_a_database_load(sqlite_db):
    meta = dl.load_data_meta(sqlite_db, query="SELECT '--x' AS v -- note")
    assert meta["data"]["v"].tolist() == ["--x"]
    assert meta["query"] == "SELECT '--x' AS v"


def test_remove_comment_false_runs_the_query_as_given(sqlite_db):
    query = "SELECT a FROM t ORDER BY a -- in order"
    meta = dl.load_data_meta(sqlite_db, query=query, remove_comment=False)
    assert meta["data"]["a"].tolist() == [1, 2]
    assert meta["query"] == query


def test_db_type_forwards_remove_comment(monkeypatch):
    calls = []
    monkeypatch.setattr(dl, "load_sqlalchemy", lambda path, **kw: calls.append(kw) or pd.DataFrame())
    dl.load_data_meta("postgresql://example", db_type="postgresql", query="SELECT 1 -- x", remove_comment=False)
    assert calls[0]["query"] == "SELECT 1 -- x"
    assert calls[0]["remove_comment"] is False


def test_upload_handler_forwards_remove_comment(monkeypatch):
    calls = []
    monkeypatch.setattr(dl, "load_data", lambda path, **kw: calls.append(kw) or "loaded")
    upload = _Upload(b"x", "data.db")
    assert dl.upload_handler(upload, return_file=False, clean_tmp=True, query="SELECT 1", remove_comment=False) == "loaded"
    assert calls == [{"query": "SELECT 1", "remove_comment": False}]


def test_a_sqlite3_file_records_its_query(tmp_path, sqlite_db):
    path = tmp_path / "data.sqlite3"
    path.write_bytes(sqlite_db.read_bytes())
    assert dl.load_data_meta(path)["query"] == dl.DEFAULT_QUERY


SPECIAL_NAMES = ["a b.db", "a%20b.db", "a#b.db", "a@b.db", "\u00fc\u5bc6.db"] + ([] if os.name == "nt" else ["a?b.db", "a?mode=ro.db"])


@pytest.fixture(params=SPECIAL_NAMES, ids=ascii)
def special_db(request, tmp_path):
    path = tmp_path / request.param
    with contextlib.closing(sqlite3.connect(str(path))) as conn:
        conn.execute("CREATE TABLE t (a INTEGER)")
        conn.execute("INSERT INTO t VALUES (7)")
        conn.commit()
    return path


def test_sqlalchemy_opens_the_file_with_exactly_this_name(special_db):
    pytest.importorskip("sqlalchemy")
    frame = dl.load_sqlalchemy(str(special_db), db_type="sqlite", query="SELECT a FROM t")
    assert frame["a"].tolist() == [7]
    assert os.listdir(special_db.parent) == [special_db.name]  # no second, empty file


def test_async_sqlalchemy_opens_the_file_with_exactly_this_name(special_db):
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("aiosqlite")
    frame = asyncio.run(dl.async_load_sqlalchemy(str(special_db), db_type="sqlite", query="SELECT a FROM t"))
    assert frame["a"].tolist() == [7]
    assert os.listdir(special_db.parent) == [special_db.name]


def test_async_sqlalchemy_loads_the_part_that_it_needs(sqlite_db):
    """In a new process: another test may have imported ``sqlalchemy.ext.asyncio``."""
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("aiosqlite")
    code = (
        "import asyncio, sys; from scikitplot.datasets import _data_loader as dl; "
        "print(asyncio.run(dl.async_load_sqlalchemy(sys.argv[1], db_type='sqlite', query='SELECT COUNT(*) AS n FROM t'))['n'][0])"
    )
    out = subprocess.run([sys.executable, "-c", code, str(sqlite_db)], capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.stdout.split() == ["2"], out.stderr


def _run_async(path, **kwargs):
    return asyncio.run(dl.async_load_sqlalchemy(path, db_type="sqlite", **kwargs))


def _run_sync(path, **kwargs):
    return dl.load_sqlalchemy(path, db_type="sqlite", **kwargs)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs the list of open files of Linux")
@pytest.mark.parametrize("query", ["SELECT a FROM t", "SELECT a FROM no_such_table"], ids=["read", "refused"])
@pytest.mark.parametrize(
    ("load", "needs"),
    [(dl.load_sqlite, []), (_run_sync, ["sqlalchemy"]), (_run_async, ["sqlalchemy", "aiosqlite"])],
    ids=["sqlite3", "sqlalchemy", "async"],
)
def test_the_database_file_is_closed_after_reading(sqlite_db, load, needs, query):
    """An open file cannot be deleted on Windows, and the number of open files has a limit."""
    for name in needs:
        pytest.importorskip(name)
    gc.disable()  # the cleaning of Python would close it sooner or later and hide the fault
    try:
        with contextlib.suppress(Exception) if "no_such" in query else contextlib.nullcontext():
            load(str(sqlite_db), query=query)
        assert _times_open(sqlite_db) == 0
    finally:
        gc.enable()


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs the list of open files of Linux")
def test_a_look_at_the_tables_closes_a_file_that_is_no_database(tmp_path, sqlite_db):
    other = tmp_path / "text.db"
    other.write_text("no database, only some words " * 50, encoding="utf-8")
    gc.disable()
    try:
        assert dl.preview_sqlite_tables(other) == []
        assert dl.preview_sqlite_tables(sqlite_db) != []
        assert (_times_open(other), _times_open(sqlite_db)) == (0, 0)
    finally:
        gc.enable()


def _times_open(path):
    links = []
    for entry in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):  # the handle of this very list is gone again
            links.append(os.readlink(f"/proc/self/fd/{entry}"))
    return links.count(os.path.realpath(path))
