"""Tests for scikitplot.datasets._data_loader: archive, upload and database dispatch."""

from __future__ import annotations

import io
import logging
import os
import sqlite3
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
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (a INTEGER, b TEXT)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, "x"), (2, "y")])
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
    assert len(seen) == 1 and not os.path.exists(seen[0])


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
    assert calls[0]["query"] == dl.DEFAULT_QUERY and meta["query"] == dl.DEFAULT_QUERY


def test_a_non_database_file_reports_no_query(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a\n1\n", encoding="utf-8")
    assert dl.load_data_meta(path)["query"] is False


def test_clean_sql_still_refuses_a_non_string():
    with pytest.raises(TypeError):
        dl.clean_sql(None)
