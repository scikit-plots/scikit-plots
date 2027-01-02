# scikitplot/datasets/_data_loader.py
#
# pylint: disable=import-error
# pylint: disable=unused-import
# pylint: disable=unused-argument
# pylint: disable=no-name-in-module
# pylint: disable=import-outside-toplevel
# pylint: disable=broad-exception-caught
# pylint: disable=line-too-long
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
_dataset_loader.

- Unified pd.read_* read_auto and extensible data loading module.
"""

from __future__ import annotations

import asyncio  # noqa: F401
import contextlib
import io
import logging
import mimetypes
import os
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import pandas as pd

from .._compat.optional_deps import safe_import
from ._fetch import fetch_bytes
from ._trust import require_trusted, verify_sha256

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from typing import (  # noqa: F401
        IO,
        Callable,
        ClassVar,
        ModuleType,
        Optional,
        TypeVar,
        Union,
    )

    pandas = pd


# ---------------------- Helpers ----------------------
def detect_file_type(
    url_or_path,
    strict: bool = True,
) -> tuple[str | None, str | None]:
    """
    Python is used to guess the MIME type of a file.

    Based on its filename or URL, particularly its extension.
    - No extension	Returns (None, None)
    - mimetypes.guess_type("data/file.csv")
    - mimetypes.guess_type("https://example.com/file.csv")
    - # Output: ('text/csv', None)
    """
    # Uploaded file like streamlit
    if hasattr(url_or_path, "name"):
        mime_type, _ = mimetypes.guess_type(url_or_path.name)
    else:
        mime_type, _ = mimetypes.guess_type(url_or_path)
    logger.info(f"detect_file_type: {mime_type}")
    return mime_type  # e.g., 'text/csv', 'application/vnd.ms-excel'


def get_extension(file_name: str) -> str:
    """Extract the lowercase file extension."""
    # Uploaded file like streamlit
    # if hasattr(file_name, "name"):
    file_name = getattr(file_name, "name", file_name)
    # extension = file_name.name.split(".")[-1].lower()
    # extension = Path(file_name).suffix.lower()
    # List of all suffixes (e.g., ['.csv', '.gz'])
    extension = Path(file_name).suffixes
    # Single extension types
    extension = "".join(extension).lower()
    logger.info(f"get_extension: {extension}")
    return extension


def is_url(path: str) -> bool:
    """Check if the provided path is a URL."""
    # Determine if the given path is a URL
    try:
        result = urlparse(str(path))
        return result.scheme in ("http", "https")
    except Exception:  # noqa: BLE001
        return False


def get_file_from_zip(path):
    """get_file_from_zip."""
    # Handle zip archive: try extracting the first supported file
    with zipfile.ZipFile(path, "r") as zip_ref:
        file_list = [f for f in zip_ref.namelist() if not f.endswith("/")]
        if not file_list:
            raise ValueError("Zip archive contains no files")
        # TODO: Add logic for selection or default to first supported
        # Extract and return a file-like object
        return zip_ref.open(file_list[0])


def get_file_data(
    path: str | Path | io.BytesIO,
    compression: str | None = None,
    *,
    timeout: float | None = None,
    max_bytes: int | None = None,
):
    """
    Retrieve a file-like object based on file path, URL, or stream.

    Parameters
    ----------
    path : str | Path | BytesIO
        File path, URL, or byte stream.
    compression : Optional[str]
        Compression type.
    timeout : float or None, default None
        For a URL: seconds for the connection and for each read (``None``:
        :data:`~._fetch.DEFAULT_TIMEOUT`).
    max_bytes : int or None, default None
        For a URL: largest response read (``None``:
        :data:`~._fetch.DEFAULT_MAX_BYTES`).

    Returns
    -------
    File-like object.
    """
    # Retrieve file-like object based on file type or URL
    if is_url(path):
        # Bounded: a time limit, a byte limit, the response closed.
        return io.BytesIO(fetch_bytes(str(path), timeout=timeout, max_bytes=max_bytes))
    elif isinstance(path, io.BytesIO):  # noqa: RET505
        # Already a byte stream
        return path
    elif str(path).endswith(".gz"):
        return safe_import("gzip").open(path, "rb")
    elif str(path).endswith(".bz2"):
        return safe_import("bz2").open(path, "rb")
    elif str(path).endswith(".zip"):
        return get_file_from_zip(path)  # the first member, as a stream
    # Default binary open
    return open(path, "rb")  # noqa: PTH123


# ---------------------- Unified Loader ----------------------


def load_file_by_extension(file_obj, extension: str, **kwargs):
    """Generalized loader dispatcher based on file extension."""
    try:
        return default_loader(file_obj, extension, **kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load file with extension {extension}: {e}"
        ) from e


def load_stream_or_path(source, extension: str, **kwargs):
    """Load data from a stream, path, or uploaded file."""
    file_obj = (
        get_file_data(source)
        if isinstance(source, (str, Path)) and not is_url(source)
        else (
            io.BytesIO(source.read())  # like Streamlit uploads
            if hasattr(source, "read")
            else source
        )
    )
    try:
        return load_file_by_extension(file_obj, extension, **kwargs)
    finally:
        # Close what this function opened, also when the loader refuses.
        if file_obj is not source and hasattr(file_obj, "close"):
            file_obj.close()


def load_uploaded_file(uploaded_file, **kwargs):
    """
    Load supported file types from Streamlit uploaded file.

    Parameters
    ----------
    uploaded_file : UploadedFile
        File uploaded via Streamlit.
    **kwargs
        Passed to the loader; ``trusted=True`` (and optionally
        ``expected_sha256=``) is required for pickle-family files.

    Returns
    -------
    pd.DataFrame or object: Loaded content.
    """
    ext = get_extension(uploaded_file.name)
    return load_stream_or_path(uploaded_file, ext, **kwargs)


def load_file_from_path(file_path, **kwargs):
    """
    Load supported file types from a local file path.

    Parameters
    ----------
    file_path : str
        Path to the file.
    **kwargs
        Passed to the loader; ``trusted=True`` (and optionally
        ``expected_sha256=``) is required for pickle-family files.

    Returns
    -------
    pd.DataFrame or object: Loaded content.
    """
    ext = get_extension(file_path)
    return load_stream_or_path(file_path, ext, **kwargs)


def load_file_from_url(url, **kwargs):
    """
    Load a file from a URL. Supports CSV, Parquet, Pickle, Excel.

    Parameters
    ----------
    url : str
        URL to the file.
    **kwargs
        Passed to the loader; ``trusted=True`` (and optionally
        ``expected_sha256=``) is required for pickle-family files.

    Returns
    -------
    pd.DataFrame or object: Loaded content.
    """
    ext = "." + url.lower().split("?")[0].split(".")[-1]
    return load_stream_or_path(url, ext, **kwargs)


# ---------------------- File Loaders ----------------------


def default_loader(file_like, extension, **kwargs):
    """Load data from a file-like object based on its extension."""
    if extension in EXTENSION_LOADERS:
        return EXTENSION_LOADERS.get(extension)(file_like, **kwargs)
    raise ValueError(f"Unsupported extension: {extension}")


# Simplified using safe_import and get_file_data
@contextlib.contextmanager
def _opened(path, fetch_options: dict):
    """Open *path* with :func:`get_file_data`; close what was opened here.

    A stream the caller passed in stays open: it is the caller's.
    """
    fh = get_file_data(path, **fetch_options)
    try:
        yield fh
    finally:
        if fh is not path:
            fh.close()


def _fetch_options(kwargs: dict) -> dict:
    """Take the download limits (``timeout``, ``max_bytes``) out of a loader's kwargs."""
    return {key: kwargs.pop(key) for key in ("timeout", "max_bytes") if key in kwargs}


def make_loader(module, attr):
    """make_loader."""

    def loader(path, **kwargs):
        # The file is closed after reading, whatever the reader does with it.
        with _opened(path, _fetch_options(kwargs)) as data:
            # pylint: disable=unnecessary-dunder-call
            return safe_import(module).__getattribute__(attr)(data, **kwargs)

    return loader


# pandas
load_csv = make_loader("pandas", "read_csv")


def load_txt(path, **kwargs):
    """Load a tab-separated text file with pandas."""
    with _opened(path, _fetch_options(kwargs)) as data:
        return safe_import("pandas").read_csv(data, sep="\t", **kwargs)


load_parquet = make_loader("pandas", "read_parquet")
load_excel = make_loader("pandas", "read_excel")
load_json = make_loader("pandas", "read_json")
load_feather = make_loader("pandas", "read_feather")
# pickle and every format built on it: loading runs code from the file
# (see ``_trust.py``). Each loader takes ``trusted`` (must be True) and an
# optional ``expected_sha256`` from its keyword arguments, refuses before a
# byte is read when not trusted, and checks the digest of the bytes it
# read (a local file, a stream or a download alike) before deserialising.


def _read_trusted(fmt: str, path, kwargs: dict) -> bytes:
    """Gate a pickle-family load, then return the verified bytes."""
    trusted = kwargs.pop("trusted", False)
    expected_sha256 = kwargs.pop("expected_sha256", None)
    require_trusted(fmt, trusted, caller="load_data")
    fh = get_file_data(path, **_fetch_options(kwargs))
    try:
        data = fh.read()
    finally:
        if fh is not path:
            fh.close()
    verify_sha256(data, expected_sha256, caller="load_data")
    return data


def load_pickle(path, **kwargs):
    """Load a pickle file; needs ``trusted=True``."""
    data = _read_trusted("pickle", path, kwargs)
    return safe_import("pickle").loads(data)  # noqa: S301 - trust-gated


def load_joblib(path, **kwargs):
    """Load a joblib file; needs ``trusted=True``."""
    data = _read_trusted("joblib", path, kwargs)
    joblib = safe_import("joblib")
    return joblib.load(io.BytesIO(data), **kwargs)  # noqa: S301 - trust-gated


def load_cloudpickle(path, **kwargs):
    """Load a cloudpickle file; needs ``trusted=True``."""
    data = _read_trusted("cloudpickle", path, kwargs)
    return safe_import("cloudpickle").loads(data)  # noqa: S301 - trust-gated


def load_pandas_pickle(path, **kwargs):
    """Load a pandas pickle (``read_pickle``); needs ``trusted=True``."""
    data = _read_trusted("pandas-pickle", path, kwargs)
    return safe_import("pandas").read_pickle(io.BytesIO(data), **kwargs)


def load_numpy(path, **kwargs):
    """Load ``.npy``; ``allow_pickle=True`` loads objects and needs ``trusted=True``."""
    if kwargs.get("allow_pickle"):
        data = _read_trusted("pickle", path, kwargs)
        return safe_import("numpy").load(io.BytesIO(data), **kwargs)
    for key in ("allow_pickle", "trusted", "expected_sha256"):
        kwargs.pop(key, None)
    with _opened(path, _fetch_options(kwargs)) as data:
        return safe_import("numpy").load(data, allow_pickle=False, **kwargs)


# ---------------------- Database Loaders ----------------------


#: The query a database loader runs when none is given.
DEFAULT_QUERY = "SELECT 1;"


def _clean_query(query: str | None, remove_comment: bool = True) -> str:
    """Return the SQL to run: :data:`DEFAULT_QUERY` for ``None``, else ``clean_sql(query)``."""
    if query is None:
        return DEFAULT_QUERY
    return clean_sql(query, remove_comment=remove_comment)


def _strip_sql_comments(query: str) -> str:
    """Remove ``--`` and ``/* */`` comments outside quoted text (see :func:`clean_sql`)."""
    out = []
    i, n = 0, len(query)
    while i < n:
        ch = query[i]
        if ch in "'\"":
            # A quoted string or identifier; a doubled quote ('' or "") is an
            # escaped quote, so the scan just continues to the next closing one.
            end = query.find(ch, i + 1)
            while end != -1 and query.startswith(ch, end + 1):
                end = query.find(ch, end + 2)
            if end == -1:
                out.append(query[i:])  # unterminated: left for the database to report
                break
            out.append(query[i : end + 1])
            i = end + 1
        elif query.startswith("--", i):
            end = query.find("\n", i)
            i = n if end == -1 else end  # the newline itself is kept
        elif query.startswith("/*", i):
            end = query.find("*/", i + 2)
            if end == -1:
                raise ValueError(f"Unterminated /* comment at offset {i} in SQL query.")
            out.append(" ")  # a comment separates tokens, as in SQL itself
            i = end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def clean_sql(query: str, remove_comment: bool = True) -> str:
    """
    Prepare a SQL query for execution, optionally removing its comments.

    Parameters
    ----------
    query : str
        Raw SQL query string.
    remove_comment : bool, default True
        If True, remove ``--`` line comments and ``/* */`` block comments,
        then drop blank lines and trailing spaces. If False, the query is
        only stripped of surrounding whitespace and its comments are kept.

    Returns
    -------
    str
        The query to execute.

    Raises
    ------
    TypeError
        If ``query`` is not a string.
    ValueError
        If the query is empty (for example, comments only) or a ``/*``
        comment is never closed.

    Notes
    -----
    **User notes.** Text inside single quotes (strings) and double quotes
    (identifiers) is never treated as a comment, so ``'--'`` and ``'/*'``
    in a value are kept. A removed ``/* */`` comment becomes one space,
    so ``SELECT/*c*/1`` runs as ``SELECT 1``. Pass ``remove_comment=False``
    when the database needs a comment, such as an optimizer hint.

    **Developer notes.** The scan is a single left-to-right pass with no
    regular expression, so a comment marker inside quoted text cannot be
    mistaken for a comment. Cleaning is idempotent: cleaning a cleaned
    query returns it unchanged, so a loader may clean a query it was given
    already cleaned. Dialect extensions (``#`` comments in MySQL,
    dollar-quoted strings in PostgreSQL, nested block comments) are not
    recognised; pass ``remove_comment=False`` for them.

    Examples
    --------
    >>> from scikitplot.datasets._data_loader import clean_sql
    >>> clean_sql("SELECT '--keep' AS a -- note")
    "SELECT '--keep' AS a"
    >>> clean_sql("/*+ hint */ SELECT 1", remove_comment=False)
    '/*+ hint */ SELECT 1'
    """
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")
    if remove_comment:
        lines = (line.rstrip() for line in _strip_sql_comments(query).splitlines())
        query = "\n".join(line for line in lines if line.strip())
    query = query.strip()
    if not query:
        raise ValueError("SQL query is empty (nothing left to run).")
    return query


def load_duckdb(
    path: str | Path,
    query: str = DEFAULT_QUERY,
    remove_comment: bool = True,
    **kwargs,
):
    """
    Load data from a DuckDB database file 'path/to/file.db'.

    DuckDB Alternative (no SQLAlchemy).

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the DuckDB file, opened read-only.
    query : str, default DEFAULT_QUERY
        SQL query to execute.
    remove_comment : bool, default True
        Remove SQL comments before running the query; see :func:`clean_sql`.
    **kwargs : dict
        Passed to ``pandas.read_sql_query``.
    """
    duckdb = safe_import("duckdb")
    pd = safe_import("pandas")
    db_path = Path(path).expanduser().resolve()
    conn = duckdb.connect(database=str(db_path), read_only=True)
    try:
        return pd.read_sql_query(
            clean_sql(query, remove_comment=remove_comment), conn, **kwargs
        )
    finally:
        conn.close()


def load_sqlite(
    path: str | Path,
    query: str = DEFAULT_QUERY,
    remove_comment: bool = True,
    **kwargs,
):
    """
    load_sqlite 'path/to/file.db'.

    SQLite Alternative (no SQLAlchemy Needs `sqlite:///`).
    sqlite3 does NOT support remote (hosted) databases — it's strictly local file-based.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the SQLite file.
    query : str, default DEFAULT_QUERY
        SQL query to execute.
    remove_comment : bool, default True
        Remove SQL comments before running the query; see :func:`clean_sql`.
    **kwargs : dict
        Accepted for a uniform loader signature; not used.

    +----------------------------+---------------------------------------------------------------+
    | Connection string          | Meaning                                                       |
    +============================+===============================================================+
    | sqlite://                  | In-memory SQLite database (temporary, disappears when closed) |
    +----------------------------+---------------------------------------------------------------+
    | sqlite:///path.db          | SQLite DB stored at relative path ``path.db``                 |
    +----------------------------+---------------------------------------------------------------+
    | sqlite:////full/path.db    | SQLite DB stored at absolute path ``/full/path.db``           |
    +----------------------------+---------------------------------------------------------------+

    +---------------------+------------------------------------------+-----------------------------------------+
    | Function            | Purpose                                  | Allows DML/DDL (e.g., INSERT, DROP)     |
    +=====================+==========================================+=========================================+
    | pd.read_sql()       | General-purpose: SELECT, or even DDL/DML | ✅ (but not recommended for non-SELECT) |
    +---------------------+------------------------------------------+-----------------------------------------+
    | pd.read_sql_query() | Only for SELECT-type queries             | ❌ (raises error on non-SELECT)         |
    +---------------------+------------------------------------------+-----------------------------------------+
    """
    db_path = Path(path).expanduser().resolve()
    # ``with connect()`` of sqlite3 ends only the transaction and leaves the file open.
    with contextlib.closing(safe_import("sqlite3").connect(db_path)) as conn:
        return safe_import("pandas").read_sql_query(
            clean_sql(query, remove_comment=remove_comment), conn
        )


def preview_sqlite_tables(path):
    """preview_sqlite_tables 'path/to/file.db'."""
    db_path = Path(path).expanduser().resolve()
    try:
        with contextlib.closing(safe_import("sqlite3").connect(db_path)) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM sqlite_master WHERE type='table';")
            return [row[0] for row in cursor.fetchall()]
    except Exception:  # noqa: BLE001
        return []


def _file_engine_url(driver: str, path: str | Path):
    """
    Return the SQLAlchemy address of a local database file.

    Parameters
    ----------
    driver : str
        SQLAlchemy dialect and driver, such as ``"sqlite+aiosqlite"``.
    path : str or pathlib.Path
        The database file; ``~`` is the home folder.

    Returns
    -------
    sqlalchemy.engine.URL

    Notes
    -----
    The name goes into its own field. In the text of an address ``?`` begins the
    options, so ``sqlite:///a?b.db`` opens (and creates) a file ``a``, and some
    versions of SQLAlchemy also read ``%20`` as a space.
    """
    url = safe_import("sqlalchemy.engine").URL
    return url.create(driver, database=str(Path(path).expanduser().resolve()))


def load_sqlalchemy(
    path: str,
    db_type: str = "postgresql",
    query: str = DEFAULT_QUERY,
    remove_comment: bool = True,
    **kwargs,
) -> pandas.DataFrame:
    """
    Load data from a database using SQLAlchemy and return as a pandas DataFrame.

    Parameters
    ----------
    path : str
        Connection path or full URL depending on db_type.
        - For SQLite/DuckDB: path to database file.
        - For others: `user:pass@host:port/dbname`
    db_type : str
        One of: 'sqlite', 'postgresql', 'mysql', 'oracle', 'mssql', 'duckdb'.
    query : str
        SQL query to execute.
    remove_comment : bool, default True
        Remove SQL comments before running the query; see :func:`clean_sql`.
    **kwargs : dict
        Additional kwargs passed to pandas.read_sql().

    Returns
    -------
    pandas.DataFrame

    Notes
    -----
    +------------+---------------------------------------------------------------------------+
    | Database   | Connection URL format                                                     |
    +============+===========================================================================+
    | DuckDB     | duckdb:///path/to/file.duckdb                                             |
    +------------+---------------------------------------------------------------------------+
    | MSSQL      | mssql+pyodbc://user:pass@host/dbname?driver=ODBC+Driver+17+for+SQL+Server |
    +------------+---------------------------------------------------------------------------+
    | MySQL      | mysql+pymysql://user:pass@host/dbname                                     |
    +------------+---------------------------------------------------------------------------+
    | PostgreSQL | postgresql://user:pass@host:port/dbname                                   |
    +------------+---------------------------------------------------------------------------+
    | SQLite     | sqlite:///path/to/file.db                                                 |
    +------------+---------------------------------------------------------------------------+
    | Oracle     | oracle+cx_oracle://user:pass@host:port/dbname                             |
    +------------+---------------------------------------------------------------------------+

    +----------------------------+---------------------------------------------------------------+
    | Connection string          | Meaning                                                       |
    +============================+===============================================================+
    | sqlite://                  | In-memory SQLite database (temporary, disappears when closed) |
    +----------------------------+---------------------------------------------------------------+
    | sqlite:///path.db          | SQLite DB stored at relative path ``path.db``                 |
    +----------------------------+---------------------------------------------------------------+
    | sqlite:////full/path.db    | SQLite DB stored at absolute path ``/full/path.db``           |
    +----------------------------+---------------------------------------------------------------+

    - sqlite:///relative/path.db, sqlite:////absolute/path.db

    +---------------------+------------------------------------------+-----------------------------------------+
    | Function            | Purpose                                  | Allows DML/DDL (e.g., INSERT, DROP)     |
    +=====================+==========================================+=========================================+
    | pd.read_sql()       | General-purpose: SELECT, or even DDL/DML | ✅ (but not recommended for non-SELECT) |
    +---------------------+------------------------------------------+-----------------------------------------+
    | pd.read_sql_query() | Only for SELECT-type queries             | ❌ (raises error on non-SELECT)         |
    +---------------------+------------------------------------------+-----------------------------------------+


    Examples
    --------
    # SQLite
    load_sqlalchemy("data/mydb.sqlite", db_type="sqlite")

    # DuckDB
    load_sqlalchemy("data/mydb.duckdb", db_type="duckdb")

    # MSSQL
    load_sqlalchemy("user:pass@host/dbname?driver=ODBC+Driver+17+for+SQL+Server", db_type="mssql")

    # MySQL
    load_sqlalchemy("user:pass@localhost/mydb", db_type="mysql")

    # PostgreSQL
    load_sqlalchemy("user:pass@localhost:5432/mydb", db_type="postgresql")

    # Oracle
    load_sqlalchemy("user:pass@host:1521/orcl", db_type="oracle")
    """
    sa = safe_import("sqlalchemy")
    pd = safe_import("pandas")
    db_type = db_type.lower()
    engines = {
        "mssql": f"mssql+pyodbc://{path}",
        "mysql": f"mysql+pymysql://{path}",
        "postgresql": f"postgresql://{path}",
        "oracle": f"oracle+cx_oracle://{path}",
    }
    if db_type in ["duckdb", "sqlite"]:
        # Expand ~ and get absolute path
        # db_path = Path.home() / ".db" / path
        db_path = Path(path).expanduser().resolve()
        # Ensure ~/.db exists
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # Add new entries safely
        engines.update(
            {
                # sqlite:///relative/path.db
                # sqlite:////absolute/path.db
                "sqlite": _file_engine_url("sqlite", db_path),
                "duckdb": _file_engine_url("duckdb", db_path),
            }
        )
    if db_type not in engines:
        raise ValueError(f"Unsupported SQLAlchemy DB type: {db_type}")
    engine = sa.create_engine(engines[db_type])
    try:
        with engine.connect() as conn:
            # Read the SQL file or Query
            # Run and load into DataFrame a single SELECT statement.
            return pd.read_sql_query(
                clean_sql(query, remove_comment=remove_comment), conn
            )
            # conn.execute(sa.text(query))  # use `text()` to safely wrap SQL
            # conn.commit()
            # return None
    finally:
        # The engine keeps the connection for a next query, which never comes.
        engine.dispose()


async def async_load_sqlalchemy(
    path: str,
    db_type: str = "postgresql",
    query: str = DEFAULT_QUERY,
    remove_comment: bool = True,
) -> pandas.DataFrame:
    """
    Async version of load_sqlalchemy using SQLAlchemy 2.0 async engine.

    Parameters
    ----------
    path : str
        Connection path or full URL depending on db_type.
    db_type : str
        One of: 'sqlite', 'postgresql', 'mysql'.
    query : str
        SQL query to execute.
    remove_comment : bool, default True
        Remove SQL comments before running the query; see :func:`clean_sql`.

    Returns
    -------
    pd.DataFrame
    """
    sa = safe_import("sqlalchemy")
    sa_asyncio = safe_import("sqlalchemy.ext.asyncio")
    pd = safe_import("pandas")
    db_type = db_type.lower()

    if db_type == "sqlite":
        conn_str = _file_engine_url("sqlite+aiosqlite", path)
    elif db_type == "postgresql":
        conn_str = f"postgresql+asyncpg://{path}"
    elif db_type == "mysql":
        conn_str = f"mysql+aiomysql://{path}"
    else:
        raise ValueError(f"[async_load_sqlalchemy] Unsupported db_type: {db_type}")

    engine = sa_asyncio.create_async_engine(conn_str, future=True)

    try:
        async with engine.connect() as conn:
            result = await conn.execute(
                sa.text(clean_sql(query, remove_comment=remove_comment))
            )
            rows = result.fetchall()
            return pd.DataFrame(rows, columns=result.keys())
    finally:
        await engine.dispose()


# ---------------------- Handle an uploaded ----------------------


def upload_handler(  # ruff: ignore[PLR0917]
    file_obj,
    return_file: bool = True,
    clean_tmp: bool = False,
    loader_func: Callable[[str, str | None], dict[str, any]] | None = None,
    query: str | None = None,
    db_type: str | None = None,
    remove_comment: bool = True,
) -> dict[str, any] | str | None:
    """
    Handle an uploaded file object.

    - Writes it to a temporary file.
    - If `return_file=True`, immediately returns the temp file path.
    - If `return_file=False`, attempts to load data using `loader_func` or `load_data()`.

    Parameters
    ----------
    file_obj : file-like
        A file-like object with `.name` and `.read()` attributes.
    return_file : bool, default True
        If True, return path to the saved temp file immediately after writing.
    clean_tmp : bool, default False
        If True, deletes the temp file after loading (or a failed load). It
        has no effect when ``return_file=True``: the returned path must exist.
    loader_func : callable, optional
        Optional custom loader function.
        Fallbacks to `load_data()`.
    query : str, optional
        Query passed to the default loader `load_data()` (not to
        `loader_func()`); ``None`` lets a database loader run its default,
        :data:`DEFAULT_QUERY`, and is ignored for other files.
    db_type : str, optional
        Optional ext "sqlite" or "duckdb" default depends on `file_obj` extension.
    remove_comment : bool, default True
        Remove SQL comments from ``query`` before it runs; passed to
        :func:`load_data` (not to ``loader_func``). See :func:`clean_sql`.

    Returns
    -------
    dict
        If `return_file=False`, returns the result of the loader function.
    str
        If `return_file=True`, returns the path to the temp file.
    None
        If loading fails or invalid input is provided.
    """
    logger.info(f"upload_handler: {type(file_obj)}")
    logger.info(f"upload_handler: {file_obj!r}")
    if not (hasattr(file_obj, "name") and callable(getattr(file_obj, "read", None))):
        raise NotImplementedError(
            "Provided object is not a supported file-like object."
        )

    file_name = getattr(file_obj, "name", "uploaded_file")
    file_suffix = db_type or os.path.splitext(file_name)[-1] or ""  # noqa: PTH122

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp:
            tmp.write(file_obj.read())
            tmp.flush()
            tmp_path = tmp.name
            logger.info(f"upload_handler: {tmp_path}")

        if return_file:
            return tmp_path

        # If not returning the file, attempt to load
        if loader_func:
            result = loader_func(tmp_path)
        else:
            result = load_data(tmp_path, query=query, remove_comment=remove_comment)
        return result

    except Exception as exc:  # noqa: BLE001 - documented: a failed load returns None
        logger.warning("upload_handler: could not process %r: %s", file_name, exc)
        return tmp_path if return_file else None
    finally:
        # A returned path must exist, so clean_tmp applies only after loading.
        if clean_tmp and not return_file and tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------- Extension Dispatcher ----------------------

EXTENSION_LOADERS = {
    ".npy": load_numpy,
    # pandas
    ".zip": load_csv,  # assume zipped CSV as a fallback
    ".csv": load_csv,
    ".txt": load_txt,
    ".parquet": load_parquet,
    ".xls": load_excel,
    ".xlsx": load_excel,
    ".json": load_json,
    ".feather": load_feather,
    ".pd.pkl": load_pandas_pickle,
    ".pandas.pkl": load_pandas_pickle,
    # pickle
    ".pkl": load_pickle,
    ".pickle": load_pickle,
    ".joblib": load_joblib,
    ".cloudpkl": load_cloudpickle,
    ".cloudpickle": load_cloudpickle,
    # Upload Database fetch sql query
    ".db": load_sqlite,  # just path db
    ".sqlite": load_sqlite,  # just path db
    ".sqlite3": load_sqlite,  # just path db
    ".duckdb": load_duckdb,  # just path db
    # Connect Database fetch sql query
    ".oracle.sql": lambda path, **kwargs: load_sqlalchemy(
        path, db_type="oracle", **kwargs
    ),
    ".mysql.sql": lambda path, **kwargs: load_sqlalchemy(
        path, db_type="mysql", **kwargs
    ),
    ".postgres.sql": lambda path, **kwargs: load_sqlalchemy(
        path, db_type="postgresql", **kwargs
    ),
}

# ---------------------- Extension API ----------------------


def register_loader(extension: str, func, override: bool = False):
    """register_loader."""
    # Allow user to register custom loader functions
    ext = extension.lower()
    if ext in EXTENSION_LOADERS and not override:
        raise ValueError(
            f"Loader for '{ext}' already exists. Use override=True to overwrite."
        )
    EXTENSION_LOADERS[ext] = func


def get_loader_by_ext(ext: str) -> Callable:
    """get_loader_by_ext."""
    return EXTENSION_LOADERS.get(
        ext.lower(),
        lambda path, **kwargs: load_stream_or_path(path, ext, **kwargs),
    )


# ---------------------- load_data ----------------------


_DATABASE_EXTENSIONS = (".db", ".sqlite", ".sqlite3", ".duckdb")


def load_data_meta(
    path: str | Path,
    extension: str | None = None,
    upload_type: str | None = None,
    db_type: str | None = None,
    query: str | None = None,
    *,
    remove_comment: bool = True,
    **kwargs,
) -> dict:
    """
    Load data from a path, URL, upload or database, with a record of the load.

    Parameters
    ----------
    path : str or pathlib.Path
        File path, URL, upload, or connection path when ``db_type`` is set.
    extension : str, optional
        Extension that picks the loader; inferred from ``path`` when None.
    upload_type : str, optional
        If set, ``path`` is an uploaded file object saved through
        :func:`upload_handler` first.
    db_type : str, optional
        Database type for :func:`load_sqlalchemy`; ``path`` is then a
        connection path.
    query : str, optional
        SQL query for a database source. None runs :data:`DEFAULT_QUERY`.
        Ignored for other files.
    remove_comment : bool, default True
        Remove SQL comments from ``query`` before it runs; see
        :func:`clean_sql`. Ignored for other files.
    **kwargs : dict
        Passed to the loader.

    Returns
    -------
    dict
        ``data``, ``shape``, ``source``, ``is_url``, ``type``, and ``query``:
        the SQL that ran for a database source, else False.

    Notes
    -----
    **Developer notes.** The query is cleaned once here, so the record shows
    the SQL that ran; the database loader receives it with the same
    ``remove_comment``, and cleaning is idempotent. A loader registered for
    a database extension must accept ``query`` and ``remove_comment``.
    """
    logger.info(f"load_data: {type(path)}")
    logger.info(f"load_data: {path!r}")
    sql = False  # recorded for non-database sources
    if db_type:
        sql = _clean_query(query, remove_comment)
        data = load_sqlalchemy(
            str(path).strip(),
            db_type=db_type,
            query=sql,
            remove_comment=remove_comment,
            **kwargs,
        )
    else:
        if upload_type:
            path = upload_handler(path)
        ext = extension or get_extension(path)
        # Normalize ext
        ext = "." + ext.lower().lstrip(".")
        loader = get_loader_by_ext(ext)
        if ext in _DATABASE_EXTENSIONS:
            sql = _clean_query(query, remove_comment)
            data = loader(path, query=sql, remove_comment=remove_comment, **kwargs)
        else:
            data = loader(path, **kwargs)
    return {
        "data": data,
        "shape": getattr(data, "shape", None),
        "source": str(path),
        "is_url": is_url(path),
        "type": db_type or ext,
        "query": sql,
    }


def load_data(
    path: str | Path,
    extension: str | None = None,
    upload_type: str | None = None,
    db_type: str | None = None,
    query: str | None = None,
    *,
    remove_comment: bool = True,
    **kwargs,
) -> pandas.DataFrame:
    """
    Load data from a path, URL, upload or database.

    Parameters are those of :func:`load_data_meta`, which this calls.

    Returns
    -------
    pandas.DataFrame or object
        The loaded data.
    """
    return load_data_meta(
        path,
        extension=extension,
        upload_type=upload_type,
        db_type=db_type,
        query=query,
        remove_comment=remove_comment,
        **kwargs,
    ).get("data", pd.DataFrame())
