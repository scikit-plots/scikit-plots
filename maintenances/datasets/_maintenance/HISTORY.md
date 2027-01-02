# History

2026-09-12: first dedicated datasets maintenance campaign. No runtime files were changed.

2026-12-05: PR 1111 fixed DSET-ZIP-001, DSET-UPL-001, DSET-UPL-002, DSET-DB-001, DSET-CLI-001 and DSET-TEST-001 (DSET-TIPS-001 was already fixed). The runtime changed on purpose and the fingerprint was re-recorded. `check_contract.py --update` now records fingerprint drift on its own instead of refusing it, and reports the state after the write. Release stays BLOCKED until the optional-backend integration runs. The same PR added `remove_comment` to `clean_sql` and the SQL loaders (replacing `remove_inline_comments`) and made comment removal skip quoted text.

2027-01-02: PR 1632 opens SQLite and DuckDB files with exactly the name that it gets (`_file_engine_url`). Main had read `?` as the begin of the options and, with SQLAlchemy 2.1, `%20` as a space. Tried with SQLAlchemy 1.4.54, 2.0.59 and 2.1.10.

2027-01-02: PR 1633 closes the database file in all loaders (`load_sqlite`, `load_sqlalchemy`, `async_load_sqlalchemy`, `preview_sqlite_tables`). The tests read the list of open files of Linux, with the garbage collector off.
