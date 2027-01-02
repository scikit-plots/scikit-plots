# Portability

Categories: Portability, Subprocess, Messages, Files, Async, Typing

Rules keep the global number they were given; a new rule takes the next
free number (see [`../SKILL.md`](../SKILL.md)).

### Rule 18: Portability - emulate the other platform's condition before calling a failure "theirs"
- **When:** a failure appears only on macOS or Windows CI.
- **Then:** name the condition that differs (temporary directory behind a symbolic link, a config value that is already the "changed" value, a type of another size) and create it on Linux: `TMPDIR` pointing at a symlink, a preset `sysconfig` value, the same byte size with another type.
- **Verified by:** the failure is reproduced on Linux before the fix and gone after.
- **Added:** 2026-10-07. Root cause of the habit: the macOS int8/float128 failure looked untestable here; the differing condition was only "the float is 8 bytes", which int8 with float64 has on every platform.

### Rule 24: Portability - text is read and written with a named encoding
- **When:** `read_text`, `write_text` or `open` in text mode is written, in code or in a test.
- **Then:** pass `encoding="utf-8"` (or the encoding the format defines).
- **Verified by:** the harness row "text is read and written with a named encoding" (`verify._implicit_encodings`), which fails with file and line.
- **Added:** 2026-10-07. Root cause: the locale's encoding is UTF-8 on the machines the code was written on and cp1252 on the Windows runner; 831 lines relied on it.

### Rule 25: Portability - a mapped file pins itself and its directory on Windows
- **When:** code replaces, truncates, renames or removes a file, or a directory with files in it, that the same process may have memory-mapped.
- **Then:** release the mapping first, do the operation, map again; keep what is needed to restore the previous state if the operation fails. Give the order a compile-time or test-time switch so that it runs where the tests run.
- **Verified by:** `test_bundle_directory.py` (the rule applied by a fixture on any platform); a Linux build with `-DANNOY_SHRINK_REQUIRES_UNMAP=1 -DANNOY_REPLACE_REQUIRES_UNMAP=1` passing both annoy suites.
- **Added:** 2026-10-07. Root cause: POSIX allows all four operations on a mapped file, so the order was never a question on the platforms the code ran on.

### Rule 38: Portability - what is compared byte for byte is written as bytes
- **When:** a test fixture, a generated file that is committed, or a copy of a source file is written and something later compares its bytes, its lines or a digest of it.
- **Then:** write it with `write_bytes(text.encode("utf-8"))` (or `open(..., newline="")`). Text mode ends every line with CRLF on Windows.
- **Verified by:** the suite under the `nl` switch of the emulation (CRLF for every text-mode write) names no test; `test_compiling_twice_writes_the_same_bytes`.
- **Added:** 2026-10-07. Root cause: `Path.write_text` was used as "write this string"; on Windows it wrote another file. 29 mutation tests, 4 cleanprompt tests and one generated file (`_compiled.json`) depended on it.

### Rule 45: Portability - a pipe read as text names its encoding
- **When:** `subprocess.run` / `Popen` is called with `text=True` (or `universal_newlines`) and the child is not a Python that shares the parent's locale by construction (Node, git, a compiler).
- **Then:** pass `encoding="utf-8"` (and `errors="replace"` where the output is only searched or shown). Without it Windows reads cp1252; one undecodable byte stops the reader thread and `stdout` is `None`.
- **Verified by:** the suite under the `enc` switch (cp1252 as the default) names no test; an AST count of calls with `text=True` and no `encoding` is recorded in the task notes.
- **Added:** 2026-10-08. Root cause: Rule 24 (text with a named encoding) was applied to files and not to pipes. Repeat occurrence of Rule 24.

### Rule 46: Messages - a path in a message is written in POSIX form
- **When:** an error or log message names a path relative to a build or data directory.
- **Then:** format it with `as_posix()`; tests compare against a literal with `/`. `str(path)` and `os.path.join` in an expected message make the message a property of the machine.
- **Verified by:** `test_verify_lists_stale_pages_relative_and_sorted` and `test_final_collection_asset_integrity_fails_closed_on_stale_output` expect the same literal form.
- **Added:** 2026-10-08. Root cause: two tests of one message disagreed (one `/`, one `os.path.join`); on Linux both passed, on Windows only one could.

### Rule 74: Async - no `asyncio` primitive is constructed outside a running loop in code that supports Python 3.9
- **When:** writing `asyncio.Lock/Event/Condition/Semaphore/Queue()` in `__init__`, at module level, or in a sync test body.
- **Then:** if the guarded section has no `await`, use `threading.Lock` (no loop binding, thread-safe). Otherwise create the primitive inside the coroutine that uses it.
- **Verified by:** the `_sphinx_feedback` suite on Python 3.9 (422 tests, incl. `test_app.py`, `test_service.py`); on the old code 22 fail at `app.py:266`.
- **Added:** 2026-10-11. Root cause: 3.9 binds these primitives to `get_event_loop()` at construction, which raises after any `asyncio.run()`; 3.10+ binds lazily, so only the 3.9 leg failed.

### Rule 77: Subprocess - on Windows a child's environment starts from the parent's
- **When:** giving a child process its own environment (the `env` argument of `subprocess`).
- **Then:** start from a copy of the parent process's whole environment and remove, by name, only the variables to withhold; never build a minimal environment by hand. Python's `subprocess` documentation requires a valid `SystemRoot` on Windows.
- **Verified by:** `test_cloudflare_receiver.py` (Linux local; Windows leg on the next CI run).
- **Added:** 2026-10-11. Root cause: a hand-built environment of two variables failed only on the Windows leg, which lacked `SystemRoot`.

### Rule 98: Files - a published file gets the permissions `open()` would give it
- **When:** writing through a staging file and `os.replace` (atomic publish).
- **Then:** create the staging file with mode `0o666` (the umask applies) and copy a replaced target's mode; never inherit `mkstemp`'s `0o600`.
- **Verified by:** `TestPermissions` in `corpus/tests/test__atomic.py` (umask 022 fixture: a new file is `0o644`; a replaced `0o640` file keeps `0o640`).
- **Added:** 2026-10-12. Root cause: `tempfile.mkstemp` creates `0o600` by design; every report, export and cache file became private to its owner.

### Rule 174: Portability - code runs on the oldest NumPy each supported Python can install, whatever the requirement declares
- **When:** code scikit-plots runs calls NumPy, directly or through a vendored copy (array-api-compat, array-api-extra), on any Python it supports.
- **Then:** it works on NumPy 1.20 and on each Python's oldest NumPy wheel (3.8 and 3.9: 1.20.0; 3.10: 1.21.2; 3.11: 1.23.2; 3.12: 1.26.0; 3.13: 2.1.0; 3.14: 2.3.2; 3.15: 2.5.2) as well as on the newest, even where `pyproject.toml` declares a newer floor for that Python. A NumPy name newer than the floor, or removed in NumPy 2, is guarded (`hasattr`, `try`/`except AttributeError`) or replaced by one every version has. A change scikit-plots needs in a vendored copy is a patch file under `tools/submodules/patches/<copy>/`, applied by the copy's Makefile target (`vendor_check.py patch`), never a hand edit the next vendoring drops.
- **Verified by:** `sweep_static.py --numpy-floor 1.20 --fail-on numpy-floor-name --fail-on numpy-removed-name` (CI) reports nothing unguarded (a guard is `hasattr`, `try`/`except AttributeError`, or a NumPy version test such as `np_version >= parse_version("1.25")`); CI `pr_check_numpy_floor.yml` runs, for each lane of `tools/maint_tools/numpy_floor_lanes.json`, every listed submodule's stand-in suite on that Python's oldest NumPy (`submodule_check.py lanes FILE --run PYTHON --lane X.Y`, which refuses an interpreter or NumPy other than the lane's), and `--plan` fails when a submodule with tests is neither run nor left out with a reason; a package that cannot run on a lane is listed there with its reason, never dropped silently; `vendor_check.py repro TARGET` reports no hand edit; a patched code path has a test that runs it on any NumPy (`test_vendored_numpy_asarray_copy_modes` removes `np._CopyMode` with `monkeypatch`).
- **Added:** 2026-12-05. Root cause: the vendored array-api-compat (declared `numpy>=1.22`) calls `np._CopyMode` in `asarray`, so with NumPy 1.21.2 on Python 3.10 `DummyCodeEncoder` and 116 `scikitplot.utils` tests failed while every lane with newer NumPy passed; no lane ran an old NumPy.

### Rule 175: Typing - a name needed only by annotations is imported under `TYPE_CHECKING`, and annotations are never evaluated
- **When:** a module of `scikitplot/` annotates anything, or imports a name only to annotate with it.
- **Then:** the module starts with `from __future__ import annotations`, so every annotation is a string nothing evaluates; annotations use built-in and `collections.abc` generics and `X | None` (`list[str]`, `dict[str, Any]`, `tuple[int, ...]`, never `List`, `Dict`, `Optional`), which work on every supported Python that way; a name used only in annotations (or in a type alias used only there) is imported under `if TYPE_CHECKING:`, unquoted; a name used at run time (`isinstance`, `cast`, a default, a base class) is imported normally; a docstring example imports every name it uses (doctests run with the module's globals, and ruff does not read them, so an example that relied on a name moved under `TYPE_CHECKING` fails with `NameError`). The exception is a module whose annotations are read at run time (FastMCP tool signatures, pydantic models, `typing.get_type_hints` callers, `functools.singledispatch` registration by annotation): its types stay imported at run time, and the module is listed in `pyproject.toml`'s Rule 175 per-file ignores with that reason.
- **Verified by:** ruff (`pyproject.toml`: `TC001`-`TC005`, `TC008`, `TC010`, `I002` with the required future import, `quote-annotations = false`), run by pre-commit on every file outside the `exclude` list of `[tool.ruff]` (our own folders on that list, such as `scikitplot/api`, are read by the ratchet below only); files that predate the rule are listed in `.ruff.toml`'s generated ratchet block, and CI runs `tools/maint_tools/ruff_ratchet.py check`, which fails when a listed file is fixed but still listed (`write` removes it; it never adds one without `--allow-new`); `TC004` catches a `TYPE_CHECKING` import used at run time; `sweep_static.py --fail-on doctest-type-checking-name` (CI) catches a docstring example that uses a name imported only under `TYPE_CHECKING` without importing it.
- **Added:** 2026-12-05. Root cause: `corpus/_embeddings/_embedding.py` built `Callable[[List[str]], npt.NDArray[np.float32]]` at import, a type for checkers only, and `numpy.typing.NDArray` is NumPy 1.21, so `scikitplot.corpus` did not import on NumPy 1.20 (PR 1098). Measured at adoption: 0 `TC004`, 183 typing-only imports (`TC001`-`TC003`) in 122 files and 33 modules without the future import, all listed in the ratchet.
