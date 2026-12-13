---
title: "_sphinx_ext/_sphinx_ai_assistant: 110 import sites resolve modules by exception, sys.path or file path instead of by package name"
status: open
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Import-resolution sweep, tools/maint_tools/sweep_static.py --import-areas all on main 9090988 (2026-12-13)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# _sphinx_ext/_sphinx_ai_assistant: 110 import sites resolve modules by exception, sys.path or file path instead of by package name

## Summary

The area is enforced in `tools/maint_tools/import_resolution_policy.json`.
Every remaining site is listed there as a `ratchet` entry with its exact
count: 44 `import-fallback-by-exception`, 35 `import-sys-path-edit` and
31 `import-by-file-path`, in 77 files. `import-absolute-self` and
`import-module-absolute-string` reached zero in PR 1178: the tests name
their runtime packages relatively, and the Redis chaos test starts its
workers with `python -m`, so no test module runs as a file.

## Why it matters

- A relative import retried absolute when `Exception` is raised (16 of the
  44 catch `Exception`; the rest `ImportError` or
  `(ImportError, ValueError)`) replaces any error the imported module raises
  with `No module named '_utils'`. Where the proxy folder is on `sys.path`
  (27 test sites put it there), the same module can load twice, under two
  names and with two copies of its state.
- The page-feedback contract already has two identities:
  `_hf_spaces_proxy/app.py` imports `..._sphinx_feedback` in package mode
  and the byte-identical `_page_feedback` mirror in the Docker image.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list import-fallback-by-exception`
  (18 in `_hf_spaces_proxy/app.py`, 8 in `_providers/`, 13 in `security/`,
  2 in `_hf_spaces_model/app.py`, 1 each in `_utils/_storage.py`,
  `_utils/_shared_logic.py` and `deduplicate_dataset.py`).
- The Dockerfile copies `_utils`, `_providers`, `_page_feedback`, `app.py`
  and `deduplicate_dataset.py` flat into `/home/user/app` and runs
  `uvicorn app:app`: there the proxy has no package.
- `security/` and `ci/` have no `__init__.py` and are run as files, some
  under `python -I` (no working directory or `PYTHONPATH` on `sys.path`).
  `todo/lessons.md` (2026-10-02) records a relative import in a script-run
  module as a real failure.

## Expected

Inside the package, modules name each other with relative imports; where a
module also runs without a package, the mode is decided by `__package__`,
never by catching an exception; every `sys.path` edit and file-path load
left has kind `entry-point` or `isolation` and a reason in the policy.

## Direction

The maintainer chose a true package layout as the long-term direction
(2026-12-13), one root cause per pull request:

1. The Docker image copies the proxy as a package and runs
   `uvicorn <pkg>.app:app`; `app.py`, `_providers/` and
   `deduplicate_dataset.py` import relative-only, and `app.py` always
   imports `._page_feedback`. This changes the deployed image, so it needs
   the maintainer's approval first.
2. `security/` and `ci/` become packages. Deciding how `python -I` release
   gates start them (`-I` drops the working directory) also needs the
   maintainer's approval first.
3. The test-side `sys.path` edits and file-path loads follow.

Each step lowers the policy's counts with
`sweep_static.py --write-import-policy`. Replaced fallback code is kept
commented as legacy, with the reason and the condition for restoring it.

## Acceptance

- `sweep_static.py --fail-on import-*` passes with no `ratchet` entries left
  for this area.
- The Docker image starts and the proxy-app, Node architecture and release
  gates pass in fresh processes.
