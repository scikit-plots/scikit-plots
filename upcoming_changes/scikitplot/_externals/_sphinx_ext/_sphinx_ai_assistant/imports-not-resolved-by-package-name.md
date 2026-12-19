---
title: "_sphinx_ext/_sphinx_ai_assistant: the model Space, the dataset CLI and dev_proxy still resolve 5 imports by exception, sys.path or file path"
status: blocked
kind: "reliability"
area: "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant"
discovered_during: "Import-resolution sweep, tools/maint_tools/sweep_static.py --import-areas all on main 9090988 (2026-12-13)"
release_note: "not-required"
towncrier_section: "unknown"
towncrier_type: "unknown"
towncrier_fragment: ""
---

# _sphinx_ext/_sphinx_ai_assistant: the model Space, the dataset CLI and dev_proxy still resolve 5 imports by exception, sys.path or file path

## Summary

The proxy Space runs as one package: the Docker image copies `app.py` and `_space/`, and every server module imports its siblings relatively (no fallback is left in `_space/`). Five sites remain, each a `ratchet` entry in `tools/maint_tools/import_resolution_policy.json`: `_hf_spaces_model/app.py` (2 `import-fallback-by-exception`), `_hf_spaces_model/_chat_contract.py` and its byte-identical mirror `_hf_spaces_proxy/_space/_utils/_chat_contract.py` (1 `import-by-file-path` each), `_hf_spaces_proxy/deduplicate_dataset.py` (1 fallback) and `dev_proxy.py` (1 `import-sys-path-edit`). Status `blocked`: the model Space change alters a deployed Docker image, and an image cannot be built from the Claude sandbox (see Acceptance).

## Why it matters

A relative import retried absolute on an exception replaces any error the imported module raises with `No module named ...`, and where both names resolve the module can load twice, with two copies of its state.

## Current evidence

- `python -B tools/maint_tools/sweep_static.py --list import-fallback-by-exception` lists `_hf_spaces_model/app.py` (2) and `_hf_spaces_proxy/deduplicate_dataset.py` (1).
- `--list import-by-file-path` lists the two `_chat_contract.py` copies; `--list import-sys-path-edit` lists `dev_proxy.py`.

## Expected

Modules name each other with relative imports; where a module also runs without a package, the mode is decided by `__package__` (as the proxy's root `app.py` does), never by catching an exception.

## Direction

The maintainer chose a true package layout (2026-12-13) and, later, no commented legacy copies of replaced code. Next steps: move `deduplicate_dataset.py` into a `dataset/` folder that imports `.._space` by package; give the model Space the same `app.py` + package layout; let both `dev_proxy.py` scripts import by package. Lower the policy counts with `sweep_static.py --write-import-policy`.

## Acceptance

- `sweep_static.py --fail-on import-*` passes with no `ratchet` entry left in the deployed runtime.
- The images build and start, and their health checks pass: either in a session that allows `registry-1.docker.io` and `auth.docker.io`, or by the maintainer running `docker build` before merging.
- The proxy-app, Node architecture and release gates pass in fresh processes.
