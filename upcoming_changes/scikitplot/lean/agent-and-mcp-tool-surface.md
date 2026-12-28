---
title: "lean: no MCP server and no review skill for the tools"
status: open
kind: "other"
area: "scikitplot/lean"
discovered_during: "Design review of agent and MCP access to scikitplot.lean, gap probed on main ca0870b (2026-11-27)"
release_note: "required"
towncrier_section: "scikitplot.lean"
towncrier_type: "feature"
towncrier_fragment: ""
---

# lean: no MCP server and no review skill for the tools

## Summary

An agent of `scikitplot.agent` can ask a `LeanIndex` through the tools of `scikitplot.lean.lean_toolset`. A client of the Model Context Protocol (Claude Code, Cursor, VS Code and others) cannot: the MCP server in the package serves documentation search only. No skill tells an agent how to run a proof review with these tools.

## Why it matters

Proof review is a long, branching investigation: load the index, read the summary, open dossiers, follow red flags, compare near-duplicates, cite file and line. Most people work with an MCP client, not with an agent of their own. Without a server, they shell out to the command line and parse Markdown, without the limits and the safety rules of the tools.

## Current evidence

- The catalog is `lean_tools` in `scikitplot/lean/_tools.py`, with the standard library only: each `LeanTool` has a name, a description, a closed JSON Schema, a limit in bytes, `writes`, and is called with the arguments. `lean_toolset` hands it to `scikitplot.agent`.
- On mathlib4 the five read-only tools are 3,186 bytes as a list, and every answer stays under 20,000 bytes (`maintenances/corpus/_maintenance/tools/lean_index_benchmark.py FOLDER --tools`).
- `scikitplot.mcp` is built on the official MCP SDK v2 and exposes one read-only tool, `search_docs`, and one resource; its README lists an agent loop among its non-goals.
- The plugins hold a generated `scikitplot-lean` agent (`plugins/scikitplot/agents/scikitplot-lean.md`) that helps write code using the module, not review a proof; `plugins/scikitplot-mcp/.mcp.json` configures only the `scikitplot-docs` server.
- Related code exists: `scikitplot/lean/_tools.py`.
- `grep -rEil 'lean://|scikitplot\.lean\.mcp' scikitplot --include=*.py` (tests and vendored code excluded) finds nothing.
- Related code exists: `scikitplot/mcp/_integrations/_agno/docs_toolkit.py`, `scikitplot/mcp/_server.py`.

## Root cause / current understanding

Not implemented: the tools were built for `scikitplot.agent` first.

## Expected behavior

A thin adapter that serves the catalog to MCP clients, without a second set of names, schemas, limits or safety rules; and a skill that tells an agent how to run a review with the tools.

## Affected paths and ownership

- `scikitplot/lean/` (server adapter; the catalog stays as it is)
- `scikitplot/mcp/` (route B only)
- `plugins/scikitplot-mcp/`, `plugins/_shared/skills/` (configuration, review skill)
- Maintenance owner: `maintenances/corpus/` (lean is maintained with the corpus reader)

## Constraints and non-goals

Optional extras imported lazily, no new base dependency (the MCP SDK v2 needs Python >= 3.10, `scikitplot.lean` runs on 3.8); read-only by default; no network access. The person who starts the server chooses the index: a path is never an argument of a tool. Answers are those of the catalog, with its limit, its notice and its marked quotes. Do not widen the docs server's declared scope by accident (route B is an explicit decision).

## Edge cases to cover

- No index loaded, or a snapshot from an earlier development version: a tool error that says what to load, never a traceback
- A client that sends compact JSON, spaced JSON or escaped non-ASCII text: the limit of the catalog counts compact JSON in UTF-8
- `lean_refresh` is not listed unless it was allowed at the start; `refresh` forgets how a folder was read (see `refresh-forgets-how-a-folder-was-read.md`)
- Several clients on one server: the catalog lets one call at a time on an index, so a slow near-duplicate search holds up the others (0.5 takes almost 2 minutes on mathlib4)

## Proposed direction

**Phase 3, MCP.** Three routes:

- Route A (recommended): a separate server, `python -m scikitplot.lean.mcp --index FILE [--root DIR ...] [--allow-refresh]`, serving the catalog's tools, resources `lean://summary`, `lean://dossier/{name}` and `lean://layer/{name}/summary`, and an optional `lean-review` prompt. The docs server stays as it is. Its hardening (argument validation, result envelope, health endpoint) is reused, not copied.
- Route B: register the catalog in `scikitplot.mcp` behind an opt-in flag. One server to configure, but its declared scope widens and its README must change.
- Route C: no server. Agents call `python -m scikitplot.lean ... --json`. The least code, but every client parses output and sets its own limits.

**Phase 4, the plugin.** A `scikitplot-lean` entry in `plugins/scikitplot-mcp/.mcp.json` (route A), and a proof-review skill in `plugins/_shared/skills/` with its agent, kept apart from the generated `scikitplot-lean` coding agent (which `check_records.py --write-index` owns). The skill's process:

1. load the snapshot once (`root` for quotes);
2. `lean_summary`: flags, missing modules, generators;
3. `lean_discover`: headline results and unproven claims;
4. `lean_dossier` for each headline and each flagged result, following the red-flag paths;
5. `lean_near_duplicates(layer=<project>, against='')`: what the project restates;
6. a report in which every claim cites `file:line` and names the kernel check that settles it (`lake build`, `#print axioms`).

## Verification / acceptance criteria

- Route A: the server lists its tools and resources over stdio with the SDK's client, answers a dossier, and refuses a path outside its roots
- The tools it lists and the answers it gives are equal to those of `lean_tools`
- `import scikitplot.lean` on Python 3.8 still needs the standard library only

## Documentation impact

Lean user guide (the section `Tools for an agent`), the lean usage skill, the MCP README (route B) or a new server README (route A), a gallery example driving `lean_toolset` with a rule-based planner.

## Release-note promotion

Required: `scikitplot.lean` / `feature`, one bullet, when the change lands.
