# History

## 2026-12-29 - reading by ID on a custom index (PR 1576)

- `CorpusIndexRetriever.get` asks the index for its `security_filter`.
  `CustomRetrievalIndex` of `scikitplot.corpus` did not name it, so the scope
  was taken for empty. The repair is in `corpus`: no code here changed.
- Tests: `test_get_respects_the_indexs_security_filter` runs for both kinds of
  index. All other evidence keeps its earlier runs.

## 2026-12-26 - a missing mcp extra says what to install (PR 1500)

- `_server.py` guards the two imports that need the extra: pydantic, and
  `typing.Annotated`, which Python 3.8 does not have. The error names
  `pip install "scikit-plots[mcp]"` and keeps the type, `name` and cause of the
  first one, because `libs/_tools/verify.py` and `pytest.importorskip` read
  them. The guard is in `_server.py`, not in the package's `__getattr__`: every
  way to these names passes there, and a fault of our own modules is not
  reported as a missing extra.
- Tests: missing, half-installed and too old pydantic, and a fault of our own.
  Mutation spec `mcp_missing_extra.json`: 10 of 10 noticed.
- Verified again: `tier_l_tests`, `server_model_tests`, `sdk_in_memory`,
  `stdio_live`, `http_live`. `cli_self_test`, `corpus_annoy_integration` and
  `packaging_extra` keep their earlier runs.

## 2026-12-05 - records refreshed after Rule 175 batch 1

- Runtime change (PR 1101): typing-only imports under `if TYPE_CHECKING:`
  and the future import; the `corpus` modules it imports changed the same way
  (PR 1106). No behaviour change intended; `mcp/_server.py` stays exempt
  (FastMCP reads its annotations at run time).
- Re-verified `tier_l_tests` (no pydantic, no MCP SDK) on a stand-in parent
  with corpus: 306 passed, 15 skipped, 0 failed on CPython 3.9 (NumPy
  1.20.0), 3.13 (2.1.0), 3.15.0b4 (2.5.2). The live transports, SDK and
  packaging gates keep their earlier runs.
- `area_evidence.py refresh mcp`: `maintenance=PASS release=PASS`; contract
  tests 22 passed.

## 2026-11-29 - every release lane green; live transports probed

The records described the 2026-09-12 repository slice (no packaging metadata,
no MCP SDK, no Annoy), so five release lanes were UNAVAILABLE, and the area
failed its own plane rule: `evidence/probe_lexical.py` and `probe_hybrid.py`
imported the runtime at module scope. Both probes now import inside `main()`;
their output is unchanged (the lexical probe also had the corpus area's path
in its docstring).

Two runtime defects were found and fixed first: `python -m scikitplot.mcp` ran
its entry point twice, because the package imported its own `__main__` (#1054,
with a package-wide guard), and the suite did not run without pydantic (#1055).

New `tools/live_probe.py` starts a real `python -m scikitplot.mcp` and drives
it with the official SDK `Client` over stdio, or over Streamable HTTP on a free
local port after `/healthz` answers: tools/list, two identical `search_docs`
calls that must agree, and `resources/read` of the first citation. Evidence
per lane is under `evidence/`; the two `*-unavailable.log` files are gone. The
release test now checks that release follows the gates (one live lane not
GREEN blocks it) instead of asserting BLOCKED for the live tree.

## 2026-11-10 — research self-test round, PR 927

The 22,034 research chunks were run through the MCP retrievers and
`scikitplot.rank_bm25`. `rank_bm25` needs nothing (0.05 ms per `get_scores`,
0.12 ms per `get_top_n`); the SQLite lexical leg takes 2.5 ms per search.

- **CX-13: `InMemoryBm25Retriever.search` scanned every document.** For
  each search it looked up every query term in every document (2.76 M
  dictionary lookups for 39 searches over 20,000 documents). It now keeps a
  postings list per term (document ids with the two document-side factors
  as columns of doubles) and the IDF per term, and adds each document's
  terms in query order, the order the scan added them in: scores and order
  are equal to the last bit (`float.hex` digest over 2,184 searches on
  generated documents and 2,196 on the research chunks, four `k1`/`b`/
  `title_weight` settings, CPython 3.8 to 3.15.0b4, 3.13t and 3.14t). A
  search over 20,000 documents: 10.9-21.6 ms to 1.8-2.4 ms. The index holds
  18.7 MiB instead of 34.5 MiB (CPython 3.13; build peak unchanged at
  35 MiB); the build takes 0.45 s instead of 0.31 s. A first version kept
  tuples and both tables: 76 MiB peak and 43 MiB held, so it was replaced.
  Tests: new `tests/test__demo.py`, 44 tests against BM25 by its definition
  (2 fail on `main`, the others pass there by design); 7 mutations caught,
  the last only after queries that repeat a term three times were added.
- Evidence: `evidence/round-2026-11-10-demo-postings.log`,
  `evidence/probe_demo_bm25.py`.

## 2026-09-28 — hybrid retrieval through the server (CX-04)

- **CX-04 (gap).** corpus `RetrievalIndex` already fused BM25 and Annoy, but
  the `--corpus-annoy` profile could only serve the dense leg: exact
  identifiers and error strings depended on a hash or model embedding finding
  them. `from_corpus_annoy(..., mode=...)` now accepts `semantic` (unchanged
  default), `hybrid` or `keyword`. The two new modes return a
  `CorpusIndexRetriever`, which asks the corpus index with its own config
  (`dataclasses.replace(config, match_mode=..., top_k=k)`) and maps corpus legs
  to `LegRecord` (corpus `skipped` legs are dropped, they did not run).
  Retrieval semantics stay in corpus; MCP only chooses the mode and reports it.
- CLI: `--corpus-mode` / `SCIKITPLOT_MCP_CORPUS_MODE`, validated before any
  build. The CLI keeps `strict=True`, so a broken embedder fails the query
  there; the degrade-to-lexical behaviour is for library callers
  (`strict=False`): semantic → `failed`, 0 hits; hybrid → `degraded`, lexical
  hits kept (probe output in the log).
- Defect found while wiring: `RetrievalIndex.search` takes `config`
  keyword-only; passing it positionally made every hybrid query `failed`.
  `test_hybrid_asks_the_corpus_with_its_own_config` pins it.
- Test fix: `pytest.importorskip` only skips `ModuleNotFoundError`; the Annoy
  extension raises a plain `ImportError` when root attributes are missing, so
  the integration test now skips on `ImportError` explicitly.
- Annoy is verifiable with the supplied `scikitplot/externals` build, using a
  scratch root shim for `__version__`/`get_config` (not shipped). annoy +
  cexternals: 650 passed; `test_repr_html` fails only under the shim's
  `display="text"` (passes with `"diagram"`), and `test_fd_sentinel` needs
  `scikitplot._testing` (absent from the archive).
- No retrieval-quality claim: the probe uses `HashEmbedder`, which is
  near-lexical, so modes cannot be ranked from it.
- Evidence: `evidence/round-2026-09-28-hybrid.log`, `evidence/probe_hybrid.py`.
  Gate state unchanged (FAIL on arrival, not hand-refreshed).

## 2026-09-28 — lexical leg and token cost (cross-subsystem round)

- **CX-01 (lexical leg).** `Bm25Retriever.from_corpus_sqlite` used
  `StorageQuery.full_text`, which FTS5 read as syntax: 9 of 13 realistic
  technical queries failed the leg and hybrid search silently ran dense-only,
  and it reported `1/rank` instead of BM25. It now calls
  `SQLiteStorage.search_text` and carries the BM25 score (0 of 13 fail).
- **CX-02 (token cost).** `build_search_docs_result` sent identical passages
  once per source. The first copy is kept, every other source is listed under
  its citation's `also_in`, `duplicates_merged` counts them, and merged copies
  do not use up `max_results`. `CitationOutput.also_in` and
  `SearchDocsOutput.duplicates_merged` were added to the closed wire models:
  without them the typed path raised `ValidationError` on the first duplicate
  (shown by removing the field).
- **Considered and kept:** the untrusted-content notice is repeated in every
  passage block (~30 tokens each). It keeps each block self-labelled wherever a
  client places it; removing it trades a security property for tokens.
- **Caching, analysed:** a KV cache lives in the inference engine and prompt
  caching in the provider; neither is this package's to implement. What this
  package controls for them is *determinism* — identical inputs give
  byte-identical tool output (fixed tie-breaks), which is what lets a
  provider's prefix cache hit. A response or retrieval cache here would need an
  invalidation signal a generic `DocsRetriever` does not expose; without one it
  returns stale answers, so none was added. A similarity ("semantic") cache is
  a guess about equivalence and would be the wrong default for a tool that
  cites sources.
- Evidence: `evidence/round-2026-09-28-lexical.log`, `evidence/probe_lexical.py`.
- Gate state on arrival: `maintenance_status=FAIL` from a stale runtime
  fingerprint and inventory (22 test modules recorded as 16). Not refreshed:
  the lanes' test partitions are not recorded, and `VERIFICATION.md` forbids
  editing a fingerprint without regenerating evidence. Suite: 257 passed,
  2 skipped; `test_protocol_in_memory.py` needs `mcp>=2` (1.27 installed).

## 2026-09-12 — maintenance-plane reset

The inherited MCP maintenance campaign contained useful M00–M14 findings but
its active entry points had drifted away from the repository layout: the checker
resolved `maintenances/mcp` as though it were `scikitplot/mcp`, read-order files
were absent, and docs still instructed maintainers to run a runtime-local
`_maintenance` path that does not exist in this snapshot.

The old live surface was preserved under
`history/legacy_live_2026-09-12/`. The active plane now follows the same
runtime/maintenance/skill separation used by the newer submodule campaigns.
