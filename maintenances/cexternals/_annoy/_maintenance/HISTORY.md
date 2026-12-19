# History — `scikitplot.cexternals._annoy`

Read only when the *why* behind a current rule is unclear. Nothing here is
current source truth.

---

## This submodule

Vendored from upstream Annoy and extended: dtype support (`annoy_type_support.h`), int comparison and Python conversion helpers, a Windows `ftruncate` shim. `_backup/` preserves the upstream tree as received.

---

## What the Corpus campaign changed for this family

Corpus completed review (R00–R16) and implementation (IMPL-01–IMPL-18) before
this family's campaign began. Three outcomes matter here.

**`ANNBackend` → `VectorIndexBackend`.** Renamed because "ANN" names an
algorithm class, and `BruteForceBackend` is exact — so the old name was already
wrong for one of the four implementations.

**Eleven declarative capability members.** The backend contract answered three of
eleven required properties; it now declares `metric`, `score_semantics`,
`dimension`, `dtype`, `supports_persistence`, `thread_safety` and
`memory_profile`. Annoy's backend must answer all of them **truthfully** — a
declaration that outruns the implementation is the defect class two campaigns
have been removing.

**`ANNIndexArtifact` exists.** Review run R06 found Annoy could fill only one of
its four stated roles, because three needed an on-disk index Corpus had no way to
describe. Corpus now writes an artifact directory — native payload, versioned
ordinal→doc_id sidecar, embedding manifest — published atomically. Wiring Annoy's
native `save`/`load` into `write_native`/`open_native` is now a contained change.

One consequence to watch: Corpus currently declares `supports_persistence=True`
for every backend, flipped when the artifact format landed. If Annoy's native
persistence does not round-trip, **that declaration is wrong** and must change.

---

## The maintenance set

`LIVE_V1` mirrors `scikitplot/corpus/_maintenance/` and
`scikitplot/mcp/_maintenance/`. The principle carried over:

> A document that describes what a script can check should be replaced by the
> script; one that records why cannot be.

Hence `check_trackers.py`, which turned the family's defining coupling — nine
relative-path references into another submodule's headers — from an undocumented
convention into a checked rule.

## 2026-09-11: independent _annoy maintenance onboarding

Adopted the complete 122125 upload (identity in STATE.json). Replaced broken
ancestor discovery, backup-based counts, stale continuation paths and missing
skill routing. Added six typed edges, fixed review lanes, exact runtime hashes,
negative tests and separate native release evidence. Preserved legacy scripts,
state and rationale under history/. Preserved all runtime bytes after the maintenance-only scope clarification.
Sibling maintenance/skill directories and runtime source are unchanged.

The supplied annoy-related.zip sample is identified in STATE.json; its original
state, evidence, skill and tools are preserved under history/sample_*.

2026-12-06: PR 1122, AM-012. This checker had failed on main since PR 1070 changed eight runtime files (`annoylib.pyi`, `meson.build`, `src/annoylib.h`, `src/annoymodule.cc`, `src/annoymodule.cu`, `src/mman.h`, two Python tests) without refreshing the records; no CI job ran it. The recorded versions exist in no reachable commit (history squashed at PR 1070; bot branches and tags searched: one file of eight matched, in v0.4.0), so the current files were verified instead of diffed. `tools/verify_native.py`: 10 probes ran GREEN, `float16_hardware` compiled only (this CPU cannot run it), so the tool's overall stays UNAVAILABLE. `annoymodule.cc` builds standalone (g++ 13.3, `-O2 -std=c++17`, CPython 3.13; one unused-variable warning, `n_items_before` in `py_an_fit`); the extension's 13 tests and, in a `submodule_check.py` stand-in, `scikitplot.annoy` with it: 245 passed, 1 skipped. Gates: `native_extension` and `downstream_runtime` PASS, `native_cpp` and `consumer_build` (Meson) UNAVAILABLE. Records regenerated with `check_trackers.py --update`; `input_digest` updated. The same PR adds CI job `areas` (`area_evidence.py check`), which runs every live area's checker on each pull request.

2026-12-06: PR 1126. `py_an_fit` computed `n_items_before` (commented "used for y merging") and never read it: label merging keys on `start_index`, which already defaults to `get_n_items()`. The statement is kept as a comment, as a pattern for future helpers (maintainer's request), so it is no longer compiled; the build has no warning now (one before). Re-verified on the changed source: standalone build, 13 extension tests, `scikitplot.annoy` with it 245 passed and 1 skipped, `verify_native.py` 10 GREEN and `float16_hardware` compile-only (logs `evidence/native-*-pr1126.log`). The CI job `areas` reported this area stale until the records were refreshed in the same change, which is its purpose.

2026-12-11: after PR 1130. Main went red in job `areas`: PR 1130 changed two docstring cross-references in `scikitplot/corpus/_chunkers/_custom_tokenizer.py`, and this area's `input_digest` bound every source file of its index consumers (`impute`, `corpus`, `mcp`; corpus alone has 133 modules), so any edit there invalidated Annoy's evidence. Index consumers are now bound through their edges only: the files that import or include `_annoy` (from `architecture()`), their `meson.build`, and the edge graph itself, so a new or removed edge still invalidates the evidence. `direct_source` consumers (`annoy`, `random`, `memmap`) stay bound file by file. Tests 28-30 (34 in all); test 28 fails on the previous `input_digest`. No runtime or native byte changed since PR 1126, so the native gate logs stand; `maintenance_tests` re-run and rebound. The tooling now also runs on Python 3.8, the repository floor: `Path.is_relative_to` (3.9+) is replaced by a `within()` helper (on 3.8 the suite had 27 errors before).

2026-12-11: the Meson floor moved from 1.5.0 to 1.10.0 (`meson.build`, `pyproject.toml`; `import('features')` needs 1.10, see `maintenances/_build_utils`). Both files are Annoy build inputs, so the evidence was rebound: `maintenance_tests` re-run (34 pass); no Annoy source, header or native byte changed, so the native gate logs from PR 1126 stand.

2026-12-11: `scikitplot/meson.build` no longer appends `-march=native` (x86_64) and `-mcpu=native` (ppc64le) to `extra_compile_args`; the baseline is meson_cpu's `-Dcpu-baseline` (default `min`, X86_V2). The old flag overrode the baseline, so a wheel carried the build machine's AVX-512 and `import` died with SIGILL elsewhere (built from main here: the `_annoy` annoylib has 4575 VEX and 477 EVEX instructions and dies on `qemu-x86_64 -cpu Nehalem`). First `consumer_build` evidence: the Meson build of all 18 extensions; annoy, `_annoy`, random and memmap tests pass natively and on the emulated Nehalem (`evidence/consumer-build-cpu-baseline.log`). `tools/maint_tools/check_cpu_isa.py` now guards recipes, binaries and imports; Annoy's two F16C converters are its listed dispatched functions. `downstream_runtime` and `native_extension` (standalone g++ builds, PR 1126) are unchanged by these flags and stand.

2026-12-11: NumPy's run-time CPU dispatch. The float32 dot, squared-Euclidean and Manhattan kernels moved to `src/annoy_kernels.dispatch.c` (NumPy's universal intrinsics), compiled by `mod_features.multi_targets()` for the baseline, X86_V3 and X86_V4 (other architectures' targets where they apply) and picked at import by `src/annoy_kernels.c` with NumPy's dispatcher (`npy_cpu_lib`). `ANNOYLIB_RUNTIME_DISPATCH`, set by the Meson build, routes annoylib.h's float32 specializations through them; libs/annoy's setup.py build keeps the compile-time choice. The modules publish NumPy's `__cpu_*__` report and `SIMD_BACKEND`. Evidence: `evidence/consumer-build-dispatch.log` (the old `consumer-build-cpu-baseline.log` stays as history).

2026-12-11 (later): the kernels use four vector accumulators (a single one is bound by the multiply-add latency): at 1024 floats X86_V4 42 ns vs 58 before and 53 for the old `-march=native` build, baseline 63 vs 124 (`tools/bench_kernels.py`, new; numbers in `evidence/consumer-build-dispatch.log`). The extension stops linking `libannoycore.a`, a second build of its own source compiled without dispatch: an ODR hazard that broke the Pyodide link (`duplicate symbol: PyInit_annoylib`). `libannoycore.a` is still built and installed for C++ consumers, with the compile-time kernels.

2026-12-11 (after PR 1140): the setuptools build (`libs/annoy`, distribution `scikit-plots-annoy`) has no run-time dispatch and no CPU flags, so annoylib.h took upstream's plain float loops, which the compiler does not vectorize (it would reorder the sum): 514 ns per dot product at 1024 floats, against 64 for the dispatched baseline. New backend `lanes` (`ANNOYLIB_SIMD_LANES`, reported as `SIMD_BACKEND == "lanes"`): sixteen independent accumulators in plain C, vectorized at -O3 for the compiler's default target (SSE2 on x86_64, NEON on aarch64), so it runs on every CPU of the platform; vectors under 32 floats keep the plain loop. 6-7x faster at 128-1024 floats, within about 10% of the dispatched baseline. `NO_MANUAL_VECTORIZATION` still gives upstream's loops (`scalar`); the Meson build is unchanged (`dispatch`). `bench_kernels.py --reference portable|native` times annoylib.h's kernels built either way. Evidence: `evidence/consumer-build-dispatch.log` (last section).

2026-12-19: the evidence digest binds `pyproject.toml` without its repository-tooling tables (`PYPROJECT_UNBOUND`: `tool.scikitplot`, `tool.towncrier`, `tool.ruff`, `tool.black`, `tool.isort`, `tool.codespell`, `tool.cython-lint`, `tool.repo-review`, `tool.gilesbot`), read at text level so the digest is the same on every Python. A labeler policy edit (PR 1209) had made the evidence stale with no build input changed. `build-system`, `project`, `dependency-groups`, `tool.cibuildwheel`, `tool.pytest`, `tool.pip` and any new table stay bound. `maintenance_tests` re-run (42 pass); no native byte changed, so the native gate logs stand.
