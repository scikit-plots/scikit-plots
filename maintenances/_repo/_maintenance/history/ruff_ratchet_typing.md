## Task: Rule 175, typing-only imports under TYPE_CHECKING, held by a ruff ratchet (2026-12-05, PR 1099)

### Context
- Maintainer: when a name is not needed at run time, import it under
  `TYPE_CHECKING`, unquoted, with built-in generics (`list`, `dict`,
  `tuple`) and `from __future__ import annotations`.
- Trigger: PR 1098, a type alias for checkers only built at import
  (`numpy.typing.NDArray`, NumPy 1.21) broke `scikitplot.corpus` on NumPy 1.20.
- Measured on main: ruff clean; `TC004` 0; `TC001`-`TC003` 183 in 122 files;
  33 modules without the future import (`I002`); `UP006`, `UP007`, `UP035`,
  `FA100`, `FA102` already 0. Ruff ran only through pre-commit (pre-commit.ci
  on pull requests).

### Done
- `pyproject.toml`: select `TC001`-`TC005`, `TC008`, `TC010`, `I002`
  (required import `from __future__ import annotations`);
  `flake8-type-checking`: `quote-annotations = false`,
  `runtime-evaluated-base-classes = ["pydantic.BaseModel"]`; not `TC006`/
  `TC007` (their fixes quote). Scope `scikitplot/` only; stubs exempt from
  `I002`; `mcp/_server.py`, `corpus/_adapters.py`,
  `experimental/_doremi/composer.py` exempt from `TC001`-`TC003` (FastMCP and
  pydantic read their annotations at run time).
- `.ruff.toml`: generated ratchet block, 154 files (`write --allow-new`
  once); every other file is held to the rule now.
- `tools/maint_tools/ruff_ratchet.py` (`check`, `write`; `write` never adds
  without `--allow-new`); CI step in `pr_check_sweep_static.yml`.
- Rule 175 (`portability.md`, category Typing).

### Results Review
- Whole tree: ruff 0 errors with the block; `ruff_ratchet.py check` 0.
- `test_ruff_ratchet.py` on 3.8, 3.13, 3.14 (ruff 0.17.6; the ruff tests skip
  without ruff); 10/11 mutations killed, the survivor equivalent (the
  slicing it removed was cosmetic; the code now matches it).
- Next: drain the block per area (cleanprompt 25 files, corpus 24, _externals
  30, _cli 12, ...), running each area's tests after `ruff check --fix
  --unsafe-fixes`, since moving an import changes nothing only where no
  annotation is read at run time.

## Task: Rule 175 ratchet, batch 1 (2026-12-05, PR 1101)

### Done
- `ruff check --fix --unsafe-fixes --select TC001,TC002,TC003,I002` on the
  listed files of utils, agent, _compat, mlflow, feature_selection, mcp,
  datasets, lean, _decorates (21 files): typing-only imports moved under
  `if TYPE_CHECKING:`, the future import added; pre-commit sorted imports.
  None of these modules reads annotations at run time (no
  `get_type_hints`, pydantic, FastMCP tool or `singledispatch` in them).
- The ratchet block: 154 -> 133 files.

### Results Review
- Stand-in suites on the lane NumPy (3.8: 1.20.0, 3.9: 1.20.0, 3.13: 2.1.0,
  3.14: 2.3.2) for every touched package plus corpus, _utils and
  preprocessing (which import them): 0 failed on each lane.
- Ruff 0 errors; `ruff_ratchet.py check` 0; every touched file parses at 3.8.

## Task: Rule 175 ratchet, batch 2: cleanprompt (2026-12-05, PR 1104)

### Done
- The 25 listed cleanprompt files: 41 fixes (TC001-TC003, I002); the block
  shrinks 133 -> 108.
- Found by the lanes: the doctest of `_render.restoration_note` used
  `RestorationResult` from the module's globals; moved under
  `TYPE_CHECKING`, it raised `NameError`. Ruff does not read doctests. The
  example now imports it; `_app.SessionStore`'s example had the same reliance
  on `Vault` (its doctests are not collected by the suite) and imports it too.
- Rule 175: a docstring example imports every name it uses.

### Results Review
- Lanes 3.8, 3.9 (NumPy 1.20.0), 3.13, 3.15 (2.5.2): cleanprompt, mcp, agent
  0 failed (cleanprompt 3143 passed on 3.13).
- `--doctest-modules` over the 25 files: 51 passed; the 2 failures
  (`_cli.main`, `_ner.spacy_detector`) fail the same on main.

## Task: Rule 175 ratchet, batch 3: corpus (2026-12-05, PR 1106)

### Done
- The 25 listed corpus files: 39 fixes (TC001-TC003, I002); the block
  shrinks 108 -> 83.
- Run-time reads checked by hand: `inspect.signature` (not evaluated without
  `eval_str`) in `_chunker_bridge`, `_custom_tokenizer`, `_registry`;
  `dataclasses.fields` read by name in `_corpus_builder`, `_registry`; no
  `.annotation`, `get_type_hints` or `__annotations__` in corpus. The moved
  names (`ChunkResult`, `SourceType`, `ModuleType`, `sys`, ...) are not read.
- `doctest-type-checking-name` (PR 1105) found, before any test ran, the 7
  `_normalizer` examples that used `CorpusDocument` from the module's globals;
  each docstring imports it now. It also reported `_chunker_bridge`'s example,
  which imports the name inside its own function: a false positive, fixed in
  the check (names the example binds itself) with a test.
- Two `from typing import ...  # noqa: F401` lines that the fix made too long
  are parenthesized with the `noqa` on the first line, the form black keeps.
- Rule 175 names the doctest gate under Verified by.

### Results Review
- Lanes 3.9 (NumPy 1.20.0), 3.13, 3.15 (2.5.2): corpus 2350 passed, mcp 306
  passed, 0 failed.
- `--doctest-modules` over the 25 files, main vs branch: 62 passed, 39 failed
  on both, the same tests (the 39 fail on main and are not collected by the
  suite).

## Task: area records after the ratchet batches (2026-12-05, PR 1107)

### Context
- Each batch changes its areas' runtime, so their recorded fingerprints went
  stale: cleanprompt (PR 1104), corpus (PR 1101, PR 1106) and mcp (PR 1101)
  failed their maintenance contract tests on main.

### Done
- Re-verified the gates the change could touch (the stand-in suites, on the
  NumPy-floor lanes) and refreshed: cleanprompt with its own
  `check_contract.py --update` (its lane layout is not one
  `area_evidence.py` handles); corpus and mcp with `area_evidence.py refresh`.
  Gates needing a built package, live servers or extras keep their runs.
- Procedure from here: a ratchet batch refreshes the records of the areas it
  touches in the same pull request (stand-in lanes log as the gate).

### Results Review
- Contract tests: cleanprompt 105, corpus 95, mcp 22 passed (were 2, 3, 3
  failures).

## Task: correction to PR 1107, logs hashed before pre-commit trimmed them (2026-12-05, PR 1110)

### Context
- PR 1107 recorded `corpus` `stand_in_lanes` and `mcp` `tier_l_tests` with logs
  that ended in a blank line; pre-commit's `end-of-file-fixer` then trimmed
  them, so both areas failed again on main ("log hash mismatch").
- Cause: `area_evidence.py normalize_log` applied the `trailing-whitespace`
  edit before hashing but not the `end-of-file-fixer` one.

### Done
- `normalize_log` makes both hook edits (one final newline, trailing blank
  lines dropped, an all-blank file emptied); the captured maintenance log is
  normalized too. Tests: `NormalizeLogTests`, and a refresh whose logs end in
  blank lines; 3/3 mutations killed.
- `corpus` and `mcp` re-recorded with the same gates and details;
  `impute` refreshed (its own record in its HISTORY).

### Results Review
- After pre-commit: impute, corpus, mcp, cleanprompt, _brand maintenance PASS;
  contract tests impute 18, corpus 95, mcp 22 passed.
- Check order from now on: run the area checks after pre-commit, not before.

