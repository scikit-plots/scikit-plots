## Task: Rule 175, typing-only imports under TYPE_CHECKING, held by a ruff ratchet (2026-12-05, PR 1100)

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
