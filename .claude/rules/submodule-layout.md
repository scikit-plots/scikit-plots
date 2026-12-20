# Submodule layout

Apply whenever you add, split, move or touch a `scikitplot` submodule or add
a source file to one.

1. `<name>/__init__.py` in the simple form (Rule 176), and a
   `<name>/README.md` written for a newcomer.
2. One concern per file; a submodule with several files is a folder.
3. `<name>/tests/__init__.py`, `tests/test___init__.py`, and
   `tests/test_<file>.py` for each `<file>.py` (`_core.py` -> `test__core.py`).
4. Relative imports (Rule 142), annotation-only names under
   `if TYPE_CHECKING:` with built-in generics and
   `from __future__ import annotations` (Rule 175), no `sys.path` edits
   (Rule 143).
5. `python -B tools/maint_tools/check_submodule_layout.py check` passes; after
   fixing a listed break, run `write` (the list only shrinks).
6. A name that is not public API starts with an underscore (`_core.py`,
   `_utils/`, a Space's `_space/` and `_dataset/`); a top-level package never
   shares a name with the standard library or a PyPI distribution (Rule 180).

Full rules: engineering Rules 178 and 180
(`plugins/_shared/skills/scikitplot-engineering-rules/rules/module_submodule_actual_mock_patch.md`).
