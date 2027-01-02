---
paths:
  - "scikitplot/**"
---

# Python files: typing and logging

Apply to every `scikitplot/**/*.py` file that you write or change, and look
for it when you check such a change. Code that follows another
project (`externals`, `cexternals`, `_lib`, `cexperimental`) stays as it is,
and so do the templates in `cython/_templates`.

1. The first import is `from __future__ import annotations` (Rule 175).
   A file without it gets it in the change that touches it.
2. A name that only annotations need is imported under `if TYPE_CHECKING:`,
   without quotes (Rule 175). A name that the code uses at run time is not.
3. A module that logs has `logger = logging.getLogger(__name__)`. It does not
   borrow the logger of the package (`from ... import logger`), and sets no
   level or handler (Rule 138).
4. Library code does not `print` an event: it logs it. A problem that the
   caller can repair is `warnings.warn`, an error is raised (Rule 152).
   Messages are `logger.debug("size %s", size)`, not f-strings.

Pre-commit does not read `api`, `_utils`, `experimental` and some other
folders, so "pre-commit passes" proves nothing there. Name the files:

    python -B tools/maint_tools/ruff_ratchet.py check <every file that you changed>
    ruff check --isolated --select LOG,G,T20 <every file that you changed>

The first reads every file that you name, tests and copies too, and shows
points 1 and 2. The second shows points 3 and 4 in part, also
old lines: new ones are yours. Look for a borrowed logger yourself. After you
repaired a file that `.ruff.toml` lists, run `ruff_ratchet.py write`.

Full rules: engineering Rules 138, 152 and 175
(`plugins/_shared/skills/scikitplot-engineering-rules/rules/logging.md` and `portability.md`).
