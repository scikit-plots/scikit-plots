## Task: stand-in parent binds the root attributes its packages import (2026-12-04, PR 1085)

- Done: `tools/maint_tools/submodule_check.py` read `from .. import __version__`
  (`scikitplot/_utils/misc.py:39`) as a package named `__version__`, so every
  stand-in reaching `scikitplot._utils` (preprocessing, utils, impute) was
  refused. A name imported from `scikitplot` that is not a package or module is
  now a root attribute (`root_attributes`), and the stand-in `__init__.py` binds
  it as the real one does (`root_definitions`: a top-level literal, or a
  re-export such as `from . import logging as logger`, whose member is copied
  too). Any other attribute is refused, named. Measured: `standin preprocessing
  --with-auto` 180 passed (3.13, scikit-learn 1.9.1); the tool's tests 27 passed
  on 3.13 and 3.8; 7 of 7 hand mutations killed.
