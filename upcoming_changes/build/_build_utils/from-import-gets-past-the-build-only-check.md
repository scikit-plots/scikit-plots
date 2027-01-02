---
title: "The build-only check does not see `from scikitplot import _build_utils`"
status: open
kind: "maintenance"
area: "build/_build_utils"
decision: ""
discovered_during: "making the same check quicker"
release_note: "required"
towncrier_section: "tools"
towncrier_type: "fix"
towncrier_fragment: ""
---

# The build-only check does not see `from scikitplot import _build_utils`

## Summary

`build_only_boundary()` refuses a runtime module that imports `scikitplot._build_utils`. It sees
`import scikitplot._build_utils` and `from scikitplot._build_utils import x`, but not the forms where
the module is the imported name.

## Why it matters

`_build_utils` is for the build only. A runtime module that needs it can fail for users. The check
would say PASS.

## Current evidence

A file `scikitplot/utils/a.py` with these two lines gives no finding:

```python
from scikitplot import _build_utils
from .. import _build_utils
```

No file of the package does this today
(`grep -rnE "from (scikitplot|\.+) import .*_build_utils" scikitplot --include=*.py`).

## Root cause / current understanding

`module_imports()` in `maintenances/_build_utils/_maintenance/tools/check_contract.py` keeps only the
module of a `from` import (`scikitplot`, `..`), not the names after `import`.

Imports inside a function are not read either: only the top level of a file is. Whether that is meant
is not written down.

## Expected behavior

Each form that imports `_build_utils` at the top level is a finding with its file and line.

## Affected paths and ownership

`maintenances/_build_utils/`; skill `scikitplot-build-utils-dev`.

## Constraints and non-goals

Keep the quick look at the text (`names_build_utils`): it already lets these files through to the parser.

## Edge cases to cover

`from scikitplot import _build_utils as b`; `from . import _build_utils` in `scikitplot/` itself;
another package that also has a `_build_utils`; the files of `_build_utils` themselves.

## Proposed direction

Return the joined names of a `from` import too, and compare them in `build_only_boundary()`.

## Verification / acceptance criteria

Each form above is one more case of `test_every_way_to_write_the_import_is_seen`, and the real package
still passes.
