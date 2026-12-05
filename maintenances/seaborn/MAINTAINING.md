# Maintaining `scikitplot.seaborn`

This maintenance domain owns the seaborn-style public plotting wrappers in `scikitplot/seaborn/`. It does not own upstream seaborn internals or the separately vendored `scikitplot.externals._seaborn` tree.

Read the files listed in `MAINTENANCE.json`, then run the contract checker, subsystem reviewer, and maintenance regression suite. Treat upstream-private compatibility, plotting semantics, and dependency-version evidence as independent lanes.

The review findings were resolved on 2026-12-05/06, including the vendored fallback (SBN-VENDOR-001). Release needs complete-package and platform evidence. Do not update fingerprints or declare release green to hide a finding.
