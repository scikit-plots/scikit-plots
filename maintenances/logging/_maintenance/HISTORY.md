# History

2026-09-12: initial maintenance campaign for the former single-file `scikitplot/logging.py`.

2026-09-13: runtime moved to `scikitplot/logging/_logging.py` behind `scikitplot/logging/__init__.py`. Maintenance paths, fingerprints, test expectations, and skill guidance were re-reviewed for the package layout.

2026-12-05: PR 1112 fixed LOG-ERR-001, LOG-ENV-001, LOG-HDL-001, LOG-CLI-001, LOG-CALL-001, LOG-ATTR-001, LOG-FMT-001 and LOG-TEST-002 (LOG-PKG-001 and LOG-TEST-001 were already fixed). The caller walk also fixed log_first_n/log_every_n merging call sites. The checker now prints its reasons, checks CALL-001/CLI-001/HDL-001 by structure instead of the old code's text, and `--update` records fingerprint drift and reports the state after the write. New open finding LOG-CLI-002 belongs to `_cli`.

2026-12-26: PR 1517 fixed LOG-FMT-002: `GoogleLogFormatter` writes the error and the call stack of a record, as `logging.Formatter` does. The planted mistakes are in `tools/maint_tools/mutations/logging_formatter_error_text.json`.
