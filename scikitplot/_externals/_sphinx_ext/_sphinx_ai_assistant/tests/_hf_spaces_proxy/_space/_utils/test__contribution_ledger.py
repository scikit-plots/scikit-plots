# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Canonical tests for the corresponding runtime module.

Feature-sized cases live under '_cases.ledger' and are not collected directly.
"""
# Large-contract case fragments are collected only through this canonical owner.
from ...._case_loader import export_case_tests as _export_case_tests

_export_case_tests(globals(), package=__package__, case_package='_cases.ledger', cases=('control_plane', 'feedback_review', 'review_continuity', 'review_text', 'shared_authority'))
del _export_case_tests
