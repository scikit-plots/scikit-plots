# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Canonical tests for the corresponding runtime module.

Feature-sized cases live under '_cases.server' and are not collected directly.
"""
# Large-contract case fragments are collected only through this canonical owner.
from ..._case_loader import export_case_tests as _export_case_tests

_export_case_tests(globals(), package=__package__, case_package='_cases.server', cases=('cors_origin', 'discovery_contract', 'feedback_payload_inspection', 'learn_publication_sites', 'page_feedback_health', 'publication_config', 'review_changes', 'share_public_base', 'site_profiles', 'source_commit', 'spend_guard', 'streaming_state'))
del _export_case_tests
