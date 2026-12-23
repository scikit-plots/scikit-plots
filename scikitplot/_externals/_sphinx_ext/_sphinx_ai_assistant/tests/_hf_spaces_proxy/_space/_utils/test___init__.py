# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""Package-layout contract owned by :mod:`_hf_spaces_proxy._utils.__init__`."""

from __future__ import annotations

from ...._paths import RUNTIME_ROOT

UTILS = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "_utils"
EXPECTED_HELPERS = {
    "__init__.py",
    "_audio_generation.py",
    "_backend_model_catalog.py",
    "_own_key.py",
    "_own_key_image.py",
    "_own_key_media.py",
    "_own_key_speech.py",
    "_own_key_video.py",
    "_paid_access.py",
    "_status_page.py",
    "_chat_contract.py",
    "_contribution_ledger.py",
    "_dataset_schema.py",
    "_document_generation.py",
    "_generation_catalog.py",
    "_learn_publication.py",
    "_rate_limit.py",
    "_provider_artifact.py",
    "_provider_artifact_lifecycle.py",
    "_resource_contract.py",
    "_resource_transport.py",
    "_redis_security.py",
    "_share_contract.py",
    "_share_store.py",
    "_shared_logic.py",
    "_availability.py",
    "_model_endpoints.py",
    "_site_profiles.py",
    "_storage.py",
    "_stub_model.py",
    "_telemetry.py",
    "_video_generation.py",
    "_zip_artifact.py",
    "_zip_workspace.py",
    # Maintainer script: rewrites ``_page_feedback`` from ``_sphinx_feedback``.
    # ``tests/_hf_spaces_proxy/_space/_page_feedback/test___init__.py`` checks the
    # result, so the mirror cannot drift even if this is never run.
    "sync_page_feedback_runtime.py",
}


def test_utils_init_is_import_light_and_exports_nothing_eagerly() -> None:
    from ....._hf_spaces_proxy._space import _utils as mod

    assert tuple(mod.__all__) == ()


def test_utils_contains_complete_helper_package() -> None:
    assert {p.name for p in UTILS.glob("*.py")} == EXPECTED_HELPERS
