"""Documentation contract for the provider-native contribution workflow."""

from __future__ import annotations

from .._paths import RUNTIME_ROOT

import json
import re

from ..._hf_spaces_proxy._space._utils import _storage as st

ROOT = RUNTIME_ROOT
README = ROOT / "README.md"
GUIDE = ROOT / "_hf_spaces_proxy" / "_dataset" / "contributions.md"
DEEP_GUIDE = ROOT / "_hf_spaces_proxy" / "_dataset" / "storage.md"
PROXY_README = ROOT / "_hf_spaces_proxy" / "README.md"


def test_dataset_contribution_guide_exists_and_covers_complete_lifecycle():
    text = GUIDE.read_text(encoding="utf-8")
    required = (
        "CONTRIBUTION_REVIEW_MODE=provider-pr",
        "Save private receipt",
        "Copy private withdrawal code",
        "Copy support reference",
        "Recover withdrawal access",
        "Check status",
        "Delete pending / withdraw training use",
        "trainingEligible = false",
        "APPROVED / ELIGIBLE",
        "NOT ACCEPTED",
        "WITHDRAWN",
        "CONTRIBUTION_LEDGER_BACKEND=sqlite",
        "CONTRIBUTION_LEDGER_BACKEND=redis",
        "RECORD_STORAGE",
        "RECORD_HF_TOKEN",
    )
    for item in required:
        assert item in text


def test_dataset_guide_documents_every_supported_review_provider():
    text = GUIDE.read_text(encoding="utf-8")
    for provider in ("Hugging Face", "GitHub", "GitLab", "Bitbucket Cloud"):
        assert provider in text
    assert "Merge Request" in text
    assert "Pull Request" in text


def test_dataset_guide_preserves_one_review_authority():
    text = GUIDE.read_text(encoding="utf-8")
    assert "Only the first place decides eligibility" in text
    assert "A\ncopy has no reviews" in text


def test_readme_has_beginner_path_to_dataset_and_proxy_guides():
    text = README.read_text(encoding="utf-8")
    assert "## Start here" in text
    assert "## Dataset contribution and review" in text
    assert "_hf_spaces_proxy/_dataset/contributions.md" in text
    assert "_hf_spaces_proxy/README.md" in text
    assert "CONTRIBUTION_REVIEW_MODE=provider-pr" in text


def test_the_guide_names_both_ways_to_approve_and_agrees_with_the_code():
    text = GUIDE.read_text(encoding="utf-8")
    assert "### Recommended: `provider-pr`" in text
    assert "### Compatibility: `ledger`" in text
    assert "`CONTRIBUTION_REVIEW_MODE=provider-pr` is the default" in text
    space = ROOT / "_hf_spaces_proxy" / "_space"
    shared = (space / "_utils" / "_shared_logic.py").read_text(encoding="utf-8")
    assert 'DEFAULT_CONTRIBUTION_REVIEW_MODE: str = "provider-pr"' in shared
    app = (space / "_server.py").read_text(encoding="utf-8")
    assert 'if CONTRIBUTION_REVIEW_MODE not in {"ledger", "provider-pr"}:\n    CONTRIBUTION_REVIEW_MODE = "ledger"' in app


def test_the_storage_guide_names_every_key_and_state_of_the_code():
    """What an owner reads beside the log is what the code writes there."""
    text = DEEP_GUIDE.read_text(encoding="utf-8")
    for names in st.TOKEN_ENVS.values():
        assert f"`{names[0]}`" in text
    for state in ("verified", "unverified", *st._SHUT):
        assert f"| `{state}` |" in text
    proxy = PROXY_README.read_text(encoding="utf-8")
    for older in (name for names in st.TOKEN_ENVS.values() for name in names[1:]):
        assert older in proxy


def test_every_place_in_the_readme_can_be_read():
    """The table of places is the first thing that owners copy."""
    text = PROXY_README.read_text(encoding="utf-8")
    table = text[text.index("## Where records are kept"):]
    words = [json.loads(cell) for cell in re.findall(r"(?m)^\| `([\[\"][^`]+)` \|", table[:table.index("\n- The first word")])]
    assert len(words) == 5
    for places in words:
        assert st.read_place(places, site="https://github.com/lab/course").target.repo.startswith("lab/")


def test_proxy_readme_routes_operators_to_the_right_guide_depth():
    text = PROXY_README.read_text(encoding="utf-8")
    assert "./_dataset/contributions.md" in text
    assert "./_dataset/storage.md" in text
    assert "CONTRIBUTION_REVIEW_MODE" in text
    assert "github-learn-ai" in text


def test_documentation_examples_reference_secret_names_not_secret_values():
    combined = "\n".join(
        p.read_text(encoding="utf-8") for p in (README, GUIDE, DEEP_GUIDE, PROXY_README)
    )
    # Values of keys must stay placeholders.
    assert "AI_LEARN_GITHUB_TOKEN" in combined
    assert "AI_RECORD_STORAGE_TOKEN_GITHUB_MIRROR" in combined
    assert "Same-organization membership is not sufficient" in combined
    assert "hf_abcdefghijklmnopqrstuvwxyz" not in combined
    assert "github_pat_" not in combined


def test_dataset_docs_explain_review_continuity_and_duplicate_suppression():
    guide = GUIDE.read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    proxy = PROXY_README.read_text(encoding="utf-8")
    for text in (guide, readme, proxy):
        assert "same PR/MR" in text or "same review" in text
    assert 'reviewUpdate="unchanged"' in guide
    assert "Update existing review" in guide
    assert "refs/pr/<number>" in guide
    assert "direct review lookup" in guide
    assert "global content deduplication" in guide
    assert "`PUT` | `/v1/contribute/{receipt}`" in proxy


def test_dataset_docs_explain_portable_withdrawal_and_nonsecret_support_fallback():
    guide = GUIDE.read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    proxy = PROXY_README.read_text(encoding="utf-8")
    for text in (guide, readme, proxy):
        assert "private withdrawal code" in text.lower()
        assert "support reference" in text.lower()
    assert "aicm2." in guide
    assert "ct_<stable-review-key>.jsonl" in guide
    assert "does not extend server-side retention" in guide
    assert "reviewProvider" in proxy
    assert "reviewId" in proxy
    assert "reviewPath" in proxy
    assert "Provider review URLs" in proxy


def test_dataset_docs_explain_contribution_artifact_identity_and_derived_cloud_view():
    guide = GUIDE.read_text(encoding="utf-8")
    proxy = PROXY_README.read_text(encoding="utf-8")
    deep = DEEP_GUIDE.read_text(encoding="utf-8")

    for item in (
        "ai-contribution-single-pair-request-json-",
        "ai-contribution-rated-answers-cloud-projection-jsonl-",
        "ai-contribution-whole-conversation-cloud-projection-jsonl-",
        "--contribution-cloud-merged",
    ):
        assert item in guide

    assert "individual canonical provider contribution records" in guide.lower()
    assert "not proof that a cloud write already happened" in guide
    assert "Contribution model evidence is deliberately attribution-only" in guide
    assert "--contribution-cloud-merged" in proxy
    assert "--contribution-cloud-merged" in deep
