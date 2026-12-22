"""AI Learn checks a draft with its own copy of the credential rules."""

from __future__ import annotations

from pathlib import Path

from .. import _credentials


def test_the_copy_is_the_one_of_page_feedback():
    here = Path(_credentials.__file__)
    original = here.parents[1] / "_sphinx_feedback" / here.name
    assert here.read_bytes() == original.read_bytes()


def test_a_draft_with_a_token_is_refused_and_the_token_is_not_repeated():
    token = "gh" + "p_" + "a1B2" * 9
    said = _credentials.refusal({"content_markdown": f"# Setup\n\nUse {token}.\n"})
    assert "a GitHub token" in said and "(content markdown)" in said
    assert token not in said
    assert _credentials.refusal({"content_markdown": "# Setup\n\nUse a token.\n"}) == ""
