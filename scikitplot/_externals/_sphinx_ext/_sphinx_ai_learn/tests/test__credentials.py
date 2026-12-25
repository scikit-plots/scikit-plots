"""AI Learn checks a draft with its own copy of the credential rules."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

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


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_the_box_of_a_studio_has_the_same_rules_and_finds_the_same_keys():
    """A file is first in somebody else's hands, so the browser looks before it saves one."""
    fill, key = "aB3dE5gH7jK9mN1pQ2rS4tU6vW8xY0zA" * 3, "PRIVATE" + " KEY"
    token = "h" + "f_" + fill[:34]
    samples = [
        {"draft": {"sections": [{"body": f"Use {token}."}]}},
        {"draft": {"body": token.replace("_", "\\_")}},
        {token: ""},
        f"-----BEGIN RSA {key}-----\n{fill}\n-----END RSA {key}-----",
        # What a page about keys may say.
        "AK" + "IA" + "ABCDEFGHIEXAMPLE",
        f"A file that begins with -----BEGIN {key}----- is a key.",
        {"body": "Tokens look like hf_... in the docs.", "n": 3, "none": None, "list": [True]},
    ]
    script = (Path(_credentials.__file__).parent / "_static/publication-box.js").read_text(encoding="utf-8")
    code = f"const window = {{}}; {script} const box = window.AI_LEARN_PUBLICATION_BOX; process.stdout.write(JSON.stringify([box.KEYS, {json.dumps(samples)}.map(box.keyIn)]));"
    done = subprocess.run([shutil.which("node"), "-"], input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    rules, found = json.loads(done.stdout)
    assert rules == [[_credentials._LABELS[name], pattern] for name, pattern in _credentials.SECRET_PATTERNS]
    hits = [_credentials.credential_in(sample) for sample in samples]
    assert found == [hit[0] if hit else "" for hit in hits]
    assert found == ["a Hugging Face token"] * 3 + ["a private key", "", "", ""]
