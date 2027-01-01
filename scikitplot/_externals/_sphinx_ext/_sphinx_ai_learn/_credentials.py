"""
Keys and tokens that must not reach a public record.

Feedback, AI Learn drafts and contributed conversations become pull requests
in public repositories, and a pull request cannot be made private again. Every
route that publishes a reader's text asks :func:`credential_in` first.

Notes
-----
**User note** -- Only structured formats are recognized: a GitHub token, a
private key, a Hugging Face token. A password in a sentence is not, because no
pattern can tell it from a word. A refusal names the kind and the place and
never repeats the value.

**Developer note** -- This file exists three times, byte for byte, because the
page feedback extension, the AI proxy and the AI Learn extension are shipped
apart. Change the one of page feedback and run the proxy's
``sync_page_feedback_runtime.py``. The browser and the log filters have the
same rules in their own languages; ``test_protection_rules.py`` runs one set
of samples through every copy.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["COMPILED_SECRETS", "SECRET_PATTERNS", "credential_in", "refusal"]

#: High-confidence secret shapes.  Structured formats only: these have low
#: false-positive rates precisely because they are structured, unlike "looks
#: like a password", which cannot be decided by pattern at all.
SECRET_PATTERNS: tuple[tuple[str, str], ...] = (
    ("aws_access_key_id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # Explicit prefixes: a looser ``sk-`` rule would fire on ``sk-learn-...`` page names.
    (
        "openai_key",
        (
            r"\bsk-(?:(?:proj|svcacct|admin|or-v1)-[A-Za-z0-9_\-]{20,}"
            r"|[A-Za-z0-9]{20,}\b)"
        ),
    ),
    ("anthropic_key", r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"),
    # Opaque: classic 36-char tokens and stateless ``ghs_<app id>_<JWT>`` alike.
    (
        "github_token",
        (
            r"\b(?:gh[pousr]_[A-Za-z0-9][A-Za-z0-9_.\-]{19,}"
            r"|github_pat_[A-Za-z0-9_]{20,})"
        ),
    ),
    (
        "gitlab_token",
        r"\bgl(?:pat|dt|rt|ptt|cbt|soat|oas|ft|imt|agent)-[A-Za-z0-9_\-.]{20,}",
    ),
    ("huggingface_token", r"\bhf_[A-Za-z0-9]{20,}\b"),
    ("slack_token", r"\b(?:xox[a-z]-[A-Za-z0-9\-]{10,}|xapp-[A-Za-z0-9\-]{10,})"),
    ("google_api_key", r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    ("google_oauth_secret", r"\bGOCSPX-[A-Za-z0-9_\-]{20,}"),
    ("stripe_key", r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    ("npm_token", r"\bnpm_[A-Za-z0-9]{36}\b"),
    ("pypi_token", r"\bpypi-AgE[A-Za-z0-9_\-]{40,}"),
    (
        "jwt",
        r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b",
    ),
    # The whole key, also cut off (no END line) or with ``\n`` as text (JSON, .env).
    (
        "private_key_block",
        (
            r"-----BEGIN (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----"
            r"(?:(?:(?!-----BEGIN)[\s\S]){0,16384}?"
            r"-----END (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----"
            r"|(?:(?:\\[rn]|\s)*[A-Za-z0-9+/=]{16,})*)"
        ),
    ),
)

# A word ends where its Latin letters end, as in the browser's rules: a script without
# spaces writes a key directly behind its own letters.
COMPILED_SECRETS = tuple(
    (name, re.compile(pat.replace(r"\b", r"(?a:\b)"))) for name, pat in SECRET_PATTERNS
)

#: What a reader calls it.
_LABELS = {
    "aws_access_key_id": "an AWS access key",
    "openai_key": "an OpenAI key",
    "anthropic_key": "an Anthropic key",
    "github_token": "a GitHub token",
    "gitlab_token": "a GitLab token",
    "huggingface_token": "a Hugging Face token",
    "slack_token": "a Slack token",
    "google_api_key": "a Google API key",
    "google_oauth_secret": "a Google client secret",
    "stripe_key": "a Stripe key",
    "npm_token": "an npm token",
    "pypi_token": "a PyPI token",
    "jwt": "a signed login token (JWT)",
    "private_key_block": "a private key",
}

#: Markdown writes ``ghp\\_abc`` for ``ghp_abc``; the published page shows the token.
_ESCAPE = re.compile(r"\\(?=[!-/:-@\[-`{-~])")


#: What no screen shows: the "default ignorable" characters of Unicode and the C1 controls.
#: A range beyond U+FFFF is written for ``re``: CodeQL reads such a character in the source as U+FFFD.
_UNSEEN = re.compile(
    "[\u0080-\u009f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f"
    "\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufffb"
    "\\U0001bca0-\\U0001bca3\\U0001d173-\\U0001d17a\\U000e0000-\\U000e0fff]"
)

#: A key file described in words has a first line but no key.
_KEY_BODY = re.compile(r"[A-Za-z0-9+/=]{40}")


def _is_real(name: str, text: str) -> bool:
    """Tell a credential from the way documentation writes about one."""
    if name == "private_key_block":
        return _KEY_BODY.search(text) is not None
    # AWS' own published samples.
    return not (name == "aws_access_key_id" and text.endswith("EXAMPLE"))


def _texts(value: Any) -> Iterator[tuple[str, str]]:
    """Yield the place and every text of nested JSON data, however deep."""
    waiting = [("", value)]
    while waiting:
        place, item = waiting.pop()
        if isinstance(item, str):
            yield place, item
        elif isinstance(item, dict):
            for key, inner in item.items():
                yield place, str(key)
                waiting.append((str(key), inner))
        elif isinstance(item, (list, tuple)):
            waiting.extend((place, inner) for inner in item)


def credential_in(value: Any) -> tuple[str, str] | None:
    """
    Find the first key or token in a text or in nested JSON data.

    Parameters
    ----------
    value : Any
        A text, or lists and objects that hold texts.

    Returns
    -------
    tuple of (str, str) or None
        What it looks like, for a reader (``"a GitHub token"``), and the field
        that holds it (``"comment"``, empty for a plain text). Never the value.

    Examples
    --------
    >>> credential_in({"comment": "The sk-learn page is great."}) is None
    True
    """
    for place, text in _texts(value):
        seen = _UNSEEN.sub("", text)
        for form in {text, _ESCAPE.sub("", text), seen, _ESCAPE.sub("", seen)}:
            for name, rule in COMPILED_SECRETS:
                if any(_is_real(name, hit.group()) for hit in rule.finditer(form)):
                    return _LABELS[name], place
    return None


def refusal(value: Any) -> str:
    """
    Return why a text must not be published, or an empty string.

    Parameters
    ----------
    value : Any
        As for :func:`credential_in`.

    Returns
    -------
    str
        One text for the reader, without the credential.
    """
    found = credential_in(value)
    if found is None:
        return ""
    label, place = found
    # A place is a field name; a caller may send anything as one.
    where = (
        f" ({place.replace('_', ' ')})"
        if re.fullmatch(r"[a-zA-Z_]{1,40}", place)
        else ""
    )
    return (
        f"This text{where} looks like it holds {label}. Nothing was published. "
        "Remove it and send again. If it is a real one, replace it where you got it."
    )
