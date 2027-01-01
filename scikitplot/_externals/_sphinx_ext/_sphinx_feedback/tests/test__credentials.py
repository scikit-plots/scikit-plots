"""The rules that keep keys and tokens out of public pull requests."""

from __future__ import annotations

import pytest

from .._credentials import SECRET_PATTERNS, _LABELS, credential_in, refusal

# Put together here, so that no scanner reports this file.
TOKEN = "gh" + "p_" + "a1B2" * 9
KEY = "\n".join(
    ["-----BEGIN " + "PRIVATE KEY-----", "MIIE" * 16, "-----END " + "PRIVATE KEY-----"]
)


def test_every_rule_has_a_name_for_the_reader():
    assert set(_LABELS) == {name for name, _rule in SECRET_PATTERNS}


@pytest.mark.parametrize(
    ("value", "place"),
    [
        (TOKEN, ""),
        (f"https://example.org/?access_token={TOKEN}", ""),
        (TOKEN.replace("_", "\\_"), ""),  # Markdown shows the token without the backslash
        ({"comment": f"I use {TOKEN}."}, "comment"),
        ({"x": [{TOKEN: 1}]}, "x"),
    ],
)
def test_a_token_is_found_wherever_it_stands(value, place):
    found = credential_in(value)
    assert found is not None
    assert found[0] == "a GitHub token"
    assert place in ("x", found[1])


@pytest.mark.parametrize("before", ["\u30c8\u30fc\u30af\u30f3\u306f", "\u5bc6\u94a5", "\u0e04\u0e35\u0e22\u0e4c", "\u043a\u043b\u044e\u0447", "\u0130"], ids=ascii)
def test_a_token_is_found_directly_behind_a_letter_of_another_script(before):
    """Japanese, Chinese and Thai write no space there. The browser has always seen it so."""
    assert credential_in({"comment": f"{before}{TOKEN}{before}"}) == ("a GitHub token", "comment")


def test_a_latin_word_that_goes_on_is_still_no_token():
    assert credential_in("x" + TOKEN) is None
    assert credential_in("_" + TOKEN) is None


@pytest.mark.parametrize("sign", ["\u00ad", "\u200b", "\u200d", "\u2060", "\u115f", "\ufe0f", "\u0085", "\U000e0061"], ids=ascii)
@pytest.mark.parametrize("text", [TOKEN, KEY], ids=["token", "key"])
def test_the_look_has_the_letters_that_a_screen_shows(sign, text):
    found = credential_in(sign.join(text))
    assert found is not None
    assert found == credential_in(text)


def test_such_a_sign_between_two_words_hides_nothing():
    assert credential_in(f"word\u200b{TOKEN}") == ("a GitHub token", "")


def test_deep_data_does_not_exhaust_the_stack():
    deep = TOKEN
    for _ in range(5000):
        deep = [deep]
    assert credential_in(deep) == ("a GitHub token", "")


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        {"a": 1, "b": [None, True, 2.5]},
        "The sk-learn page explains hf_hub and ghp_ prefixes.",
        "A key file starts with " + KEY.splitlines()[0] + " and ends with an END line.",
        "AKIA" + "IOSFODNN7EXAMPLE",
    ],
)
def test_text_about_credentials_is_accepted(value):
    assert credential_in(value) is None
    assert refusal(value) == ""


def test_the_refusal_names_the_kind_and_the_field_and_never_the_value():
    said = refusal({"reader_note": KEY})
    assert "a private key" in said and "(reader note)" in said
    assert "MIIE" not in said
    # A field name comes from the sender, so it is shown only when it is a plain name.
    said = refusal({"<b>x</b>": TOKEN})
    assert TOKEN not in said and "<b>" not in said
