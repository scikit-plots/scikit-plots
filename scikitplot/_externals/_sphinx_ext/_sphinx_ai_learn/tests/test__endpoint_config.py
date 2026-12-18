"""``ai_learn_endpoint``: one proxy, public values only, refused when unused."""

from __future__ import annotations

import json

import pytest

from .. import _endpoint

normalize = _endpoint.normalize_endpoint


def test_no_endpoint_is_the_default_for_static_and_assistant_runtimes():
    for runtime in ("none", "assistant"):
        assert normalize(None, runtime=runtime) == {"base": "", "models": [], "stub_models": True}
        assert normalize({}, runtime=runtime)["base"] == ""


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://Me-Proxy.HF.space/", "https://me-proxy.hf.space"),
        ("https://proxy.example.org/ai/", "https://proxy.example.org/ai"),
        ("http://127.0.0.1:7860", "http://127.0.0.1:7860"),
        ("http://localhost:7860/", "http://localhost:7860"),
        ("http://[::1]:7860", "http://[::1]:7860"),
    ],
)
def test_base_is_normalised(value, expected):
    assert normalize({"base": value}, runtime="endpoint")["base"] == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"base": "http://proxy.example.org"}, "https://"),
        ({"base": "ftp://proxy.example.org"}, "https://"),
        ({"base": "https://user:SECRET@proxy.example.org"}, "must not carry credentials"),
        ({"base": "https://proxy.example.org/?key=SECRET"}, "query or fragment"),
        ({"base": "https://proxy.example.org/#SECRET"}, "query or fragment"),
        ({"base": "https://proxy.example.org/v1/chat/completions"}, "not a route"),
        ({"base": "https://proxy.example.org/v1"}, "not a route"),
        ({"base": "https://proxy.example.org:99999"}, "not a valid URL"),
        ({"base": "https://proxy SECRET.org"}, "whitespace"),
        ({"base": 1}, "must be a string"),
        ({"base": "https://p.example.org", "models": "org/model"}, "list of strings"),
        ({"base": "https://p.example.org", "models": ["sk SECRET"]}, r"\[0\] is not a model id"),
        ({"base": "https://p.example.org", "models": ["a/b", "a/b"]}, r"\[1\] repeats"),
        ({"base": "https://p.example.org", "stub_models": "yes"}, "True or False"),
        ({"base": "https://p.example.org", "api_key": "SECRET"}, "must not hold credentials"),
        ({"base": "https://p.example.org", "hf-token": "SECRET"}, "must not hold credentials"),
        ({"base": "https://p.example.org", "basse": "x"}, r"unknown key\(s\)"),
        ({}, "needs ai_learn_endpoint\\['base'\\]"),
        ("https://p.example.org", "must be a dict"),
    ],
)
def test_invalid_endpoint_fails_without_echoing_the_value(value, message):
    with pytest.raises(_endpoint.EndpointError, match=message) as caught:
        normalize(value, runtime="endpoint")
    assert "SECRET" not in str(caught.value)


def test_too_many_models_are_refused():
    models = [f"org/m{i}" for i in range(_endpoint.MAX_ENDPOINT_MODELS + 1)]
    with pytest.raises(_endpoint.EndpointError, match="more than 32 models"):
        normalize({"base": "https://p.example.org", "models": models}, runtime="endpoint")


def test_credential_check_matches_whole_words_only():
    with pytest.raises(_endpoint.EndpointError, match=r"unknown key\(s\): \['keywords'\]"):
        normalize({"base": "https://p.example.org", "keywords": "x"}, runtime="endpoint")


@pytest.mark.parametrize("runtime", ["none", "assistant"])
def test_an_endpoint_with_another_runtime_is_refused(runtime):
    with pytest.raises(_endpoint.EndpointError, match=f"ai_learn_runtime = '{runtime}'"):
        normalize({"base": "https://p.example.org"}, runtime=runtime)
    with pytest.raises(_endpoint.EndpointError, match="ai_learn_endpoint is set"):
        normalize({"models": ["org/model"]}, runtime=runtime)


def test_models_keep_their_order():
    endpoint = normalize(
        {"base": "https://p.example.org", "models": [" org/b ", "org/a"], "stub_models": False},
        runtime="endpoint",
    )
    assert endpoint == {"base": "https://p.example.org", "models": ["org/b", "org/a"], "stub_models": False}


def test_page_script_is_deterministic_and_safe_inline():
    endpoint = normalize(
        {"base": "https://p.example.org/a&b", "models": ["org/m"]}, runtime="endpoint"
    )
    script = _endpoint.page_script(endpoint)
    assert script == _endpoint.page_script(dict(reversed(list(endpoint.items()))))
    prefix, suffix = "window.AI_LEARN_ENDPOINT_CONFIG=Object.freeze(", ");"
    assert script.startswith(prefix) and script.endswith(suffix)
    body = script[len(prefix) : -len(suffix)]
    assert "&" not in body and "<" not in body and ">" not in body
    assert json.loads(body) == {
        "base": "https://p.example.org/a&b",
        "contract": _endpoint.ENDPOINT_CONTRACT,
        "models": ["org/m"],
        "stub_models": True,
    }


def test_page_script_cannot_close_its_script_element():
    script = _endpoint.page_script(
        {"base": "https://p.example.org/</script><script>x", "models": [], "stub_models": True}
    )
    assert "</script" not in script.lower()
