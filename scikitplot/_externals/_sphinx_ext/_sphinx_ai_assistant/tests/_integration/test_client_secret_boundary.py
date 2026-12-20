from __future__ import annotations

import json

import pytest

from .... import _sphinx_ai_assistant as _MOD  # the extension, by package


class _TestLogger:
    def __init__(self):
        self.messages: list[str] = []

    def warning(self, msg, *args, **kwargs):
        try:
            self.messages.append(str(msg) % args)
        except Exception:
            self.messages.append(str(msg))


class _ExplicitConfig:
    ai_assistant_endpoint_profiles = {
        "prod": {
            "label": "Prod",
            "base": "https://proxy.example.com",
            "shareToken": "BUILD-SHARE-SECRET-DO-NOT-LEAK",
        }
    }
    ai_assistant_endpoint_default_profile = "prod"



@pytest.fixture(autouse=True)
def _logger(monkeypatch):
    """Each test gets its own logger; the module's own is restored after it."""
    logger = _TestLogger()
    monkeypatch.setattr(_MOD, "_logger", logger)
    return logger


def _serialised_profiles(config) -> tuple[dict, str, _TestLogger]:
    logger = _MOD._logger
    profiles, default = _MOD._serialize_endpoint_profiles(config)
    return profiles, default, logger


def test_explicit_buildtime_endpoint_tokens_are_never_serialized():
    profiles, default, logger = _serialised_profiles(_ExplicitConfig())
    raw = json.dumps(profiles, sort_keys=True)
    assert default == "prod"
    assert profiles["prod"]["shareToken"] == ""
    assert "BUILD-SHARE-SECRET-DO-NOT-LEAK" not in raw
    joined = "\n".join(logger.messages)
    assert "BUILD-SHARE-SECRET-DO-NOT-LEAK" not in joined
    assert "build-time bearer credentials are never serialized" in joined


def test_validate_profile_never_echoes_secret_value_to_warning(_logger):
    logger = _logger
    secret = "<script>SUPER-SECRET-VALUE</script>"
    profile = _MOD._validate_profile(
        {"base": "https://proxy.example.com", "shareToken": secret},
        "malicious",
    )
    assert profile["shareToken"] == ""
    assert secret not in "\n".join(logger.messages)
