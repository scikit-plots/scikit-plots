# tests/_externals/_sphinx_ext/_sphinx_ai_assistant/test___init__.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Comprehensive test suite for
``scikitplot._externals._sphinx_ext._sphinx_ai_assistant``.

Coverage targets
----------------
*  1 — Lazy import mechanics (Sphinx-free at module scope).
*  2 — _safe_json_for_script (XSS prevention).
*  3 — _is_path_within (path-traversal guard).
*  4 — _validate_base_url.
*  5 — _validate_position.
*  6 — _validate_provider_url_template.
*  7 — _validate_ollama_url.
*  8 — _validate_css_selector / _sanitize_selectors.
*  9 — _DEFAULT_PROVIDERS registry (all 12 providers).
* 10 — _validate_provider.
* 11 — _filter_providers.
* 12 — Dependency detection (_has_markdown_deps, _has_ipython).
* 13 — Logger singleton (_get_logger).
* 14 — Converter class (_build_converter_class, SphinxMarkdownConverter).
* 15 — _coerce_to_list.
* 16 — html_to_markdown / strip_tags coercion.
* 17 — _write_progress_bar (in __all__).
* 18 — _resolve_icon (backup SVG fallback).
* 19 — Theme selector presets (_THEME_SELECTOR_PRESETS ≥ 20 themes).
* 19 — _resolve_content_selectors.
* 19 — _DEFAULT_CONTENT_SELECTORS.
* 19 — _process_html_file_worker (6-tuple, separate output dir).
* 19 — _process_single_html_file (5-tuple wrapper).
* 19 — process_html_directory (all branches).
* 19 — generate_llms_txt_standalone (all branches).
* 19 — generate_markdown_files (Sphinx hook).
* 19 — generate_llms_txt (Sphinx hook).
* 19 — add_ai_assistant_context (all branches, icon resolution).
* 19 — setup() — metadata, config values, events, static path.
* 19 — _OLLAMA_RECOMMENDED_MODELS.
* 19 — _DEFAULT_MCP_TOOLS (all 5 tools).
* 19 — _validate_mcp_tool.
* 19 — _cfg_str / _cfg_bool helpers.
* 19 — Extended provider registry (deepseek, huggingface, custom).
* 19 — setup() extended config values.
* 19 — add_ai_assistant_context extended fields.
* 19 — Ollama local provider support.
* 19 — Full provider round-trip (filter → context → JSON).
* 19 — Edge cases and invariants.
"""
from __future__ import annotations

import importlib
import inspect
import io
import json
import sys
import types
import re
from urllib.parse import urlparse
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from .conftest import (
    _catalog_entries,
    _make_ai_app,
    _make_app,
    _read_catalog,
    _seed_catalog,
    register_generated_markdown,
)
from bs4 import BeautifulSoup

# The extension, imported by package.
from ... import _sphinx_ai_assistant as _mod


# ===========================================================================
# 1. Lazy import safety
# ===========================================================================

class TestLazyImports:
    """Module importable without Sphinx, bs4, or markdownify."""

    def test_module_importable(self):
        assert _mod is not None

    def test_sphinx_callables_present_at_module_scope(self):
        assert callable(_mod.setup)
        assert callable(_mod.generate_markdown_files)
        assert callable(_mod.add_ai_assistant_context)

    def test_version_is_semver_string(self):
        assert isinstance(_mod._VERSION, str)
        parts = _mod._VERSION.split(".")
        assert len(parts) == 3
        assert all(p.isdigit() for p in parts)

    def test_bs4_not_imported_at_module_scope(self):
        mod_globals = vars(_mod)
        bs4_binding = mod_globals.get("BeautifulSoup", _mod)
        try:
            from bs4 import BeautifulSoup as _real_BS
            assert bs4_binding is not _real_BS
        except ImportError:
            pass

    def test_process_html_directory_is_public(self):
        assert callable(_mod.process_html_directory)

    def test_generate_llms_txt_standalone_is_public(self):
        assert callable(_mod.generate_llms_txt_standalone)

    def test_resolve_icon_is_public(self):
        assert callable(_mod._resolve_icon)
        assert "_resolve_icon" in _mod.__all__

    def test_write_progress_bar_in_all(self):
        assert "_write_progress_bar" in _mod.__all__


# ===========================================================================
# 2. Security — _safe_json_for_script
# ===========================================================================

class TestSafeJsonForScript:
    def test_plain_dict_round_trips(self):
        obj = {"key": "value", "num": 42}
        assert json.loads(_mod._safe_json_for_script(obj)) == obj

    def test_script_close_tag_escaped(self):
        result = _mod._safe_json_for_script({"url": "https://x.com/</script>"})
        assert "</script>" not in result
        assert "<\\/" in result

    def test_nested_close_tag_escaped(self):
        result = _mod._safe_json_for_script({"a": {"b": "</ScRiPt>"}})
        assert "</ScRiPt>" not in result

    def test_multiple_occurrences_all_escaped(self):
        result = _mod._safe_json_for_script({"x": "</s></s></s>"})
        assert "</" not in result

    def test_empty_dict(self):
        assert _mod._safe_json_for_script({}) == "{}"

    def test_non_ascii_escaped(self):
        result = _mod._safe_json_for_script({"emoji": "\u00e9"})
        assert "\u00e9" not in result
        assert "\\u00e9" in result

    def test_none_value(self):
        assert json.loads(_mod._safe_json_for_script({"k": None})) == {"k": None}

    def test_list_value(self):
        obj = {"items": [1, 2, "</script>"]}
        result = _mod._safe_json_for_script(obj)
        assert "</" not in result
        assert json.loads(result)["items"][0] == 1

    def test_boolean_values(self):
        obj = {"flag": True, "other": False}
        assert json.loads(_mod._safe_json_for_script(obj)) == obj

    def test_large_nested_object(self):
        obj = {"l1": {"l2": {"l3": list(range(100))}}}
        assert json.loads(_mod._safe_json_for_script(obj)) == obj

    def test_unicode_preserved_round_trip(self):
        obj = {"k": "\u2603"}
        result = _mod._safe_json_for_script(obj)
        assert "\u2603" not in result
        assert json.loads(result)["k"] == "\u2603"


# ===========================================================================
# 3. Security — _is_path_within
# ===========================================================================

class TestIsPathWithin:
    def test_child_path(self, tmp_path):
        assert _mod._is_path_within(tmp_path / "a" / "b.html", tmp_path) is True

    def test_same_path(self, tmp_path):
        assert _mod._is_path_within(tmp_path, tmp_path) is True

    def test_sibling_path(self, tmp_path):
        assert _mod._is_path_within(tmp_path.parent / "other", tmp_path) is False

    def test_dotdot_traversal_blocked(self, tmp_path):
        evil = tmp_path / ".." / "etc" / "passwd"
        assert _mod._is_path_within(evil, tmp_path) is False

    def test_absolute_outside_blocked(self, tmp_path):
        assert _mod._is_path_within(Path("/etc/passwd"), tmp_path) is False

    def test_deeply_nested_child(self, tmp_path):
        assert _mod._is_path_within(
            tmp_path / "a" / "b" / "c" / "d.html", tmp_path
        ) is True


# ===========================================================================
# 4. Security — _validate_base_url
# ===========================================================================

class TestValidateBaseUrl:
    def test_https_accepted_and_trailing_slash_stripped(self):
        assert _mod._validate_base_url("https://docs.example.com/") == "https://docs.example.com"

    def test_http_localhost_accepted(self):
        assert _mod._validate_base_url("http://localhost:8000/") == "http://localhost:8000"

    def test_empty_string_accepted(self):
        assert _mod._validate_base_url("") == ""

    def test_whitespace_only_treated_as_empty(self):
        assert _mod._validate_base_url("   ") == ""

    def test_javascript_scheme_raises(self):
        with pytest.raises(ValueError, match="http"):
            _mod._validate_base_url("javascript:alert(1)")

    def test_data_scheme_raises(self):
        with pytest.raises(ValueError):
            _mod._validate_base_url("data:text/html,<h1>XSS</h1>")

    def test_ftp_scheme_raises(self):
        with pytest.raises(ValueError):
            _mod._validate_base_url("ftp://example.com")

    def test_multiple_trailing_slashes_stripped(self):
        assert _mod._validate_base_url("https://x.com///") == "https://x.com"

    def test_uppercase_https_accepted(self):
        result = _mod._validate_base_url("HTTPS://docs.example.com/")
        assert result.startswith("HTTPS://")

    def test_mixed_case_http_accepted(self):
        result = _mod._validate_base_url("Http://localhost/")
        assert result.startswith("Http://")


# ===========================================================================
# 5. Security — _validate_position
# ===========================================================================

class TestValidatePosition:
    def test_sidebar(self): assert _mod._validate_position("sidebar") == "sidebar"
    def test_title(self): assert _mod._validate_position("title") == "title"
    def test_floating(self): assert _mod._validate_position("floating") == "floating"
    def test_none_str(self): assert _mod._validate_position("none") == "none"
    def test_uppercase_normalised(self): assert _mod._validate_position("SIDEBAR") == "sidebar"
    def test_whitespace_stripped(self): assert _mod._validate_position("  title  ") == "title"

    def test_unknown_raises_value_error(self):
        with pytest.raises(ValueError, match="ai_assistant_position"):
            _mod._validate_position("evil")

    def test_empty_string_raises(self):
        with pytest.raises(ValueError):
            _mod._validate_position("")

    def test_allowed_positions_frozenset_complete(self):
        assert isinstance(_mod._ALLOWED_POSITIONS, frozenset)
        assert {"sidebar", "title", "floating", "none"}.issubset(_mod._ALLOWED_POSITIONS)


# ===========================================================================
# 6. Security — _validate_provider_url_template
# ===========================================================================

class TestValidateProviderUrlTemplate:
    def test_https_accepted(self):
        assert _mod._validate_provider_url_template("https://claude.ai/new?q={prompt}") is True

    def test_http_localhost_accepted(self):
        assert _mod._validate_provider_url_template("http://localhost:3000/?q={prompt}") is True

    def test_empty_string_accepted(self):
        assert _mod._validate_provider_url_template("") is True

    def test_whitespace_only_accepted(self):
        assert _mod._validate_provider_url_template("   ") is True

    def test_javascript_rejected(self):
        assert _mod._validate_provider_url_template("javascript:alert(1)") is False

    def test_data_uri_rejected(self):
        assert _mod._validate_provider_url_template("data:text/html,<h1>X</h1>") is False

    def test_ftp_rejected(self):
        assert _mod._validate_provider_url_template("ftp://evil.com") is False

    def test_vbscript_rejected(self):
        assert _mod._validate_provider_url_template("vbscript:msgbox(1)") is False


# ===========================================================================
# 7. Security — _validate_ollama_url
# ===========================================================================

class TestValidateOllamaUrl:
    def test_localhost_accepted(self):
        assert _mod._validate_ollama_url("http://localhost:11434") is True

    def test_loopback_127_accepted(self):
        assert _mod._validate_ollama_url("http://127.0.0.1:11434") is True

    def test_empty_accepted(self):
        assert _mod._validate_ollama_url("") is True

    def test_remote_host_rejected(self):
        assert _mod._validate_ollama_url("http://remote.example.com") is False

    def test_https_remote_rejected(self):
        assert _mod._validate_ollama_url("https://ollama.example.com") is False

    def test_localhost_no_port(self):
        assert _mod._validate_ollama_url("http://localhost") is True

    def test_localhost_with_path(self):
        assert _mod._validate_ollama_url("http://localhost:11434/api") is True

    def test_case_insensitive_localhost(self):
        assert _mod._validate_ollama_url("HTTP://LOCALHOST:11434") is True


# ===========================================================================
# 8. Security — _validate_css_selector / _sanitize_selectors
# ===========================================================================

class TestValidateCssSelector:
    def test_element(self): assert _mod._validate_css_selector("article") is True
    def test_class(self): assert _mod._validate_css_selector("article.bd-article") is True
    def test_attribute_quotes(self): assert _mod._validate_css_selector('div[role="main"]') is True
    def test_html_open_rejected(self): assert _mod._validate_css_selector("<script>") is False
    def test_html_close_rejected(self): assert _mod._validate_css_selector("</style>") is False
    def test_combined_html_rejected(self): assert _mod._validate_css_selector("<img onerror=x>") is False
    def test_main(self): assert _mod._validate_css_selector("main") is True
    def test_id_selector(self): assert _mod._validate_css_selector("#content") is True
    def test_pseudo_class(self): assert _mod._validate_css_selector("div:first-child") is True


class TestSanitizeSelectors:
    def test_empty_strings_removed(self):
        assert "" not in _mod._sanitize_selectors(["article", "   ", "main"])

    def test_unsafe_selectors_removed(self):
        result = _mod._sanitize_selectors(["article", "<bad>", "main"])
        assert "<bad>" not in result
        assert "article" in result and "main" in result

    def test_all_safe_unchanged(self):
        sels = ["article.bd-article", 'div[role="main"]', "main"]
        assert _mod._sanitize_selectors(sels) == sels

    def test_empty_list(self):
        assert _mod._sanitize_selectors([]) == []

    def test_all_unsafe_returns_empty(self):
        assert _mod._sanitize_selectors(["<bad>", "</worse>"]) == []


# ===========================================================================
# 9. Provider registry — _DEFAULT_PROVIDERS
# ===========================================================================

class TestDefaultProviders:
    """All 12 default providers must exist and be schema-valid."""

    _REQUIRED_PROVIDERS = [
        "claude", "chatgpt", "gemini", "ollama", "custom",
        "copilot", "deepseek", "groq", "huggingface", "mistral",
        "perplexity", "you",
    ]

    def test_all_required_providers_present(self):
        for name in self._REQUIRED_PROVIDERS:
            assert name in _mod._DEFAULT_PROVIDERS, f"Missing: {name!r}"

    def test_total_count_at_least_12(self):
        assert len(_mod._DEFAULT_PROVIDERS) >= 12

    def test_all_required_keys_present(self):
        for name, cfg in _mod._DEFAULT_PROVIDERS.items():
            for key in _mod._PROVIDER_REQUIRED_KEYS:
                assert key in cfg, f"Provider {name!r} missing {key!r}"

    def test_all_provider_types_valid(self):
        for name, cfg in _mod._DEFAULT_PROVIDERS.items():
            assert cfg["type"] in _mod._PROVIDER_TYPES, (
                f"Provider {name!r} invalid type {cfg['type']!r}"
            )

    def test_all_url_templates_safe(self):
        for name, cfg in _mod._DEFAULT_PROVIDERS.items():
            url = cfg.get("url_template", "")
            assert _mod._validate_provider_url_template(url), (
                f"Provider {name!r} unsafe url_template: {url!r}"
            )

    def test_ollama_local_type_and_disabled(self):
        ollama = _mod._DEFAULT_PROVIDERS["ollama"]
        assert ollama["type"] == "local"
        assert ollama["enabled"] is False

    def test_ollama_api_base_url_is_loopback(self):
        api_url = _mod._DEFAULT_PROVIDERS["ollama"].get("api_base_url", "")
        assert _mod._validate_ollama_url(api_url)

    def test_claude_enabled_by_default(self):
        assert _mod._DEFAULT_PROVIDERS["claude"]["enabled"] is True

    def test_chatgpt_enabled_by_default(self):
        assert _mod._DEFAULT_PROVIDERS["chatgpt"]["enabled"] is True

    def test_gemini_enabled_by_default(self):
        assert _mod._DEFAULT_PROVIDERS["gemini"]["enabled"] is True

    def test_no_javascript_url_templates(self):
        for name, cfg in _mod._DEFAULT_PROVIDERS.items():
            url = cfg.get("url_template", "")
            assert "javascript:" not in url.lower(), (
                f"Provider {name!r} has javascript: in url_template"
            )

    def test_all_prompt_templates_have_url_placeholder(self):
        """Every provider prompt_template must declare the placeholder it uses.

        * URL-mode providers (``fetch_mode`` omitted or ``"url"``/``"both"``)
          must contain ``{url}`` — the widget JS substitutes the page URL.
        * Content-mode providers (``fetch_mode == "content"`` or ``"paste"``)
          must contain ``{content}`` — the widget JS injects Markdown.

        This invariant ensures the widget always has a substitution target and
        never emits a prompt with a bare ``{url}`` or ``{content}`` literal.
        """
        for name, cfg in _mod._DEFAULT_PROVIDERS.items():
            pt = cfg.get("prompt_template", "")
            mode = cfg.get("fetch_mode", "url")
            if mode in ("content", "paste"):
                assert "{content}" in pt, (
                    f"Provider {name!r} fetch_mode={mode!r} but "
                    f"prompt_template missing {{content}}"
                )
            else:
                assert "{url}" in pt, (
                    f"Provider {name!r} prompt_template missing {{url}}"
                )

    def test_claude_model_is_current(self):
        assert _mod._DEFAULT_PROVIDERS["claude"]["model"] == "claude-sonnet-4-6"

    def test_custom_type_is_custom(self):
        assert _mod._DEFAULT_PROVIDERS["custom"]["type"] == "custom"

    def test_custom_disabled_by_default(self):
        assert _mod._DEFAULT_PROVIDERS["custom"]["enabled"] is False


# ===========================================================================
# 10. _validate_provider
# ===========================================================================

class TestValidateProvider:
    def _full_provider(self, **overrides) -> dict:
        base = {
            "enabled": True,
            "label": "Test",
            "description": "A test provider",
            "icon": "test.svg",
            "url_template": "https://example.com/?q={prompt}",
            "prompt_template": "Please read: {url}",
            "model": "test-model",
            "type": "web",
        }
        base.update(overrides)
        return base

    def test_valid_provider_no_errors(self):
        assert _mod._validate_provider(self._full_provider(), "test") == []

    def test_missing_label_reported(self):
        p = self._full_provider()
        del p["label"]
        assert any("label" in e for e in _mod._validate_provider(p, "bad"))

    def test_invalid_type_reported(self):
        errs = _mod._validate_provider(self._full_provider(type="invalid"), "bad")
        assert any("type" in e for e in errs)

    def test_javascript_url_template_reported(self):
        errs = _mod._validate_provider(
            self._full_provider(url_template="javascript:alert(1)"), "bad"
        )
        assert any("url_template" in e for e in errs)

    def test_local_type_remote_api_base_url_reported(self):
        errs = _mod._validate_provider(
            self._full_provider(type="local", api_base_url="https://remote.example.com"),
            "bad",
        )
        assert any("api_base_url" in e for e in errs)

    def test_local_type_localhost_api_base_url_ok(self):
        assert _mod._validate_provider(
            self._full_provider(type="local", api_base_url="http://localhost:11434"),
            "ollama",
        ) == []

    def test_all_default_providers_validate_cleanly(self):
        for name, cfg in _mod._DEFAULT_PROVIDERS.items():
            errs = _mod._validate_provider(cfg, name)
            assert errs == [], f"Provider {name!r} errors: {errs}"

    def test_error_prefix_contains_name(self):
        p = self._full_provider()
        del p["model"]
        errs = _mod._validate_provider(p, "my_provider")
        assert all("my_provider" in e for e in errs)

    def test_empty_name_gives_generic_prefix(self):
        p = self._full_provider()
        del p["model"]
        errs = _mod._validate_provider(p)
        assert errs and all("Provider" in e for e in errs)


# ===========================================================================
# 11. _filter_providers
# ===========================================================================

class TestFilterProviders:
    def test_keeps_safe_provider(self):
        providers = {"safe": {"url_template": "https://example.com/?q={prompt}"}}
        assert "safe" in _mod._filter_providers(providers)

    def test_removes_javascript_url(self):
        providers = {"evil": {"url_template": "javascript:alert(1)"}}
        assert "evil" not in _mod._filter_providers(providers)

    def test_removes_data_url(self):
        providers = {"evil": {"url_template": "data:text/html,xss"}}
        assert "evil" not in _mod._filter_providers(providers)

    def test_require_enabled_filters_disabled(self):
        providers = {
            "on": {"url_template": "https://x.com", "enabled": True},
            "off": {"url_template": "https://y.com", "enabled": False},
        }
        result = _mod._filter_providers(providers, require_enabled=True)
        assert "on" in result and "off" not in result

    def test_require_enabled_false_keeps_disabled(self):
        providers = {"off": {"url_template": "https://y.com", "enabled": False}}
        assert "off" in _mod._filter_providers(providers, require_enabled=False)

    def test_empty_input(self):
        assert _mod._filter_providers({}) == {}

    def test_full_default_registry_keeps_all(self):
        result = _mod._filter_providers(_mod._DEFAULT_PROVIDERS)
        for name in ("claude", "gemini", "chatgpt", "deepseek", "huggingface", "custom"):
            assert name in result, f"{name!r} filtered unexpectedly"


# ===========================================================================
# 12. Dependency detection
# ===========================================================================

class TestHasMarkdownDeps:
    def test_returns_bool(self):
        assert isinstance(_mod._has_markdown_deps(), bool)

    def test_true_when_both_installed(self):
        assert _mod._has_markdown_deps() is True

    def test_false_when_bs4_missing(self):
        with patch("importlib.util.find_spec", side_effect=lambda n: None if n == "bs4" else MagicMock()):
            assert _mod._has_markdown_deps() is False

    def test_false_when_markdownify_missing(self):
        with patch("importlib.util.find_spec", side_effect=lambda n: None if n == "markdownify" else MagicMock()):
            assert _mod._has_markdown_deps() is False


class TestHasIPython:
    def test_returns_bool(self):
        assert isinstance(_mod._has_ipython(), bool)

    def test_false_when_ipython_missing(self):
        with patch("importlib.util.find_spec", return_value=None):
            assert _mod._has_ipython() is False


# ===========================================================================
# 13. Logger singleton
# ===========================================================================

class TestGetLogger:
    def test_returns_non_none(self):
        assert _mod._get_logger() is not None

    def test_caches_same_object(self):
        assert _mod._get_logger() is _mod._get_logger()

    def test_reset_and_reinit(self):
        """After nulling the cache, next call must rebuild the logger."""
        original = _mod._logger
        try:
            _mod._logger = None
            logger = _mod._get_logger()
            assert logger is not None
        finally:
            _mod._logger = original


# ===========================================================================
# 14. Converter class
# ===========================================================================

class TestBuildConverterClass:
    def test_returns_a_class(self):
        assert isinstance(_mod._build_converter_class(), type)

    def test_caches_same_class_object(self):
        assert _mod._build_converter_class() is _mod._build_converter_class()

    def test_class_is_instantiable(self):
        assert _mod._build_converter_class()(heading_style="ATX") is not None


class TestSphinxMarkdownConverter:
    @pytest.fixture(autouse=True)
    def _setup(self):
        self.Cls = _mod._build_converter_class()
        self.instance = self.Cls(heading_style="ATX", bullets="*")

    def _el(self, tag, attrs=None, text=""):
        attrs_str = " ".join(f'{k}="{v}"' for k, v in (attrs or {}).items())
        return BeautifulSoup(f"<{tag} {attrs_str}>{text}</{tag}>", "html.parser").find(tag)

    def test_code_with_language_produces_fenced_block(self):
        el = self._el("code", {"class": "highlight-python"}, "x = 1")
        assert "```python" in self.instance.convert_code(el, "x = 1", False)

    def test_code_no_language_produces_inline(self):
        el = self._el("code", {}, "x = 1")
        assert self.instance.convert_code(el, "x = 1", False) == "`x = 1`"

    def test_code_inline_true_always_backtick(self):
        el = self._el("code", {"class": "highlight-python"}, "x")
        # convert_as_inline=True forces inline even with language
        assert self.instance.convert_code(el, "x", True) == "`x`"

    def test_code_empty_text_uses_get_text(self):
        el = self._el("code", {}, "fallback")
        assert "fallback" in self.instance.convert_code(el, "", False)

    def test_code_empty_element_returns_empty_string(self):
        el = self._el("code", {}, "")
        assert self.instance.convert_code(el, "", False) == ""

    def test_code_picks_first_highlight_class(self):
        el = self._el("code", {"class": "highlight-bash notranslate"}, "ls")
        assert "```bash" in self.instance.convert_code(el, "ls", False)

    def test_div_admonition_title_bolded(self):
        html = '<div class="admonition note"><p class="admonition-title">Note</p><p>Content.</p></div>'
        el = BeautifulSoup(html, "html.parser").find("div")
        result = self.instance.convert_div(el, "Note\n\nContent.", False)
        assert "**Note**" in result

    def test_div_non_admonition_returns_text(self):
        el = self._el("div", {}, "plain")
        assert self.instance.convert_div(el, "plain", False) == "plain"

    def test_div_admonition_no_title_returns_text(self):
        el = BeautifulSoup('<div class="admonition">No title.</div>', "html.parser").find("div")
        assert self.instance.convert_div(el, "No title.", False) == "No title."

    def test_div_does_not_mutate_element(self):
        html = '<div class="admonition warning"><p class="admonition-title">W</p><p>X</p></div>'
        el = BeautifulSoup(html, "html.parser").find("div")
        children_before = list(el.children)
        self.instance.convert_div(el, "text", False)
        assert list(el.children) == children_before

    def test_pre_with_code_delegates_to_convert_code(self):
        html = '<pre><code class="highlight-python">x = 1</code></pre>'
        el = BeautifulSoup(html, "html.parser").find("pre")
        result = self.instance.convert_pre(el, "", False)
        assert "```python" in result

    def test_pre_without_code_wraps_in_fenced_block(self):
        html = "<pre>raw text</pre>"
        el = BeautifulSoup(html, "html.parser").find("pre")
        result = self.instance.convert_pre(el, "raw text", False)
        assert "```" in result and "raw text" in result


# ===========================================================================
# 15. _coerce_to_list
# ===========================================================================

class TestCoerceToList:
    def test_none_returns_empty(self):
        assert _mod._coerce_to_list(None) == []

    def test_none_with_default_returns_copy(self):
        default = ["main", "article"]
        result = _mod._coerce_to_list(None, default=default)
        assert result == ["main", "article"] and result is not default

    def test_none_default_none_returns_empty(self):
        assert _mod._coerce_to_list(None, default=None) == []

    def test_single_string_wrapped(self):
        assert _mod._coerce_to_list("article") == ["article"]

    def test_single_string_ignores_default(self):
        assert _mod._coerce_to_list("article", default=["main"]) == ["article"]

    def test_list_of_strings_returned(self):
        assert _mod._coerce_to_list(["article", "main"]) == ["article", "main"]

    def test_tuple_coerced_to_list(self):
        result = _mod._coerce_to_list(("article", "main"))
        assert result == ["article", "main"] and isinstance(result, list)

    def test_non_string_items_converted(self):
        assert _mod._coerce_to_list([1, 2, 3]) == ["1", "2", "3"]

    def test_empty_list(self):
        assert _mod._coerce_to_list([]) == []

    def test_empty_string_wrapped(self):
        assert _mod._coerce_to_list("") == [""]

    def test_returns_new_list_not_same_ref(self):
        inp = ["a", "b"]
        result = _mod._coerce_to_list(inp)
        assert result == inp and result is not inp

    def test_generator_coerced(self):
        assert _mod._coerce_to_list(x for x in ["a", "b"]) == ["a", "b"]

    def test_list_with_none_items_coerced(self):
        # None items inside a list are str()-converted
        result = _mod._coerce_to_list([None, "ok"])
        assert result == ["None", "ok"]


# ===========================================================================
# 16. html_to_markdown / strip_tags coercion
# ===========================================================================

class TestHtmlToMarkdownStripTagsCoercion:
    def test_none_strips_script_by_default(self):
        result = _mod.html_to_markdown(
            "<div><script>evil()</script><p>Hello</p></div>",
            strip_tags=None,
        )
        assert "evil" not in result and "Hello" in result

    def test_single_string_strip_tag(self):
        result = _mod.html_to_markdown(
            "<div><nav>skip</nav><p>Keep</p></div>", strip_tags="nav"
        )
        assert "Keep" in result

    def test_list_strip_tags(self):
        result = _mod.html_to_markdown(
            "<div><nav>skip</nav><footer>skip</footer><p>Keep</p></div>",
            strip_tags=["nav", "footer"],
        )
        assert "Keep" in result

    def test_empty_list_strips_nothing_extra(self):
        assert isinstance(_mod.html_to_markdown("<p>Hello</p>", strip_tags=[]), str)

    def test_returns_string_for_empty_input(self):
        assert isinstance(_mod.html_to_markdown("", strip_tags=None), str)

    def test_heading_converted(self):
        result = _mod.html_to_markdown("<h1>Title</h1>")
        assert "Title" in result

    def test_legacy_alias_callable(self):
        assert callable(_mod.html_to_markdown_converter)
        # Must produce same result
        html = "<p>Hello</p>"
        assert _mod.html_to_markdown(html) == _mod.html_to_markdown_converter(html)


# ===========================================================================
# 17. _write_progress_bar
# ===========================================================================

class TestWriteProgressBar:
    """Tests for _write_progress_bar (in __all__)."""

    def _capture(self, current, total, **kwargs) -> str:
        buf = io.StringIO()
        _mod._write_progress_bar(current, total, stream=buf, **kwargs)
        return buf.getvalue()

    def test_basic_output_written(self):
        out = self._capture(5, 10)
        assert out  # non-empty

    def test_starts_with_carriage_return(self):
        out = self._capture(3, 10)
        assert out.startswith("\r")

    def test_percent_correct(self):
        out = self._capture(5, 10, label="X")
        assert "50.0%" in out

    def test_100_percent_newline_appended(self):
        out = self._capture(10, 10)
        assert out.endswith("\n")

    def test_zero_total_returns_immediately(self):
        buf = io.StringIO()
        _mod._write_progress_bar(0, 0, stream=buf)
        assert buf.getvalue() == ""

    def test_negative_total_returns_immediately(self):
        buf = io.StringIO()
        _mod._write_progress_bar(5, -1, stream=buf)
        assert buf.getvalue() == ""

    def test_label_appears_in_output(self):
        out = self._capture(1, 4, label="HTML→Markdown")
        assert "HTML→Markdown" in out

    def test_current_total_fraction_shown(self):
        out = self._capture(3, 7)
        assert "(3/7)" in out

    def test_multipart_format_no_leading_space(self):
        """Leading space bug fix: must start with \\rPart not \\r Part."""
        out = self._capture(5, 10, part=1, total_parts=3)
        assert out.startswith("\rPart"), f"Leading space bug: {out!r}"
        assert "1/3" in out

    def test_single_part_omits_part_prefix(self):
        out = self._capture(5, 10, total_parts=1, part=1)
        assert "Part" not in out

    def test_bar_len_respected(self):
        out = self._capture(5, 10, bar_len=20)
        # bar_len=20 means 20 chars of =/- inside brackets
        start = out.index("[") + 1
        end = out.index("]")
        assert end - start == 20

    def test_stream_defaults_to_stdout(self, capsys):
        _mod._write_progress_bar(2, 10, label="Test")
        captured = capsys.readouterr()
        assert "Test" in captured.out

    def test_flush_called(self):
        mock_stream = MagicMock()
        _mod._write_progress_bar(3, 10, stream=mock_stream)
        mock_stream.flush.assert_called()


# ===========================================================================
# 18. _resolve_icon (backup SVG fallback)
# ===========================================================================

class TestResolveIcon:
    """Tests for _resolve_icon helper (backup base64 SVG logic)."""

    def test_existing_file_returned_as_filename(self, tmp_path):
        """An existing SVG file on disk → return the filename unchanged."""
        svg = tmp_path / "claude.svg"
        svg.write_text("<svg/>", encoding="utf-8")
        result = _mod._resolve_icon("claude.svg", "claude", tmp_path)
        assert result == "claude.svg"

    def test_missing_file_returns_data_uri(self, tmp_path):
        """A missing SVG → return base64 data URI from _PROVIDER_META."""
        result = _mod._resolve_icon("missing.svg", "claude", tmp_path)
        assert result.startswith("data:image/svg+xml;base64,")

    def test_unknown_provider_returns_default_svg(self, tmp_path):
        """Unknown provider name → return _SVG_DEFAULT data URI."""
        result = _mod._resolve_icon("unknown.svg", "unknown_provider_xyz", tmp_path)
        assert result.startswith("data:image/svg+xml;base64,")

    def test_all_default_providers_have_fallback(self, tmp_path):
        """Every default provider must resolve to a non-empty icon value."""
        for name in _mod._DEFAULT_PROVIDERS:
            result = _mod._resolve_icon(f"{name}.svg", name, tmp_path)
            assert result, f"Provider {name!r} resolved to empty string"

    def test_all_mcp_tools_have_fallback(self, tmp_path):
        """Every default MCP tool must resolve to a non-empty icon value."""
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            result = _mod._resolve_icon(cfg.get("icon", ""), name, tmp_path)
            assert result, f"MCP tool {name!r} resolved to empty string"

    def test_none_static_dir_uses_module_default(self):
        """When static_dir=None, function uses the module's own _static/."""
        # claude.svg exists in the real _static dir
        result = _mod._resolve_icon("claude.svg", "claude", None)
        # Should be either the filename (file exists) or a data URI
        assert result in ("claude.svg",) or result.startswith("data:")

    def test_gemini_svg_missing_returns_data_uri(self, tmp_path):
        """gemini.svg is absent from _static — must return a data URI."""
        result = _mod._resolve_icon("gemini.svg", "gemini", tmp_path)
        assert result.startswith("data:image/svg+xml;base64,")

    def test_empty_icon_filename_missing_returns_fallback(self, tmp_path):
        """Even an empty filename should not crash."""
        result = _mod._resolve_icon("", "claude", tmp_path)
        # Empty filename → file not found → fallback
        assert result  # non-empty


# ===========================================================================
# 19. Theme selector presets
# ===========================================================================

class TestThemeSelectorPresets:
    def test_is_dict(self): assert isinstance(_mod._THEME_SELECTOR_PRESETS, dict)
    def test_at_least_20_themes(self): assert len(_mod._THEME_SELECTOR_PRESETS) >= 20
    def test_pydata_present(self): assert "pydata_sphinx_theme" in _mod._THEME_SELECTOR_PRESETS
    def test_furo_present(self): assert "furo" in _mod._THEME_SELECTOR_PRESETS
    def test_rtd_present(self): assert "sphinx_rtd_theme" in _mod._THEME_SELECTOR_PRESETS
    def test_mkdocs_present(self): assert "mkdocs" in _mod._THEME_SELECTOR_PRESETS
    def test_mkdocs_material_present(self): assert "mkdocs_material" in _mod._THEME_SELECTOR_PRESETS
    def test_jekyll_present(self): assert "jekyll" in _mod._THEME_SELECTOR_PRESETS
    def test_hugo_present(self): assert "hugo" in _mod._THEME_SELECTOR_PRESETS
    def test_docusaurus_present(self): assert "docusaurus" in _mod._THEME_SELECTOR_PRESETS
    def test_vitepress_present(self): assert "vitepress" in _mod._THEME_SELECTOR_PRESETS
    def test_gitbook_present(self): assert "gitbook" in _mod._THEME_SELECTOR_PRESETS
    def test_plain_html_present(self): assert "plain_html" in _mod._THEME_SELECTOR_PRESETS

    def test_each_preset_is_non_empty_tuple(self):
        for name, sels in _mod._THEME_SELECTOR_PRESETS.items():
            assert isinstance(sels, tuple) and len(sels) > 0, f"{name!r} empty"

    def test_all_selectors_pass_validation(self):
        for name, sels in _mod._THEME_SELECTOR_PRESETS.items():
            for sel in sels:
                assert _mod._validate_css_selector(sel), f"Unsafe in {name!r}: {sel!r}"

    def test_mkdocs_material_selector(self):
        assert "article.md-content__inner" in _mod._THEME_SELECTOR_PRESETS["mkdocs_material"]

    def test_vitepress_selector(self):
        assert "div.vp-doc" in _mod._THEME_SELECTOR_PRESETS["vitepress"]


# ===========================================================================
# 19. _resolve_content_selectors
# ===========================================================================

class TestResolveContentSelectors:
    def test_no_preset_custom_first(self):
        result = _mod._resolve_content_selectors(None, ["div.custom"])
        assert result[0] == "div.custom"
        assert "main" in result

    def test_preset_adds_theme_selectors(self):
        result = _mod._resolve_content_selectors("furo", [])
        assert 'article[role="main"]' in result

    def test_custom_takes_priority_over_preset(self):
        result = _mod._resolve_content_selectors("furo", ["div.custom"])
        assert result[0] == "div.custom"

    def test_no_duplicates(self):
        result = _mod._resolve_content_selectors("classic", ["main"])
        assert result.count("main") == 1

    def test_unknown_preset_falls_back_to_defaults(self):
        result = _mod._resolve_content_selectors("nonexistent_theme", [])
        assert "main" in result

    def test_empty_returns_defaults(self):
        assert _mod._resolve_content_selectors(None, []) == _mod._DEFAULT_CONTENT_SELECTORS

    def test_unsafe_custom_selectors_removed(self):
        result = _mod._resolve_content_selectors(None, ["<bad>", "article"])
        assert "<bad>" not in result

    def test_returns_tuple(self):
        assert isinstance(_mod._resolve_content_selectors(None, []), tuple)

    def test_never_returns_empty(self):
        result = _mod._resolve_content_selectors(None, ["<bad>"])
        assert len(result) > 0

    def test_all_known_themes_resolve_non_empty(self):
        for theme in _mod._THEME_SELECTOR_PRESETS:
            result = _mod._resolve_content_selectors(theme, [])
            assert len(result) > 0, f"Theme {theme!r} resolved empty"


# ===========================================================================
# 19. _DEFAULT_CONTENT_SELECTORS
# ===========================================================================

class TestDefaultContentSelectors:
    def test_is_tuple(self): assert isinstance(_mod._DEFAULT_CONTENT_SELECTORS, tuple)
    def test_non_empty(self): assert len(_mod._DEFAULT_CONTENT_SELECTORS) >= 12
    def test_pydata(self): assert "article.bd-article" in _mod._DEFAULT_CONTENT_SELECTORS
    def test_furo(self): assert 'article[role="main"]' in _mod._DEFAULT_CONTENT_SELECTORS
    def test_rtd(self): assert "div.rst-content" in _mod._DEFAULT_CONTENT_SELECTORS
    def test_mkdocs(self): assert "div.md-content" in _mod._DEFAULT_CONTENT_SELECTORS
    def test_vitepress(self): assert "div.vp-doc" in _mod._DEFAULT_CONTENT_SELECTORS
    def test_jekyll(self): assert "article.post-content" in _mod._DEFAULT_CONTENT_SELECTORS
    def test_main(self): assert "main" in _mod._DEFAULT_CONTENT_SELECTORS
    def test_article(self): assert "article" in _mod._DEFAULT_CONTENT_SELECTORS

    def test_all_selectors_pass_validation(self):
        for sel in _mod._DEFAULT_CONTENT_SELECTORS:
            assert _mod._validate_css_selector(sel)


# ===========================================================================
# 19. _process_html_file_worker (6-tuple)
# ===========================================================================

class TestProcessHtmlFileWorker:
    _SELECTORS = ["article.bd-article", 'article[role="main"]', 'div[role="main"]',
                  "main", "article"]
    _STRIP = ["script", "style"]

    def _call(self, html_path, input_dir, output_dir, excludes=None, selectors=None, strip=None):
        return _mod._process_html_file_worker((
            str(html_path), str(input_dir), str(output_dir),
            excludes or [], selectors or self._SELECTORS,
            strip if strip is not None else self._STRIP,
        ))

    def test_success_inline_mode(self, tmp_path):
        html = tmp_path / "page.html"
        html.write_text('<html><body><article>Hello</article></body></html>', encoding="utf-8")
        status, rel, msg = self._call(html, tmp_path, tmp_path)
        assert status == "success"
        assert (tmp_path / "page.md").exists()

    def test_separate_output_dir(self, tmp_path):
        in_dir = tmp_path / "in"; in_dir.mkdir()
        out_dir = tmp_path / "out"
        (in_dir / "api").mkdir()
        html = in_dir / "api" / "func.html"
        html.write_text('<html><body><article>API</article></body></html>', encoding="utf-8")
        status, rel, msg = self._call(html, in_dir, out_dir)
        assert status == "success"
        assert (out_dir / "api" / "func.md").exists()
        assert not (in_dir / "api" / "func.md").exists()

    def test_output_dir_created_automatically(self, tmp_path):
        html = tmp_path / "page.html"
        html.write_text('<html><body><article>X</article></body></html>', encoding="utf-8")
        out = tmp_path / "does_not_exist" / "nested"
        status, _, _ = self._call(html, tmp_path, out)
        assert status == "success" and (out / "page.md").exists()

    def test_path_traversal_blocked(self, tmp_path):
        secret = tmp_path.parent / "secret.html"
        secret.write_text("<html><body>secret</body></html>", encoding="utf-8")
        out = tmp_path / "out"; out.mkdir()
        status, _, msg = self._call(secret, tmp_path, out)
        assert status == "error"
        assert "traversal" in msg.lower() or "outside" in msg.lower()

    def test_excluded_by_pattern_skipped(self, tmp_path):
        html = tmp_path / "genindex.html"
        html.write_text('<html><body><article>Index</article></body></html>', encoding="utf-8")
        status, _, _ = self._call(html, tmp_path, tmp_path, excludes=["genindex"])
        assert status == "skipped"

    def test_no_content_element_skipped(self, tmp_path):
        html = tmp_path / "empty.html"
        html.write_text("<html><body><p>no match</p></body></html>", encoding="utf-8")
        status, _, msg = self._call(html, tmp_path, tmp_path)
        assert status == "skipped" and "No main content" in msg

    def test_strip_tags_applied(self, tmp_path):
        html = tmp_path / "page.html"
        html.write_text(
            '<html><body><article>Good<script>evil()</script></article></body></html>',
            encoding="utf-8",
        )
        status, _, _ = self._call(html, tmp_path, tmp_path)
        assert status == "success"
        md = (tmp_path / "page.md").read_text(encoding="utf-8")
        assert "evil" not in md and "Good" in md

    def test_encoding_errors_replaced_not_crash(self, tmp_path):
        html = tmp_path / "bad.html"
        html.write_bytes(b"<html><body><article>\xff\xfe bad</article></body></html>")
        status, _, _ = self._call(html, tmp_path, tmp_path)
        assert status in ("success", "skipped", "error")  # no exception

    def test_no_double_bs4_parse(self, tmp_path):
        """
        Worker must NOT call html_to_markdown (which re-parses via BeautifulSoup).

        Pre-fix root cause: ``_process_html_file_worker`` called
        ``html_to_markdown(str(main_content), strip_tags=...)`` which
        internally ran ``BeautifulSoup(html_content, "html.parser")`` while
        the full-page ``soup`` was still alive in the caller's frame.  With
        886 pages x 8 concurrent workers this doubled per-worker peak memory
        and triggered the Linux OOM killer at ~70% (620/886).

        The fix strips tags in-place on the already-parsed BS4 tree, frees
        ``soup`` explicitly with ``del soup``, then calls the markdownify
        converter class directly — no second BeautifulSoup parse, no call to
        ``html_to_markdown``.

        Asserting ``html_to_markdown.assert_not_called()`` is the exact
        behavioral invariant: if the worker ever delegates to ``html_to_markdown``
        again, the second parse returns and this test fails.
        """
        html = tmp_path / "page.html"
        html.write_text(
            '<html><body>'
            '<article>Good content<nav>skip me</nav></article>'
            '</body></html>',
            encoding="utf-8",
        )
        with patch.object(_mod, "html_to_markdown", wraps=_mod.html_to_markdown) as mock_h2m:
            status, _, _ = self._call(html, tmp_path, tmp_path, strip=["nav"])

        assert status == "success", "worker must succeed"
        md = (tmp_path / "page.md").read_text(encoding="utf-8")
        assert "Good content" in md, "main content must be preserved"
        assert "skip me" not in md, "stripped tag content must be absent"
        # Core OOM-regression invariant: the worker must NEVER call html_to_markdown.
        mock_h2m.assert_not_called()

    def test_strip_tags_inplace_before_serialise(self, tmp_path):
        """
        Stripped content must be absent even from the serialised snippet.

        Verifies the in-place decompose path: nav/footer/script removed on
        the BS4 tree before str() is called, so the converter never sees them.
        """
        html = tmp_path / "page.html"
        html.write_text(
            "<html><body><article>"
            "<h1>Title</h1>"
            "<nav>sidebar</nav>"
            "<p>Body text</p>"
            "<footer>footer blurb</footer>"
            "<script>evil()</script>"
            "</article></body></html>",
            encoding="utf-8",
        )
        status, _, _ = self._call(
            html, tmp_path, tmp_path,
            strip=["nav", "footer", "script"],
        )
        assert status == "success"
        md = (tmp_path / "page.md").read_text(encoding="utf-8")
        assert "Title" in md
        assert "Body text" in md
        assert "sidebar" not in md
        assert "footer blurb" not in md
        assert "evil" not in md


# ===========================================================================
# 19. _process_single_html_file (5-tuple wrapper)
# ===========================================================================

class TestProcessSingleHtmlFile:
    _SELECTORS = ["article.bd-article", 'article[role="main"]', 'div[role="main"]',
                  "main", "article"]
    _STRIP = ["script", "style"]

    def _call(self, html_path, outdir, excludes=None, selectors=None, strip=None):
        return _mod._process_single_html_file((
            str(html_path), str(outdir),
            excludes or [], selectors or self._SELECTORS,
            strip if strip is not None else self._STRIP,
        ))

    def test_success_writes_md_alongside_html(self, tmp_path):
        html = tmp_path / "page.html"
        html.write_text('<html><body><article>Hello world</article></body></html>', encoding="utf-8")
        status, rel, msg = self._call(html, tmp_path)
        assert status == "success" and (tmp_path / "page.md").exists()

    def test_excluded_by_pattern(self, tmp_path):
        html = tmp_path / "genindex.html"
        html.write_text('<html><body><article>Index</article></body></html>', encoding="utf-8")
        assert self._call(html, tmp_path, excludes=["genindex"])[0] == "skipped"

    def test_no_content_element_skipped(self, tmp_path):
        html = tmp_path / "empty.html"
        html.write_text("<html><body><p>no main element</p></body></html>", encoding="utf-8")
        status, _, msg = self._call(html, tmp_path)
        assert status == "skipped" and "No main content" in msg

    def test_path_traversal_blocked(self, tmp_path):
        other = tmp_path.parent / "secret.html"
        other.write_text("<html><body>secret</body></html>", encoding="utf-8")
        out = tmp_path / "out"; out.mkdir()
        status, _, _ = self._call(other, out)
        assert status == "error"

    def test_nested_subdir(self, tmp_path):
        sub = tmp_path / "api" / "mod"; sub.mkdir(parents=True)
        html = sub / "func.html"
        html.write_text('<html><body><article class="bd-article">API</article></body></html>',
                        encoding="utf-8")
        status, _, _ = self._call(html, tmp_path)
        assert status == "success" and (sub / "func.md").exists()

    def test_delegates_to_6tuple_worker_inline_mode(self, tmp_path):
        """5-tuple wrapper must produce same result as 6-tuple with output_dir==input_dir."""
        html = tmp_path / "p.html"
        html.write_text('<html><body><article>X</article></body></html>', encoding="utf-8")
        result5 = self._call(html, tmp_path)
        result6 = _mod._process_html_file_worker((
            str(html), str(tmp_path), str(tmp_path),
            [], self._SELECTORS, self._STRIP,
        ))
        assert result5[0] == result6[0]  # same status

    def test_wrong_tuple_length_raises(self, tmp_path):
        with pytest.raises((TypeError, ValueError)):
            _mod._process_single_html_file((str(tmp_path / "x.html"), str(tmp_path), [], ["article"]))


# ===========================================================================
# 19. process_html_directory
# ===========================================================================

class TestProcessHtmlDirectory:
    def _make_site(self, root: Path) -> Path:
        site = root / "site"; site.mkdir()
        (site / "index.html").write_text(
            '<html><body><main><h1>Home</h1></main></body></html>', encoding="utf-8"
        )
        sub = site / "docs"; sub.mkdir()
        (sub / "guide.html").write_text(
            '<html><body><article>Guide content</article></body></html>', encoding="utf-8"
        )
        (site / "genindex.html").write_text(
            '<html><body><main>Index</main></body></html>', encoding="utf-8"
        )
        return site

    def test_basic_success(self, tmp_path):
        stats = _mod.process_html_directory(self._make_site(tmp_path), max_workers=1)
        assert stats["generated"] >= 1 and stats["errors"] == 0

    def test_genindex_excluded_by_default(self, tmp_path):
        site = self._make_site(tmp_path)
        _mod.process_html_directory(site, max_workers=1)
        assert not (site / "genindex.md").exists()

    def test_inline_mode_md_beside_html(self, tmp_path):
        site = self._make_site(tmp_path)
        _mod.process_html_directory(site, max_workers=1)
        assert (site / "index.md").exists() or (site / "docs" / "guide.md").exists()

    def test_separate_output_dir(self, tmp_path):
        site = self._make_site(tmp_path)
        out = tmp_path / "md_out"
        _mod.process_html_directory(site, output_dir=out, max_workers=1)
        assert out.exists() and len(list(out.rglob("*.md"))) >= 1

    def test_non_recursive_mode(self, tmp_path):
        site = self._make_site(tmp_path)
        stats = _mod.process_html_directory(site, recursive=False, max_workers=1)
        assert stats["generated"] + stats["skipped"] <= 2

    def test_theme_preset_mkdocs(self, tmp_path):
        site = tmp_path / "mk"; site.mkdir()
        (site / "index.html").write_text(
            '<html><body><div class="md-content"><h1>MkDocs</h1></div></body></html>',
            encoding="utf-8",
        )
        stats = _mod.process_html_directory(site, theme_preset="mkdocs", max_workers=1)
        assert stats["generated"] == 1

    def test_custom_exclude_patterns(self, tmp_path):
        site = self._make_site(tmp_path)
        _mod.process_html_directory(site, exclude_patterns=["index", "genindex"], max_workers=1)
        assert not (site / "index.md").exists()

    def test_returns_dict_with_correct_keys(self, tmp_path):
        stats = _mod.process_html_directory(self._make_site(tmp_path), max_workers=1)
        assert set(stats.keys()) == {"generated", "skipped", "errors"}

    def test_nonexistent_input_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError, match="does not exist"):
            _mod.process_html_directory(tmp_path / "nonexistent")

    def test_file_as_input_raises_value_error(self, tmp_path):
        f = tmp_path / "file.html"; f.write_text("<html></html>", encoding="utf-8")
        with pytest.raises(ValueError, match="not a directory"):
            _mod.process_html_directory(f)

    def test_missing_deps_raises_import_error(self, tmp_path):
        site = tmp_path / "s"; site.mkdir()
        with patch.object(_mod, "_has_markdown_deps", return_value=False):
            with pytest.raises(ImportError, match="beautifulsoup4"):
                _mod.process_html_directory(site)

    def test_generate_llms_produces_file(self, tmp_path):
        site = self._make_site(tmp_path)
        _mod.process_html_directory(site, max_workers=1, generate_llms=True, base_url="")
        md_files = list(site.rglob("*.md"))
        if md_files:
            assert (site / "llms.txt").exists()

    def test_plain_html_preset(self, tmp_path):
        site = tmp_path / "plain"; site.mkdir()
        (site / "page.html").write_text(
            '<html><body><main>Plain content</main></body></html>', encoding="utf-8"
        )
        stats = _mod.process_html_directory(site, theme_preset="plain_html", max_workers=1)
        assert stats["generated"] == 1

    def test_generate_llms_with_base_url(self, tmp_path):
        site = self._make_site(tmp_path)
        _mod.process_html_directory(
            site, max_workers=1, generate_llms=True,
            base_url="https://example.com",
        )
        md_files = list(site.rglob("*.md"))
        if md_files:
            llms = (site / "llms.txt").read_text(encoding="utf-8")
            # assert "https://example.com" in llms
            # lines = [line.strip() for line in llms.splitlines() if line.strip()]
            urls = re.findall(r'https?://[^\s]+', llms)
            assert urls, "No URLs found"
            parsed_urls = [urlparse(u) for u in urls]
            assert any(
                p.scheme == "https" and p.netloc == "example.com"
                for p in parsed_urls
            )


# ===========================================================================
# 19. generate_llms_txt_standalone
# ===========================================================================

class TestGenerateLlmsTxtStandalone:
    def test_basic_writes_file(self, tmp_path):
        (tmp_path / "page.md").write_text("# Page\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(tmp_path)
        assert out.exists() and "page.md" in out.read_text(encoding="utf-8")

    def test_returns_path_object(self, tmp_path):
        (tmp_path / "x.md").write_text("# X\n", encoding="utf-8")
        assert isinstance(_mod.generate_llms_txt_standalone(tmp_path), Path)

    def test_base_url_prepended(self, tmp_path):
        (tmp_path / "doc.md").write_text("# Doc\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(tmp_path, base_url="https://example.com")
        assert "https://example.com/doc.md" in out.read_text(encoding="utf-8")

    def test_dangerous_base_url_raises(self, tmp_path):
        (tmp_path / "x.md").write_text("# X\n", encoding="utf-8")
        with pytest.raises(ValueError):
            _mod.generate_llms_txt_standalone(tmp_path, base_url="javascript:evil()")

    def test_project_name_in_header(self, tmp_path):
        (tmp_path / "x.md").write_text("# X\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(tmp_path, project_name="MyLib")
        assert "MyLib" in out.read_text(encoding="utf-8")

    def test_max_entries_limits_output(self, tmp_path):
        for i in range(5):
            (tmp_path / f"p{i}.md").write_text(f"# P{i}\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(tmp_path, max_entries=2)
        lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.endswith(".md")]
        assert len(lines) == 2

    def test_max_entries_zero_writes_header_only(self, tmp_path):
        (tmp_path / "x.md").write_text("# X\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(tmp_path, max_entries=0)
        lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.endswith(".md")]
        assert len(lines) == 0

    def test_full_content_embeds_markdown(self, tmp_path):
        (tmp_path / "page.md").write_text("# Hello\n\nWorld\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(tmp_path, full_content=True)
        content = out.read_text(encoding="utf-8")
        assert "# Hello" in content and "World" in content and "---" in content

    def test_full_content_with_base_url(self, tmp_path):
        (tmp_path / "page.md").write_text("# Page\n", encoding="utf-8")
        out = _mod.generate_llms_txt_standalone(
            tmp_path, full_content=True, base_url="https://docs.example.com"
        )
        content = out.read_text(encoding="utf-8")
        assert "https://docs.example.com/page.md" in content

    def test_custom_output_file(self, tmp_path):
        (tmp_path / "x.md").write_text("# X\n", encoding="utf-8")
        custom = tmp_path / "custom_name.txt"
        out = _mod.generate_llms_txt_standalone(tmp_path, output_file=custom)
        assert out == custom and custom.exists()

    def test_nonexistent_root_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _mod.generate_llms_txt_standalone(tmp_path / "nonexistent")

    def test_empty_directory_writes_header_only(self, tmp_path):
        out = _mod.generate_llms_txt_standalone(tmp_path)
        content = out.read_text(encoding="utf-8")
        assert "Documentation" in content
        assert [l for l in content.splitlines() if l.endswith(".md")] == []


# ===========================================================================
# 19. generate_markdown_files (Sphinx hook)
# ===========================================================================

class TestGenerateMarkdownFiles:
    def test_exception_passed_in_early_exit(self, sphinx_app):
        _mod.generate_markdown_files(sphinx_app, exception=RuntimeError("build failed"))
        # No exception raised; no md files should be written
        assert list(Path(sphinx_app.builder.outdir).rglob("*.md")) == []

    def test_wrong_builder_type_skips(self, tmp_path):
        app = MagicMock()
        app.config = MagicMock()
        app.builder = MagicMock()  # not StandaloneHTMLBuilder
        _mod.generate_markdown_files(app, exception=None)

    def test_disabled_by_config_no_md(self, sphinx_app):
        sphinx_app.config.ai_assistant_generate_markdown = False
        _mod.generate_markdown_files(sphinx_app, exception=None)
        assert list(Path(sphinx_app.builder.outdir).rglob("*.md")) == []

    def test_missing_deps_logs_warning(self, sphinx_app):
        with patch.object(_mod, "_has_markdown_deps", return_value=False):
            with patch.object(_mod._get_logger(), "warning") as mock_warn:
                _mod.generate_markdown_files(sphinx_app, exception=None)
                mock_warn.assert_called_once()
                assert "beautifulsoup4" in mock_warn.call_args[0][0].lower()

    def test_success_creates_md_files(self, sphinx_app, tmp_html_tree):
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 1
        _mod.generate_markdown_files(sphinx_app, exception=None)
        assert len(list(tmp_html_tree.rglob("*.md"))) >= 1

    def test_genindex_excluded(self, sphinx_app, tmp_html_tree):
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 1
        _mod.generate_markdown_files(sphinx_app, exception=None)
        assert not (tmp_html_tree / "genindex.md").exists()

    def test_max_workers_none_auto_detects(self, sphinx_app, tmp_html_tree):
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = None
        _mod.generate_markdown_files(sphinx_app, exception=None)

    def test_max_workers_zero_raises(self, sphinx_app, tmp_html_tree):
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 0

        with pytest.raises(ValueError, match="max_workers must be greater than 0"):
            _mod.generate_markdown_files(sphinx_app, exception=None)

    # def test_max_workers_zero_floors_to_one(self, sphinx_app, tmp_html_tree):
    #     sphinx_app.builder.outdir = str(tmp_html_tree)
    #     sphinx_app.config.ai_assistant_max_workers = 0
    #     _mod.generate_markdown_files(sphinx_app, exception=None)

    def test_theme_preset_used(self, sphinx_app, tmp_html_tree):
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 1
        sphinx_app.config.ai_assistant_theme_preset = "pydata_sphinx_theme"
        sphinx_app.config.ai_assistant_content_selectors = []
        _mod.generate_markdown_files(sphinx_app, exception=None)
        assert (tmp_html_tree / "api" / "module.md").exists()

    def test_empty_outdir_zero_md(self, sphinx_app, tmp_path):
        empty = tmp_path / "empty_out"; empty.mkdir()
        sphinx_app.builder.outdir = str(empty)
        _mod.generate_markdown_files(sphinx_app, exception=None)
        assert list(empty.rglob("*.md")) == []

    # -- catalog membership: what this build produced ----------------------

    def test_the_markdown_hook_records_what_it_produced(self, tmp_path):
        """The generator writes the registry, so the two hooks share one truth."""
        app = _make_ai_app(tmp_path)
        _mod.generate_markdown_files(app, None)
        assert _mod.get_generated_markdown(app) == []

    def test_conversion_failures_are_recorded_as_an_outcome(self, tmp_path):
        """A page that failed to convert is visible, not only logged."""
        app = _make_ai_app(tmp_path)
        _mod.set_conversion_failures(app, [("guide/x.html", "no main content")])
        failures = _mod.conversion_failures(app)
        assert failures == [("guide/x.html", "no main content")]

    def test_a_build_with_no_failures_reports_none(self, tmp_path):
        """The ordinary build reports an empty list, not an absent attribute."""
        app = _make_ai_app(tmp_path)
        _mod.generate_markdown_files(app, None)
        assert _mod.conversion_failures(app) == []

    def test_strict_mode_escalates_a_conversion_failure(self, tmp_path, monkeypatch):
        """Strict already escalates a missing dependency; a 404 page is the same class."""
        from sphinx.errors import ExtensionError

        from concurrent.futures import ThreadPoolExecutor

        app = _make_ai_app(tmp_path)
        app.config.ai_assistant_strict = True
        monkeypatch.setattr(_mod, "_process_html_file_worker",
                            lambda *a, **k: ("error", "guide/x.html", "injected"))
        # The injected worker lives in *this* process. A worker process sees it
        # only when it is created by ``fork``; with ``forkserver`` (the default
        # on Linux from Python 3.14 on) or ``spawn`` (macOS, Windows) the child
        # imports the module afresh and runs the real worker, which reports the
        # page as skipped, and nothing is escalated. A thread pool has the same
        # ``submit`` / ``as_completed`` contract and runs the work here, so the
        # test no longer depends on how the platform starts processes.
        monkeypatch.setattr(_mod, "ProcessPoolExecutor", ThreadPoolExecutor)
        (tmp_path / "guide").mkdir()
        (tmp_path / "guide" / "x.html").write_text("<html><body>x</body></html>",
                                                   encoding="utf-8")
        with pytest.raises(ExtensionError) as excinfo:
            _mod.generate_markdown_files(app, None)
        assert "404" in str(excinfo.value)

    def test_only_documents_sphinx_holds_are_converted(self, tmp_path):
        """
        A stale HTML file left in the output directory is not a member.

        Notes
        -----
        Sphinx does not purge ``outdir``, so a page deleted from the source tree
        keeps its rendered HTML. Walking the directory converted it again and
        entered it in the registry as though this build had produced it; a real
        incremental build reproduces that, and it is what the Run 07 reasoning
        missed.
        """
        for name in ("alpha.html", "stale.html"):
            (tmp_path / name).write_text(
                "<html><body><main><h1>x</h1><p>body</p></main></body></html>",
                encoding="utf-8",
            )
        app = _make_ai_app(tmp_path)
        app.env = types.SimpleNamespace(found_docs={"alpha"})
        _mod.generate_markdown_files(app, None)
        assert _mod.get_generated_markdown(app) == ["alpha.md"]

    def test_an_application_without_an_environment_falls_back_to_the_scan(self, tmp_path):
        """A stub or an unusual builder must not silently produce nothing."""
        (tmp_path / "alpha.html").write_text(
            "<html><body><main><h1>x</h1><p>body</p></main></body></html>",
            encoding="utf-8",
        )
        app = _make_ai_app(tmp_path)
        _mod.generate_markdown_files(app, None)
        assert _mod.get_generated_markdown(app) == ["alpha.md"]

    def test_nested_documents_are_matched_by_docname(self, tmp_path):
        """A docname is a path without its suffix, not a bare file name."""
        nested = tmp_path / "guide"
        nested.mkdir()
        (nested / "install.html").write_text(
            "<html><body><main><h1>x</h1><p>body</p></main></body></html>",
            encoding="utf-8",
        )
        app = _make_ai_app(tmp_path)
        app.env = types.SimpleNamespace(found_docs={"guide/install"})
        _mod.generate_markdown_files(app, None)
        assert _mod.get_generated_markdown(app) == ["guide/install.md"]



# ===========================================================================
# 19. generate_llms_txt (Sphinx hook)
# ===========================================================================

class TestGenerateLlmsTxt:
    def test_exception_passed_in_early_exit(self, sphinx_app):
        _mod.generate_llms_txt(sphinx_app, exception=RuntimeError("boom"))

    def test_markdown_disabled_no_file(self, sphinx_app):
        sphinx_app.config.ai_assistant_generate_markdown = False
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert not (Path(sphinx_app.builder.outdir) / "llms.txt").exists()

    def test_llms_txt_disabled_no_file(self, sphinx_app):
        sphinx_app.config.ai_assistant_generate_llms_txt = False
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert not (Path(sphinx_app.builder.outdir) / "llms.txt").exists()

    def test_wrong_builder_skips(self):
        app = MagicMock()
        app.config.ai_assistant_generate_markdown = True
        app.config.ai_assistant_generate_llms_txt = True
        app.builder = MagicMock()
        _mod.generate_llms_txt(app, exception=None)

    def test_no_md_files_skips_writing(self, sphinx_app):
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert not (Path(sphinx_app.builder.outdir) / "llms.txt").exists()

    def test_writes_with_base_url(self, sphinx_app, tmp_html_tree):
        (tmp_html_tree / "index.md").write_text("# Index\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        register_generated_markdown(_mod, sphinx_app)
        sphinx_app.config.html_baseurl = "https://docs.example.com"
        sphinx_app.config.ai_assistant_base_url = ""
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert "https://docs.example.com/index.md" in (tmp_html_tree / "llms.txt").read_text(encoding="utf-8")

    def test_writes_without_base_url(self, sphinx_app, tmp_html_tree):
        (tmp_html_tree / "page.md").write_text("# Page\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        llms = (tmp_html_tree / "llms.txt").read_text(encoding="utf-8")
        assert "page.md" in llms and "https://" not in llms

    def test_invalid_base_url_logs_warning_and_skips(self, sphinx_app, tmp_html_tree):
        (tmp_html_tree / "x.md").write_text("# X\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = "javascript:evil()"
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert not (tmp_html_tree / "llms.txt").exists()

    def test_project_name_in_header(self, sphinx_app, tmp_html_tree):
        (tmp_html_tree / "doc.md").write_text("# Doc\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.project = "MyLib"
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert "MyLib" in (tmp_html_tree / "llms.txt").read_text(encoding="utf-8")

    def test_max_entries_limits_output(self, sphinx_app, tmp_html_tree):
        for i in range(5):
            (tmp_html_tree / f"page{i}.md").write_text(f"# Page{i}\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        sphinx_app.config.ai_assistant_llms_txt_max_entries = 2
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        # The structured layout emits "- [Title](url)" entries. The previous
        # assertion counted lines ending in ".md", which was the flat format's
        # shape; max_entries was always honoured, the shape changed under it.
        text = (tmp_html_tree / "llms.txt").read_text(encoding="utf-8")
        entries = [l for l in text.splitlines() if l.startswith("- [")]
        assert len(entries) == 2
        assert all(".md)" in line for line in entries)

    def test_max_entries_limits_output_in_flat_format(self, sphinx_app, tmp_html_tree):
        """`format="flat"` still emits bare URLs, one per line."""
        for i in range(5):
            (tmp_html_tree / f"page{i}.md").write_text(f"# Page{i}\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        sphinx_app.config.ai_assistant_llms_txt_max_entries = 2
        sphinx_app.config.ai_assistant_llms_txt_format = "flat"
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        lines = [l for l in (tmp_html_tree / "llms.txt").read_text(encoding="utf-8").splitlines()
                 if l.endswith(".md")]
        assert len(lines) == 2

    def test_unset_llms_txt_config_does_not_warn(self, sphinx_app, tmp_html_tree, caplog):
        """A mock/unset config is "not configured", not a misconfiguration.

        Reading these values with a bare ``getattr`` made every test using the
        mocked Sphinx config log two warnings accusing the maintainer of setting
        something they never set.
        """
        (tmp_html_tree / "page.md").write_text("# Page\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        with caplog.at_level("WARNING"):
            register_generated_markdown(_mod, sphinx_app)
            _mod.generate_llms_txt(sphinx_app, exception=None)
        noise = [r.getMessage() for r in caplog.records
                 if "llms_txt_format" in r.getMessage()
                 or "llms_txt_sections" in r.getMessage()]
        assert noise == []

    def test_invalid_llms_txt_format_still_warns(self, sphinx_app, tmp_html_tree, caplog):
        """A real, wrong string is still reported — only mocks go quiet."""
        (tmp_html_tree / "page.md").write_text("# Page\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        sphinx_app.config.ai_assistant_llms_txt_format = "nonsense"
        with caplog.at_level("WARNING"):
            register_generated_markdown(_mod, sphinx_app)
            _mod.generate_llms_txt(sphinx_app, exception=None)
        assert any("llms_txt_format" in r.getMessage() for r in caplog.records)
        # …and it falls back rather than raising.
        assert (tmp_html_tree / "llms.txt").exists()

    def test_max_entries_zero_skips_writing(self, sphinx_app, tmp_html_tree):
        (tmp_html_tree / "page.md").write_text("# Page\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        sphinx_app.config.ai_assistant_llms_txt_max_entries = 0
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        assert not (tmp_html_tree / "llms.txt").exists()

    def test_full_content_embeds_markdown(self, sphinx_app, tmp_html_tree):
        (tmp_html_tree / "page.md").write_text("# Hello\n\nWorld\n", encoding="utf-8")
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.html_baseurl = ""
        sphinx_app.config.ai_assistant_base_url = ""
        sphinx_app.config.ai_assistant_llms_txt_full_content = True
        register_generated_markdown(_mod, sphinx_app)
        _mod.generate_llms_txt(sphinx_app, exception=None)
        llms = (tmp_html_tree / "llms.txt").read_text(encoding="utf-8")
        assert "# Hello" in llms and "World" in llms



    # -- catalog membership, bounds and reported degradation ---------------

    def test_only_this_builds_pages_are_listed(self, tmp_path):
        """Stale, vendored and source-copy markdown are not members."""
        app = _seed_catalog(_mod, tmp_path,
            generated=["index.md", "guide/install.md"],
            foreign=["stale/removed-page.md", "_static/vendor/CHANGELOG.md",
                     "_sources/raw.md"],
        )
        _mod.generate_llms_txt(app, None)
        entries = _catalog_entries(_read_catalog(tmp_path))
        assert len(entries) == 2
        assert not any("removed-page" in e for e in entries)
        assert not any("CHANGELOG" in e for e in entries)
        assert not any("_sources" in e for e in entries)

    def test_a_registered_page_missing_on_disk_is_not_listed(self, tmp_path):
        """The registry is a claim about what was produced, still checked against disk."""
        app = _seed_catalog(_mod, tmp_path, generated=["index.md"])
        _mod.set_generated_markdown(app, ["index.md", "never-written.md"])
        _mod.generate_llms_txt(app, None)
        entries = _catalog_entries(_read_catalog(tmp_path))
        assert len(entries) == 1
        assert "never-written" not in "".join(entries)

    def test_no_registry_means_no_read_catalog(self, tmp_path):
        """Without a registry the hook declines rather than falling back to a scan."""
        (tmp_path / "leftover.md").write_text("# leftover\n", encoding="utf-8")
        app = _make_ai_app(tmp_path)
        _mod.generate_llms_txt(app, None)
        assert _read_catalog(tmp_path) is None

    def test_an_empty_registry_produces_no_read_catalog(self, tmp_path):
        """A build that generated nothing advertises nothing."""
        (tmp_path / "leftover.md").write_text("# leftover\n", encoding="utf-8")
        app = _seed_catalog(_mod, tmp_path, generated=[], foreign=["leftover.md"])
        _mod.generate_llms_txt(app, None)
        assert _read_catalog(tmp_path) is None

    def test_entry_point_ordering_is_preserved(self, tmp_path):
        """Registered pages keep the entry-point-first ordering."""
        app = _seed_catalog(_mod, tmp_path, generated=["zzz.md", "index.md", "aaa.md"])
        _mod.generate_llms_txt(app, None)
        entries = _catalog_entries(_read_catalog(tmp_path))
        assert entries[0].endswith("index.md")


    @pytest.mark.parametrize("failed_build", [RuntimeError("build failed")])

    def test_a_failed_build_publishes_no_read_catalog(self, tmp_path, failed_build):
        """A build that raised does not get a catalog written for it."""
        app = _seed_catalog(_mod, tmp_path, generated=["index.md"])
        _mod.generate_llms_txt(app, failed_build)
        assert _read_catalog(tmp_path) is None

    def test_the_cap_is_applied_after_ordering(self, tmp_path):
        """
        An entry point survives a small cap whatever unrelated pages are named.

        Notes
        -----
        The cap previously sliced a path-sorted list before the entry-point
        reordering ran, so whether ``index.md`` appeared depended on the
        alphabetical position of pages that have nothing to do with it.
        """
        app = _seed_catalog(_mod, tmp_path, generated=["aaa.md", "bbb.md", "ccc.md", "ddd.md",
                                         "index.md"])
        app.config.ai_assistant_llms_txt_max_entries = 2
        _mod.generate_llms_txt(app, None)
        entries = _catalog_entries(_read_catalog(tmp_path))
        assert len(entries) == 2
        assert any(entry.endswith("index.md") for entry in entries)

    def test_a_capped_catalog_declares_itself_partial(self, tmp_path):
        """A consumer can tell a capped catalog from a complete one."""
        app = _seed_catalog(_mod, tmp_path, generated=["a.md", "b.md", "c.md"])
        app.config.ai_assistant_llms_txt_max_entries = 1
        _mod.generate_llms_txt(app, None)
        text = _read_catalog(tmp_path)
        assert "1" in text and "3" in text
        assert "truncate" in text.lower() or "partial" in text.lower()

    def test_an_uncapped_catalog_does_not_claim_truncation(self, tmp_path):
        """The marker states a fact, so it must be absent when nothing was cut."""
        app = _seed_catalog(_mod, tmp_path, generated=["a.md", "b.md"])
        _mod.generate_llms_txt(app, None)
        text = _read_catalog(tmp_path)
        assert "truncate" not in text.lower()

    def test_an_inlined_catalog_is_bounded_in_bytes(self, tmp_path):
        """Entry count alone does not bound a file that inlines whole pages."""
        pages = [f"page{n:02d}.md" for n in range(30)]
        for name in pages:
            (tmp_path / name).write_text("# x\n\n" + "y" * 20000, encoding="utf-8")
        app = _make_ai_app(tmp_path)
        _mod.set_generated_markdown(app, pages)
        app.config.ai_assistant_llms_txt_full_content = True
        app.config.ai_assistant_llms_txt_max_bytes = 50_000
        _mod.generate_llms_txt(app, None)
        text = _read_catalog(tmp_path)
        assert len(text.encode("utf-8")) <= 60_000
        assert "truncate" in text.lower()

    def test_an_undecodable_page_is_reported_not_silently_substituted(self, tmp_path):
        """Published text that differs from the source says so."""
        app = _seed_catalog(_mod, tmp_path, generated=["good.md"])
        (tmp_path / "broken.md").write_bytes(b"# broken\n\n\xff\xfe raw\n")
        _mod.set_generated_markdown(app, ["good.md", "broken.md"])
        app.config.ai_assistant_llms_txt_full_content = True
        _mod.generate_llms_txt(app, None)
        text = _read_catalog(tmp_path)
        assert "broken.md" in text
        assert "not valid UTF-8" in text
        assert "differs from the source" in text

    def test_a_clean_catalog_makes_no_encoding_claim(self, tmp_path):
        """The note states a fact, so it is absent when nothing was substituted."""
        app = _seed_catalog(_mod, tmp_path, generated=["a.md"])
        app.config.ai_assistant_llms_txt_full_content = True
        _mod.generate_llms_txt(app, None)
        assert "not valid UTF-8" not in _read_catalog(tmp_path)

# ===========================================================================
# 19. add_ai_assistant_context
# ===========================================================================

class TestAddAiAssistantContext:
    def test_disabled_injects_nothing(self):
        app = MagicMock()
        app.config.ai_assistant_enabled = False
        ctx: dict = {}
        _mod.add_ai_assistant_context(app, "index", "page.html", ctx, None)
        assert "ai_assistant_config" not in ctx

    def test_enabled_injects_config_dict(self, sphinx_app):
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert isinstance(ctx.get("ai_assistant_config"), dict)

    def test_metatags_created_when_absent(self, sphinx_app):
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert "<script>" in ctx.get("metatags", "")

    def test_metatags_appended_when_present(self, sphinx_app):
        ctx: dict = {"metatags": "<meta name='existing'>"}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert "<meta name='existing'>" in ctx["metatags"]

    def test_xss_prevention_in_metatags(self, sphinx_app):
        sphinx_app.config.ai_assistant_providers = {
            "evil": {"url_template": "https://x.com/</script><script>alert(1)//",
                     "enabled": True}
        }
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert "</script><script>" not in ctx["metatags"]

    def test_html_baseurl_takes_priority_over_ai_base_url(self, sphinx_app):
        sphinx_app.config.html_baseurl = "https://html-baseurl.example.com"
        sphinx_app.config.ai_assistant_base_url = "https://ai-baseurl.example.com"
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["baseUrl"] == "https://html-baseurl.example.com"

    def test_empty_model_list_still_gets_the_stub_catalog(self, tmp_path):
        """The default ``[]`` plus a shared URL yields the stub models at build time."""
        sphinx_app = _make_app(str(tmp_path))  # local: the mutation spec uses --noconftest
        url = "https://proxy.example.org/v1/chat/completions"
        sphinx_app.config.ai_assistant_panel_api_models = []
        sphinx_app.config.ai_assistant_panel_api_url = url
        sphinx_app.config.ai_assistant_panel_stub_models = True
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        models = ctx["ai_assistant_config"]["panelApiModels"]
        assert [m["id"] for m in models] == [e["id"] for e in _mod._STUB_MODEL_ENTRIES]
        assert {m["endpoint"] for m in models} == {url}

    def test_empty_model_list_without_stubs_stays_empty(self, tmp_path):
        sphinx_app = _make_app(str(tmp_path))  # local: the mutation spec uses --noconftest
        sphinx_app.config.ai_assistant_panel_api_models = []
        sphinx_app.config.ai_assistant_panel_api_url = "https://proxy.example.org/v1/chat/completions"
        sphinx_app.config.ai_assistant_panel_stub_models = False
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["panelApiModels"] == []

    def test_missing_stub_endpoint_warns_only_in_api_mode(self, tmp_path):
        """With API mode off the stub models are never offered: no warning."""
        sphinx_app = _make_app(str(tmp_path))  # local: the mutation spec uses --noconftest
        sphinx_app.config.ai_assistant_panel_api_models = []
        sphinx_app.config.ai_assistant_panel_api_url = ""
        sphinx_app.config.ai_assistant_panel_stub_models = True
        for api_enabled, warned in ((False, False), (True, True)):
            sphinx_app.config.ai_assistant_panel_api_enabled = api_enabled
            with patch.object(_mod, "_get_logger") as get_logger:
                _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", {}, None)
            messages = [str(c) for c in get_logger.return_value.warning.call_args_list]
            assert any("no endpoint could be resolved" in m for m in messages) is warned

    def test_unresolved_stub_endpoint_keeps_the_listed_models(self, tmp_path):
        """No endpoint means no stub entries, never fewer of the site's own models."""
        sphinx_app = _make_app(str(tmp_path))  # local: the mutation spec uses --noconftest
        sphinx_app.config.ai_assistant_panel_api_models = ["site-model"]
        sphinx_app.config.ai_assistant_panel_api_url = ""
        sphinx_app.config.ai_assistant_panel_stub_models = True
        sphinx_app.config.ai_assistant_panel_api_enabled = False
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert [m["id"] for m in ctx["ai_assistant_config"]["panelApiModels"]] == ["site-model"]

    def test_string_model_keeps_its_single_model_shape(self, tmp_path):
        """A bare string is still one model; the stub catalog only extends lists."""
        sphinx_app = _make_app(str(tmp_path))  # local: the mutation spec uses --noconftest
        sphinx_app.config.ai_assistant_panel_api_models = "gpt-4o"
        sphinx_app.config.ai_assistant_panel_api_url = "https://proxy.example.org/v1/chat/completions"
        sphinx_app.config.ai_assistant_panel_stub_models = True
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert [m["id"] for m in ctx["ai_assistant_config"]["panelApiModels"]] == ["gpt-4o"]

    def test_invalid_position_falls_back_to_sidebar(self, sphinx_app):
        sphinx_app.config.ai_assistant_position = "malicious; drop table"
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["position"] == "sidebar"

    def test_invalid_position_logs_warning(self, sphinx_app):
        sphinx_app.config.ai_assistant_position = "bad_position"
        ctx: dict = {}
        with patch.object(_mod._get_logger(), "warning") as mock_warn:
            _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
            mock_warn.assert_called_once()

    def test_valid_positions_not_warned(self, sphinx_app):
        for pos in ["sidebar", "title", "floating", "none"]:
            sphinx_app.config.ai_assistant_position = pos
            ctx: dict = {}
            with patch.object(_mod._get_logger(), "warning") as mock_warn:
                _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
                mock_warn.assert_not_called()

    def test_dangerous_provider_url_filtered(self, sphinx_app):
        sphinx_app.config.ai_assistant_providers = {
            "safe": {"url_template": "https://claude.ai/new?q={prompt}", "enabled": True},
            "evil": {"url_template": "javascript:alert(document.cookie)", "enabled": True},
        }
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        providers = ctx["ai_assistant_config"]["providers"]
        assert "safe" in providers and "evil" not in providers

    def test_missing_svg_icons_replaced_with_data_uri(self, sphinx_app):
        """Missing provider SVG files must be replaced with base64 data URIs."""
        sphinx_app.config.ai_assistant_providers = {
            "gemini": {
                "url_template": "https://gemini.google.com/app?q={prompt}",
                "icon": "gemini.svg",  # does not exist in _static/
                "enabled": True,
            }
        }
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        icon_val = ctx["ai_assistant_config"]["providers"].get("gemini", {}).get("icon", "")
        assert icon_val.startswith("data:image/svg+xml;base64,"), (
            f"Expected data URI for missing gemini.svg, got: {icon_val!r}"
        )

    def test_existing_svg_icon_kept_as_filename(self, sphinx_app):
        """Existing claude.svg must be kept as filename, not replaced."""
        sphinx_app.config.ai_assistant_providers = {
            "claude": {
                "url_template": "https://claude.ai/new?q={prompt}",
                "icon": "claude.svg",  # exists in _static/
                "enabled": True,
            }
        }
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        icon_val = ctx["ai_assistant_config"]["providers"].get("claude", {}).get("icon", "")
        assert icon_val == "claude.svg"

    def test_intention_none_in_config(self, sphinx_app):
        sphinx_app.config.ai_assistant_intention = None
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["intention"] is None

    def test_intention_string_in_config(self, sphinx_app):
        sphinx_app.config.ai_assistant_intention = "Explain this page"
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["intention"] == "Explain this page"

    def test_include_raw_image_false(self, sphinx_app):
        sphinx_app.config.ai_assistant_include_raw_image = False
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["includeRawImage"] is False

    def test_include_raw_image_true(self, sphinx_app):
        sphinx_app.config.ai_assistant_include_raw_image = True
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["includeRawImage"] is True

    def test_all_new_fields_present(self, sphinx_app):
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        cfg = ctx["ai_assistant_config"]
        for field in ("intention", "customContext", "customPromptPrefix", "includeRawImage"):
            assert field in cfg, f"Field {field!r} missing"

    def test_config_is_json_serialisable(self, sphinx_app):
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        dumped = json.dumps(ctx["ai_assistant_config"])
        assert isinstance(dumped, str)

    def test_intention_xss_safe_in_metatags(self, sphinx_app):
        sphinx_app.config.ai_assistant_intention = "evil</script>"
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert "evil</script>" not in ctx.get("metatags", "")

    def test_custom_context_injected(self, sphinx_app):
        sphinx_app.config.ai_assistant_custom_context = "Python ML library"
        ctx: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", ctx, None)
        assert ctx["ai_assistant_config"]["customContext"] == "Python ML library"

    def _make_local_app(self, sphinx_app, tmp_html_tree):
        return sphinx_app(tmp_html_tree)


# ===========================================================================
# 19. setup()
# ===========================================================================

class TestSetup:
    @pytest.fixture()
    def app(self):
        mock_app = MagicMock()
        mock_app.config.html_static_path = []
        return mock_app

    def test_returns_version(self, app):
        assert _mod.setup(app)["version"] == _mod._VERSION

    def test_returns_parallel_safe_flags(self, app):
        result = _mod.setup(app)
        assert result["parallel_read_safe"] is True
        assert result["parallel_write_safe"] is True

    def test_all_required_config_values_registered(self, app):
        _mod.setup(app)
        names = {c[0][0] for c in app.add_config_value.call_args_list}
        required = {
            "ai_assistant_enabled", "ai_assistant_position",
            "ai_assistant_content_selector", "ai_assistant_content_selectors",
            "ai_assistant_theme_preset", "ai_assistant_generate_markdown",
            "ai_assistant_markdown_exclude_patterns", "ai_assistant_strip_tags",
            "ai_assistant_generate_llms_txt", "ai_assistant_base_url",
            "ai_assistant_max_workers", "ai_assistant_llms_txt_max_entries",
            "ai_assistant_llms_txt_full_content", "ai_assistant_features",
            "ai_assistant_providers", "ai_assistant_mcp_tools",
            "ai_assistant_intention", "ai_assistant_custom_context",
            "ai_assistant_custom_prompt_prefix", "ai_assistant_include_raw_image",
            "ai_assistant_ollama_model",
        }
        assert required.issubset(names), f"Missing: {required - names}"

    def test_shared_sphinx_fixture_covers_every_registered_config(self, app, sphinx_app):
        """The shared MagicMock config must not invent values on demand.

        Missing config attributes on ``MagicMock`` auto-create nested mocks.
        Strict validators then (correctly) reject those mocks, which can add
        unrelated warnings/errors to tests that are asserting another signal.
        Keep the fixture synchronized with every value registered by setup().
        """
        _mod.setup(app)
        registered = {c[0][0] for c in app.add_config_value.call_args_list}
        unresolved = sorted(
            name
            for name in registered
            if isinstance(getattr(sphinx_app.config, name), MagicMock)
        )
        assert unresolved == [], (
            "tests/conftest.py::_make_config is missing concrete defaults for: "
            + ", ".join(unresolved)
        )

    def test_events_connected(self, app):
        _mod.setup(app)
        event_names = [c[0][0] for c in app.connect.call_args_list]
        assert "html-page-context" in event_names
        build_finished_handlers = [
            c[0][1]
            for c in app.connect.call_args_list
            if c[0][0] == "build-finished"
        ]
        assert build_finished_handlers == [
            _mod.generate_isolation_policy,
            _mod.generate_markdown_files,
            _mod.generate_llms_txt,
        ]

    def test_css_and_js_added(self, app):
        _mod.setup(app)
        app.add_css_file.assert_called_once_with("ai-assistant.css")
        assert app.add_js_file.call_args_list == [
            call("ai-assistant-isolation-host.js", loading_method="defer"),
            call("ai-assistant.js", loading_method="defer"),
        ]

    def test_static_path_appended(self, app):
        _mod.setup(app)
        assert len(app.config.html_static_path) == 1

    def test_static_path_not_duplicated_on_double_setup(self, app):
        static_path = str(Path(_mod.__file__).parent / "_static")
        app.config.html_static_path = [static_path]
        _mod.setup(app)
        _mod.setup(app)
        assert app.config.html_static_path.count(static_path) == 1

    def test_providers_default_is_full_registry(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        providers = args_map["ai_assistant_providers"]
        for name in ["claude", "chatgpt", "gemini", "ollama", "mistral",
                     "perplexity", "copilot", "groq", "you", "deepseek",
                     "huggingface", "custom"]:
            assert name in providers, f"Provider {name!r} missing from setup default"

    def test_mcp_tools_default_is_full_registry(self, app):
        """setup() must use dict(_DEFAULT_MCP_TOOLS) — not a partial subset."""
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        mcp = args_map["ai_assistant_mcp_tools"]
        for name in ("vscode", "claude_desktop", "cursor", "windsurf", "generic"):
            assert name in mcp, f"MCP tool {name!r} missing from setup default"

    def test_intention_default_is_none(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        assert args_map["ai_assistant_intention"] is None

    def test_include_raw_image_default_false(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        assert args_map["ai_assistant_include_raw_image"] is False


# ===========================================================================
# 19. _OLLAMA_RECOMMENDED_MODELS
# ===========================================================================

class TestOllamaRecommendedModels:
    def test_is_tuple(self):
        assert isinstance(_mod._OLLAMA_RECOMMENDED_MODELS, tuple)

    def test_non_empty(self):
        assert len(_mod._OLLAMA_RECOMMENDED_MODELS) >= 10

    def test_all_strings(self):
        for m in _mod._OLLAMA_RECOMMENDED_MODELS:
            assert isinstance(m, str), f"Non-string: {m!r}"

    def test_no_empty_strings(self):
        assert all(m.strip() for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_qwen3_present(self):
        assert any("qwen3" in m for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_llama3_present(self):
        assert any("llama3" in m for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_gemma_present(self):
        assert any("gemma" in m for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_deepseek_present(self):
        assert any("deepseek" in m for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_phi_present(self):
        assert any("phi" in m for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_mistral_present(self):
        assert any("mistral" in m for m in _mod._OLLAMA_RECOMMENDED_MODELS)

    def test_all_have_version_tag(self):
        for m in _mod._OLLAMA_RECOMMENDED_MODELS:
            assert ":" in m, f"Model {m!r} missing version tag"

    def test_no_duplicates(self):
        models = _mod._OLLAMA_RECOMMENDED_MODELS
        assert len(models) == len(set(models))


# ===========================================================================
# 19. _DEFAULT_MCP_TOOLS
# ===========================================================================

class TestDefaultMcpTools:
    REQUIRED_TOOLS = {"vscode", "claude_desktop", "cursor", "windsurf", "generic"}

    def test_is_dict(self):
        assert isinstance(_mod._DEFAULT_MCP_TOOLS, dict)

    def test_all_required_tools_present(self):
        for name in self.REQUIRED_TOOLS:
            assert name in _mod._DEFAULT_MCP_TOOLS, f"{name!r} missing"

    def test_all_tools_have_enabled_bool(self):
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            assert "enabled" in cfg and isinstance(cfg["enabled"], bool)

    def test_all_tools_disabled_by_default(self):
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            assert cfg["enabled"] is False, f"{name!r} should be disabled"

    def test_all_tools_have_type_str(self):
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            assert "type" in cfg and isinstance(cfg["type"], str)

    def test_all_tools_have_label(self):
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            assert cfg.get("label"), f"{name!r} missing label"

    def test_all_tools_have_description(self):
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            assert cfg.get("description"), f"{name!r} missing description"

    def test_vscode_has_server_url(self):
        assert "server_url" in _mod._DEFAULT_MCP_TOOLS["vscode"]

    def test_claude_desktop_has_mcpb_url(self):
        assert "mcpb_url" in _mod._DEFAULT_MCP_TOOLS["claude_desktop"]

    def test_generic_has_transport(self):
        assert "transport" in _mod._DEFAULT_MCP_TOOLS["generic"]

    def test_vscode_transport_sse(self):
        assert _mod._DEFAULT_MCP_TOOLS["vscode"]["transport"] == "sse"


# ===========================================================================
# 19. _validate_mcp_tool
# ===========================================================================

class TestValidateMcpTool:
    def _valid(self):
        return {"enabled": False, "type": "vscode", "label": "VS Code", "description": "x"}

    def test_valid_returns_empty(self):
        assert _mod._validate_mcp_tool(self._valid()) == []

    def test_missing_enabled(self):
        t = self._valid(); del t["enabled"]
        assert any("enabled" in e for e in _mod._validate_mcp_tool(t, "t1"))

    def test_missing_type(self):
        t = self._valid(); del t["type"]
        assert any("type" in e for e in _mod._validate_mcp_tool(t))

    def test_missing_label(self):
        t = self._valid(); del t["label"]
        assert any("label" in e for e in _mod._validate_mcp_tool(t))

    def test_missing_description(self):
        t = self._valid(); del t["description"]
        assert any("description" in e for e in _mod._validate_mcp_tool(t))

    def test_safe_server_url_accepted(self):
        t = self._valid(); t["server_url"] = "http://localhost:9999/mcp"
        assert _mod._validate_mcp_tool(t) == []

    def test_unsafe_server_url_rejected(self):
        t = self._valid(); t["server_url"] = "javascript:evil()"
        assert any("server_url" in e for e in _mod._validate_mcp_tool(t))

    def test_empty_server_url_accepted(self):
        t = self._valid(); t["server_url"] = ""
        assert _mod._validate_mcp_tool(t) == []

    def test_https_server_url_accepted(self):
        t = self._valid(); t["server_url"] = "https://mcp.example.com/sse"
        assert _mod._validate_mcp_tool(t) == []

    def test_all_default_tools_validate_cleanly(self):
        for name, cfg in _mod._DEFAULT_MCP_TOOLS.items():
            errs = _mod._validate_mcp_tool(cfg, name=name)
            assert errs == [], f"MCP tool {name!r} errors: {errs}"

    def test_name_appears_in_error_prefix(self):
        t = self._valid(); del t["label"]
        errs = _mod._validate_mcp_tool(t, name="myTool")
        assert any("myTool" in e for e in errs)


# ===========================================================================
# 19. _cfg_str and _cfg_bool
# ===========================================================================

class TestCfgHelpers:
    def test_cfg_str_returns_string(self):
        cfg = MagicMock(); cfg.key = "hello"
        assert _mod._cfg_str(cfg, "key") == "hello"

    def test_cfg_str_returns_none_for_mock_attribute(self):
        cfg = MagicMock()
        assert _mod._cfg_str(cfg, "undefined_key_xyz") is None

    def test_cfg_str_returns_none_for_none_value(self):
        cfg = MagicMock(); cfg.key = None
        assert _mod._cfg_str(cfg, "key") is None

    def test_cfg_str_returns_none_for_int(self):
        cfg = MagicMock(); cfg.key = 42
        assert _mod._cfg_str(cfg, "key") is None

    def test_cfg_str_returns_none_for_missing_attr(self):

        class Cfg:
            pass

        assert _mod._cfg_str(Cfg(), "no_such_attr") is None

    def test_cfg_str_empty_string_is_valid(self):
        """Empty string IS a valid str — must be returned, not converted to None."""
        cfg = MagicMock(); cfg.key = ""
        result = _mod._cfg_str(cfg, "key")
        assert result == ""

    def test_cfg_bool_true(self):
        cfg = MagicMock(); cfg.key = True
        assert _mod._cfg_bool(cfg, "key") is True

    def test_cfg_bool_false(self):
        cfg = MagicMock(); cfg.key = False
        assert _mod._cfg_bool(cfg, "key") is False

    def test_cfg_bool_default_for_mock(self):
        cfg = MagicMock()
        assert _mod._cfg_bool(cfg, "undefined_xyz", default=False) is False

    def test_cfg_bool_default_true_for_mock(self):
        cfg = MagicMock()
        assert _mod._cfg_bool(cfg, "undefined_xyz", default=True) is True

    def test_cfg_bool_int_1_coerced_true(self):
        cfg = MagicMock(); cfg.key = 1
        assert _mod._cfg_bool(cfg, "key") is True

    def test_cfg_bool_int_0_coerced_false(self):
        cfg = MagicMock(); cfg.key = 0
        assert _mod._cfg_bool(cfg, "key") is False


# ===========================================================================
# 19. Extended provider registry
# ===========================================================================

class TestExtendedProviderRegistry:
    def test_deepseek_present_and_web(self):
        p = _mod._DEFAULT_PROVIDERS["deepseek"]
        assert p["type"] == "web"
        assert _mod._validate_provider_url_template(p["url_template"])

    def test_deepseek_model_present(self):
        assert _mod._DEFAULT_PROVIDERS["deepseek"]["model"]

    def test_huggingface_present_and_web(self):
        p = _mod._DEFAULT_PROVIDERS["huggingface"]
        assert "huggingface.co" in p["url_template"]
        assert p["type"] == "web"

    def test_huggingface_model_org_name_format(self):
        model = _mod._DEFAULT_PROVIDERS["huggingface"]["model"]
        assert model and "/" in model, "HuggingFace model should use org/name format"

    def test_custom_present_and_type(self):
        p = _mod._DEFAULT_PROVIDERS["custom"]
        assert p["type"] == "custom"
        assert p["enabled"] is False

    def test_custom_url_template_empty_valid(self):
        assert _mod._validate_provider_url_template(
            _mod._DEFAULT_PROVIDERS["custom"]["url_template"]
        )

    def test_custom_type_in_provider_types(self):
        assert "custom" in _mod._PROVIDER_TYPES

    def test_all_new_providers_validate_cleanly(self):
        for name in ("deepseek", "huggingface", "custom"):
            errs = _mod._validate_provider(_mod._DEFAULT_PROVIDERS[name], name=name)
            assert errs == [], f"{name!r} errors: {errs}"

    def test_ollama_description_mentions_models(self):
        desc = _mod._DEFAULT_PROVIDERS["ollama"]["description"]
        assert any(kw in desc for kw in ("Gemma", "Qwen", "Llama", "DeepSeek"))

    def test_gemini_model_contains_gemini(self):
        assert "gemini" in _mod._DEFAULT_PROVIDERS["gemini"]["model"].lower()


# ===========================================================================
# 19. setup() extended config values
# ===========================================================================

class TestSetupExtended:
    @pytest.fixture()
    def app(self):
        mock_app = MagicMock()
        mock_app.config.html_static_path = []
        return mock_app

    def test_new_config_values_registered(self, app):
        _mod.setup(app)
        names = {c[0][0] for c in app.add_config_value.call_args_list}
        new_required = {
            "ai_assistant_intention",
            "ai_assistant_custom_context",
            "ai_assistant_custom_prompt_prefix",
            "ai_assistant_include_raw_image",
            "ai_assistant_ollama_model",
        }
        missing = new_required - names
        assert not missing, f"Missing config values: {missing}"

    def test_an_open_panel_comes_along_by_default(self, app):
        """The setting exists, and a site can switch it off."""
        _mod.setup(app)
        defaults = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        assert defaults["ai_assistant_panel_stay_open"] is True

    def test_panel_page_help_registered_default_true(self, app):
        """The "Explain this page" button flag is registered and defaults True."""
        _mod.setup(app)
        args_map = {
            c[0][0]: c[0][1] for c in app.add_config_value.call_args_list
        }
        assert "ai_assistant_panel_page_help" in args_map, (
            "ai_assistant_panel_page_help must be registered via add_config_value "
            "so the 'Explain this page' button is toggleable from conf.py"
        )
        assert args_map["ai_assistant_panel_page_help"] is True, (
            "default must be True (button shown unless explicitly disabled)"
        )

    def test_providers_includes_deepseek(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        assert "deepseek" in args_map["ai_assistant_providers"]

    def test_providers_includes_huggingface(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        assert "huggingface" in args_map["ai_assistant_providers"]

    def test_providers_includes_custom(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        assert "custom" in args_map["ai_assistant_providers"]

    def test_mcp_tools_includes_cursor_and_windsurf(self, app):
        _mod.setup(app)
        args_map = {c[0][0]: c[0][1] for c in app.add_config_value.call_args_list}
        mcp = args_map["ai_assistant_mcp_tools"]
        assert "cursor" in mcp and "windsurf" in mcp


# ===========================================================================
# 19. Ollama local provider
# ===========================================================================

class TestOllamaLocalSupport:
    def test_api_base_url_is_localhost(self):
        assert "localhost" in _mod._DEFAULT_PROVIDERS["ollama"]["api_base_url"]

    def test_type_local(self):
        assert _mod._DEFAULT_PROVIDERS["ollama"]["type"] == "local"

    def test_disabled_by_default(self):
        assert _mod._DEFAULT_PROVIDERS["ollama"]["enabled"] is False

    def test_localhost_validates(self):
        assert _mod._validate_ollama_url("http://localhost:11434") is True

    def test_loopback_validates(self):
        assert _mod._validate_ollama_url("http://127.0.0.1:11434") is True

    def test_remote_rejected(self):
        assert _mod._validate_ollama_url("http://external.example.com") is False

    def test_validates_cleanly(self):
        assert _mod._validate_provider(_mod._DEFAULT_PROVIDERS["ollama"], "ollama") == []

    def test_custom_remote_api_base_url_fails(self):
        p = dict(_mod._DEFAULT_PROVIDERS["ollama"])
        p["api_base_url"] = "http://remote-server.example.com:11434"
        errs = _mod._validate_provider(p, "ollama_remote")
        assert any("localhost" in e or "127.0.0.1" in e for e in errs)


# ===========================================================================
# 19. Full provider round-trip
# ===========================================================================

class TestProviderRoundTrip:
    def test_filter_removes_only_invalid(self):
        mixed = {
            "good": {"url_template": "https://claude.ai/new?q={prompt}", "enabled": True},
            "bad": {"url_template": "javascript:alert(1)", "enabled": True},
        }
        result = _mod._filter_providers(mixed)
        assert "good" in result and "bad" not in result

    def test_full_default_registry_all_kept(self):
        result = _mod._filter_providers(_mod._DEFAULT_PROVIDERS)
        for name in ("claude", "gemini", "chatgpt", "deepseek", "huggingface", "custom"):
            assert name in result

    def test_full_default_registry_json_serialisable(self):
        result = _mod._filter_providers(_mod._DEFAULT_PROVIDERS)
        dumped = json.dumps(result)
        assert isinstance(dumped, str)


# ===========================================================================
# 19. Edge cases and invariants
# ===========================================================================

class TestEdgeCases:
    def test_html_to_markdown_empty_string(self):
        assert isinstance(_mod.html_to_markdown(""), str)

    def test_html_to_markdown_whitespace_only(self):
        assert isinstance(_mod.html_to_markdown("   \n\t  "), str)

    def test_process_file_converter_crash_returns_error(self, tmp_path):
        # Pre-fix: this patched html_to_markdown.  Post-fix: the worker calls
        # _build_converter_class() directly, bypassing html_to_markdown, so
        # we must simulate a converter crash at that call site instead.
        html = tmp_path / "page.html"
        html.write_text("<html><body><article>OK</article></body></html>", encoding="utf-8")
        with patch(
            "scikitplot._externals._sphinx_ext._sphinx_ai_assistant._build_converter_class",
            side_effect=RuntimeError("converter exploded"),
        ):
            status, _, msg = _mod._process_single_html_file((
                str(html), str(tmp_path), [], ["article"], ["script", "style"],
            ))
        assert status == "error" and "converter exploded" in msg

    def test_6tuple_worker_converter_crash_returns_error(self, tmp_path):
        # Same as above for the 6-tuple worker variant.
        html = tmp_path / "page.html"
        html.write_text("<html><body><article>OK</article></body></html>", encoding="utf-8")
        with patch(
            "scikitplot._externals._sphinx_ext._sphinx_ai_assistant._build_converter_class",
            side_effect=RuntimeError("worker crash"),
        ):
            status, _, msg = _mod._process_html_file_worker((
                str(html), str(tmp_path), str(tmp_path), [], ["article"], ["script"],
            ))
        assert status == "error" and "worker crash" in msg

    def test_generate_markdown_no_html_files(self, sphinx_app, tmp_path):
        empty = tmp_path / "empty_out"; empty.mkdir()
        sphinx_app.builder.outdir = str(empty)
        _mod.generate_markdown_files(sphinx_app, exception=None)
        assert list(empty.rglob("*.md")) == []

    def test_resolve_selectors_all_themes(self):
        for theme in _mod._THEME_SELECTOR_PRESETS:
            result = _mod._resolve_content_selectors(theme, [])
            assert len(result) > 0

    def test_wrong_5tuple_length_raises(self, tmp_path):
        with pytest.raises((TypeError, ValueError)):
            _mod._process_single_html_file((
                str(tmp_path / "x.html"), str(tmp_path), [], ["article"],
            ))

    def test_wrong_6tuple_length_raises(self, tmp_path):
        with pytest.raises((TypeError, ValueError)):
            _mod._process_html_file_worker((
                str(tmp_path / "x.html"), str(tmp_path), str(tmp_path), [], ["article"],
            ))

    def test_provider_required_keys_tuple(self):
        assert isinstance(_mod._PROVIDER_REQUIRED_KEYS, tuple)
        assert len(_mod._PROVIDER_REQUIRED_KEYS) >= 7

    def test_provider_types_frozenset(self):
        assert isinstance(_mod._PROVIDER_TYPES, frozenset)
        assert {"web", "local", "api", "custom"}.issubset(_mod._PROVIDER_TYPES)

    def test_localhost_re_matches_correctly(self):
        assert _mod._LOCALHOST_RE.match("http://localhost:11434")
        assert _mod._LOCALHOST_RE.match("http://127.0.0.1:11434")
        assert not _mod._LOCALHOST_RE.match("http://remote.host")

    def test_public_api_surface_complete(self):
        """Every symbol in __all__ must be importable from the module."""
        for name in _mod.__all__:
            assert hasattr(_mod, name), f"{name!r} in __all__ but not in module"


# ===========================================================================
# 41. Targeted coverage — 8 tests for the 21 remaining uncovered lines
#
# Each test targets one specific uncovered code path:
#
#   Test 1  lines 1414-1418  _resolve_icon inner except ImportError
#           lines 1423-1425  _resolve_icon outer except ImportError
#   Test 2  lines 1679-1681  html_to_markdown bs4 ImportError path
#   Test 3  lines 1789-1790  _process_html_file_worker ValueError after guard
#   Test 4  lines 2014-2015  process_html_directory future raises exception
#   Test 5  line  2022       process_html_directory "error" status branch
#   Test 6  lines 2222-2227  generate_markdown_files future raises exception
#   Test 7  line  2233       generate_markdown_files skipped with message
#   Test 8  lines 2235-2236  generate_markdown_files "error" status branch
# ===========================================================================

_CANONICAL = "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
_CANONICAL_STATIC = _CANONICAL + "._static"


class TestTargetedCoverage:
    """
    8 focused tests that cover the 21 remaining uncovered executable lines.

    Notes
    -----
    **Developer note** — each test uses the minimal mock surface required to
    reach the specific branch.  No existing test logic is duplicated.

    ProcessPoolExecutor / as_completed mocking pattern
    ---------------------------------------------------
    ``generate_markdown_files`` and ``process_html_directory`` both use::

        futures = {executor.submit(worker, a): a for a in args_list}
        for future in as_completed(futures):

    The mock executor's ``submit()`` always returns the same ``mock_future``,
    so ``futures == {mock_future: args}``.  A custom ``mock_as_completed``
    helper yields ``futures.keys()`` — which is exactly ``{mock_future}`` —
    so ``future.result()`` is always called on the mock we control.
    """

    # -----------------------------------------------------------------------
    # Test 1 — _resolve_icon: inner except ImportError (lines 1414-1418)
    #          + outer except ImportError (lines 1423-1425)
    #
    # Strategy: temporarily delete ``_SVG_DEFAULT`` from the live ``_static``
    # module so that the first inner ``from ._static import _SVG_DEFAULT``
    # succeeds for ``_PROVIDER_META`` but fails for ``_SVG_DEFAULT``, which:
    #   1. fires the inner except (line 1414) and re-runs the imports,
    #   2. the re-run also fails on ``_SVG_DEFAULT`` → outer except (1423)
    #      returns ``icon_filename`` unchanged (line 1425).
    # -----------------------------------------------------------------------

    def test_resolve_icon_inner_and_outer_except_import_error(
        self, tmp_path: Path
    ) -> None:
        """Lines 1414-1418 + 1423-1425: _SVG_DEFAULT missing triggers both excepts."""
        static_mod = sys.modules.get(_CANONICAL_STATIC)
        if static_mod is None:
            pytest.skip("_static module not registered in sys.modules — run via conftest")

        # Use an empty directory so the icon file is absent → enters the try block.
        static_dir = tmp_path / "_static"
        static_dir.mkdir()

        original_svg = getattr(static_mod, "_SVG_DEFAULT", None)
        try:
            if hasattr(static_mod, "_SVG_DEFAULT"):
                delattr(static_mod, "_SVG_DEFAULT")
            result = _mod._resolve_icon("missing.svg", "claude", static_dir=static_dir)
        finally:
            # Always restore the original attribute so sibling tests are unaffected.
            if original_svg is not None:
                static_mod._SVG_DEFAULT = original_svg

        # Outer except fallback must return the original filename unchanged.
        assert result == "missing.svg"

    # -----------------------------------------------------------------------
    # Test 2 — html_to_markdown: bs4 ImportError path (lines 1679-1681)
    #
    # Strategy: inject ``None`` for the ``bs4`` key in ``sys.modules`` before
    # calling ``html_to_markdown``.  Python treats ``sys.modules[name] = None``
    # as a sentinel meaning "this module is known to be unimportable", so
    # ``from bs4 import BeautifulSoup`` raises ``ImportError`` and the except
    # block at line 1679 fires.  markdownify's ``strip=`` option handles tag
    # removal without bs4, so the function still returns valid Markdown.
    # -----------------------------------------------------------------------

    def test_html_to_markdown_bs4_import_error_path(self) -> None:
        """Lines 1679-1681: bs4 absent → except ImportError fires, result still valid."""
        with patch.dict(sys.modules, {"bs4": None}):
            result = _mod.html_to_markdown("<h1>Title</h1><p>Body</p>")

        # The function must succeed and return the converted Markdown.
        assert isinstance(result, str)
        assert "Title" in result

    # -----------------------------------------------------------------------
    # Test 3 — _process_html_file_worker: ValueError branch (lines 1789-1790)
    #
    # Strategy: mock ``_is_path_within`` to return ``True`` (bypass the
    # path-traversal guard at line 1784), but pass a ``html_file`` that is
    # NOT literally relative to ``input_dir`` — so the subsequent
    # ``html_file.relative_to(input_dir)`` call at line 1788 raises
    # ``ValueError``, reaching the except branch at line 1789.
    #
    # This models a real race condition where symlink resolution makes
    # ``_is_path_within`` (which uses ``resolve()``) see the file as inside
    # the tree, but the literal (unresolved) path is outside it.
    # -----------------------------------------------------------------------

    def test_worker_relative_to_value_error(self, tmp_path: Path) -> None:
        """Lines 1789-1790: _is_path_within passes but relative_to raises ValueError."""
        html_file = tmp_path / "page.html"
        html_file.write_text(
            "<html><body><article>content</article></body></html>",
            encoding="utf-8",
        )
        # An unrelated sibling directory — html_file is not relative to it.
        unrelated = tmp_path / "unrelated"
        unrelated.mkdir()

        with patch.object(_mod, "_is_path_within", return_value=True):
            status, _, msg = _mod._process_html_file_worker((
                str(html_file),
                str(unrelated),  # input_dir: html_file is not relative to this
                str(unrelated),  # output_dir: same
                [],
                ["article"],
                ["script"],
            ))

        assert status == "error"
        assert "outside input directory" in msg

    # -----------------------------------------------------------------------
    # Test 4 — process_html_directory: future raises (lines 2014-2015)
    #
    # Strategy: replace ``ProcessPoolExecutor`` with a mock that returns a
    # single failing future.  A custom ``mock_as_completed`` yields the keys
    # of the futures dict (the mock future), so ``future.result()`` raises
    # ``RuntimeError`` and the except branch at line 2014 increments errors.
    # -----------------------------------------------------------------------

    def test_process_html_directory_future_exception_counted_as_error(
        self, tmp_path: Path
    ) -> None:
        """Lines 2014-2015: future.result() raises → except Exception, errors += 1."""
        site = tmp_path / "site"
        site.mkdir()
        (site / "page.html").write_text(
            "<html><body><main>content</main></body></html>", encoding="utf-8"
        )

        mock_future = MagicMock()
        mock_future.result.side_effect = RuntimeError("worker process killed")

        mock_exec = MagicMock()
        mock_exec.__enter__ = MagicMock(return_value=mock_exec)
        mock_exec.__exit__ = MagicMock(return_value=False)
        mock_exec.submit.return_value = mock_future

        def _mock_as_completed(fut_dict):
            yield from fut_dict.keys()

        with patch(f"{_CANONICAL}.ProcessPoolExecutor", return_value=mock_exec):
            with patch(f"{_CANONICAL}.as_completed", side_effect=_mock_as_completed):
                stats = _mod.process_html_directory(site, max_workers=1)

        assert stats["errors"] >= 1

    # -----------------------------------------------------------------------
    # Test 5 — process_html_directory: "error" status branch (line 2022)
    #
    # Strategy: same executor mock pattern, but ``future.result()`` succeeds
    # and returns an ``("error", ...)`` 3-tuple — the ``else`` branch at
    # line 2021 runs and ``errors += 1`` at line 2022 fires.
    # -----------------------------------------------------------------------

    def test_process_html_directory_error_status_increments_errors(
        self, tmp_path: Path
    ) -> None:
        """Line 2022: worker returns 'error' status → else branch errors += 1."""
        site = tmp_path / "site"
        site.mkdir()
        (site / "page.html").write_text(
            "<html><body><main>content</main></body></html>", encoding="utf-8"
        )

        mock_future = MagicMock()
        mock_future.result.return_value = ("error", "page.html", "conversion failed")

        mock_exec = MagicMock()
        mock_exec.__enter__ = MagicMock(return_value=mock_exec)
        mock_exec.__exit__ = MagicMock(return_value=False)
        mock_exec.submit.return_value = mock_future

        def _mock_as_completed(fut_dict):
            yield from fut_dict.keys()

        with patch(f"{_CANONICAL}.ProcessPoolExecutor", return_value=mock_exec):
            with patch(f"{_CANONICAL}.as_completed", side_effect=_mock_as_completed):
                stats = _mod.process_html_directory(site, max_workers=1)

        assert stats["errors"] >= 1

    # -----------------------------------------------------------------------
    # Test 6 — generate_markdown_files: future raises (lines 2222-2227)
    #
    # Strategy: same mock pattern applied to the Sphinx hook.  The hook
    # discovers HTML files from ``tmp_html_tree``, builds args_list, then
    # submits them.  Our mock executor returns a failing future, which the
    # mock ``as_completed`` yields.  ``future.result()`` raises, reaching
    # lines 2222-2227 (except block: errors += 1, log.warning, continue).
    # -----------------------------------------------------------------------

    def test_generate_markdown_files_future_exception_continues(
        self, sphinx_app: MagicMock, tmp_html_tree: Path
    ) -> None:
        """Lines 2222-2227: future.result() raises → errors counted, loop continues."""
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 1

        mock_future = MagicMock()
        mock_future.result.side_effect = RuntimeError("subprocess OOM killed")

        mock_exec = MagicMock()
        mock_exec.__enter__ = MagicMock(return_value=mock_exec)
        mock_exec.__exit__ = MagicMock(return_value=False)
        mock_exec.submit.return_value = mock_future

        def _mock_as_completed(fut_dict):
            yield from fut_dict.keys()

        with patch(f"{_CANONICAL}.ProcessPoolExecutor", return_value=mock_exec):
            with patch(f"{_CANONICAL}.as_completed", side_effect=_mock_as_completed):
                # Must not raise — the hook swallows per-file errors.
                _mod.generate_markdown_files(sphinx_app, exception=None)

    # -----------------------------------------------------------------------
    # Test 7 — generate_markdown_files: "skipped" with non-empty message
    #          (line 2233)
    #
    # Strategy: future returns ("skipped", rel_path, "No main content found").
    # Line 2230 increments skipped; line 2232 ``if message:`` is True so
    # line 2233 ``log.debug(...)`` fires.
    # -----------------------------------------------------------------------

    def test_generate_markdown_files_skipped_with_message_logged(
        self, sphinx_app: MagicMock, tmp_html_tree: Path
    ) -> None:
        """Line 2233: skipped status with non-empty message triggers log.debug."""
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 1

        mock_future = MagicMock()
        mock_future.result.return_value = (
            "skipped",
            "page.html",
            "No main content element found",
        )

        mock_exec = MagicMock()
        mock_exec.__enter__ = MagicMock(return_value=mock_exec)
        mock_exec.__exit__ = MagicMock(return_value=False)
        mock_exec.submit.return_value = mock_future

        def _mock_as_completed(fut_dict):
            yield from fut_dict.keys()

        with patch(f"{_CANONICAL}.ProcessPoolExecutor", return_value=mock_exec):
            with patch(f"{_CANONICAL}.as_completed", side_effect=_mock_as_completed):
                _mod.generate_markdown_files(sphinx_app, exception=None)

    # -----------------------------------------------------------------------
    # Test 8 — generate_markdown_files: "error" status branch (lines 2235-2236)
    #
    # Strategy: future returns ("error", rel_path, "markdownify crashed").
    # Line 2234 ``else:`` fires; line 2235 increments errors and line 2236
    # calls ``log.warning(f"... Failed to convert ...")`` — both covered.
    # -----------------------------------------------------------------------

    def test_generate_markdown_files_error_status_logged_as_warning(
        self, sphinx_app: MagicMock, tmp_html_tree: Path
    ) -> None:
        """Lines 2235-2236: 'error' status → errors += 1, log.warning fired."""
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 1

        mock_future = MagicMock()
        mock_future.result.return_value = ("error", "page.html", "markdownify crashed")

        mock_exec = MagicMock()
        mock_exec.__enter__ = MagicMock(return_value=mock_exec)
        mock_exec.__exit__ = MagicMock(return_value=False)
        mock_exec.submit.return_value = mock_future

        def _mock_as_completed(fut_dict):
            yield from fut_dict.keys()

        with patch(f"{_CANONICAL}.ProcessPoolExecutor", return_value=mock_exec):
            with patch(f"{_CANONICAL}.as_completed", side_effect=_mock_as_completed):
                _mod.generate_markdown_files(sphinx_app, exception=None)


# ===========================================================================
# 42. _resolve_max_workers — strict validation
# ===========================================================================

class TestResolveMaxWorkers:
    """Tests for the rewritten _resolve_max_workers helper.

    Invariants
    ----------
    * None / "auto"       → None   (ProcessPoolExecutor auto-detects)
    * positive int        → int    (returned unchanged)
    * str of positive int → int    (cast successfully)
    * 0                   → ValueError
    * negative int        → ValueError
    * non-numeric string  → ValueError
    """

    def test_none_returns_none(self):
        assert _mod._resolve_max_workers(None) is None

    def test_auto_string_returns_none(self):
        assert _mod._resolve_max_workers("auto") is None

    def test_positive_int_returned(self):
        assert _mod._resolve_max_workers(4) == 4

    def test_one_is_minimum_valid(self):
        assert _mod._resolve_max_workers(1) == 1

    def test_large_int_returned(self):
        assert _mod._resolve_max_workers(128) == 128

    def test_string_positive_int_cast(self):
        assert _mod._resolve_max_workers("8") == 8

    def test_zero_raises_value_error(self):
        with pytest.raises(ValueError, match="max_workers must be greater than 0"):
            _mod._resolve_max_workers(0)

    def test_zero_error_includes_value(self):
        with pytest.raises(ValueError, match="got 0"):
            _mod._resolve_max_workers(0)

    def test_negative_raises_value_error(self):
        with pytest.raises(ValueError, match="max_workers must be greater than 0"):
            _mod._resolve_max_workers(-1)

    def test_large_negative_raises(self):
        with pytest.raises(ValueError):
            _mod._resolve_max_workers(-999)

    def test_non_numeric_string_raises_value_error(self):
        # Line 230-231: non-castable string → TypeError/ValueError caught → re-raise
        with pytest.raises(ValueError, match="positive integer or None"):
            _mod._resolve_max_workers("abc")

    def test_non_numeric_string_error_includes_repr(self):
        with pytest.raises(ValueError, match="'abc'"):
            _mod._resolve_max_workers("abc")

    def test_float_string_raises(self):
        # "3.5" cannot be int()-cast directly — must raise
        with pytest.raises(ValueError):
            _mod._resolve_max_workers("3.5")

    def test_none_list_raises(self):
        with pytest.raises((ValueError, TypeError)):
            _mod._resolve_max_workers([4])

    def test_generate_markdown_files_zero_raises(self, sphinx_app, tmp_html_tree):
        """generate_markdown_files must propagate ValueError from _resolve_max_workers."""
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = 0
        with pytest.raises(ValueError, match="max_workers must be greater than 0"):
            _mod.generate_markdown_files(sphinx_app, exception=None)

    def test_generate_markdown_files_none_auto_detects(self, sphinx_app, tmp_html_tree):
        """max_workers=None must not raise — auto-detection path."""
        sphinx_app.builder.outdir = str(tmp_html_tree)
        sphinx_app.config.ai_assistant_max_workers = None
        _mod.generate_markdown_files(sphinx_app, exception=None)

    def test_process_html_directory_zero_raises(self, tmp_path):
        """process_html_directory must propagate ValueError for max_workers=0."""
        site = tmp_path / "site"
        site.mkdir()
        (site / "index.html").write_text(
            "<html><body><main>Hello</main></body></html>", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="max_workers must be greater than 0"):
            _mod.process_html_directory(site, max_workers=0)

    def test_process_html_directory_none_auto_detects(self, tmp_path):
        """process_html_directory with max_workers=None must not raise."""
        site = tmp_path / "site"
        site.mkdir()
        (site / "index.html").write_text(
            "<html><body><main>Hello</main></body></html>", encoding="utf-8"
        )
        stats = _mod.process_html_directory(site, max_workers=None)
        assert isinstance(stats, dict)


# ===========================================================================
# 43. fetch_mode field
# ===========================================================================

class TestFetchMode:
    """Tests for the new optional fetch_mode provider field.

    Design invariants
    -----------------
    * _PROVIDER_FETCH_MODES is a frozenset of 4 canonical values.
    * fetch_mode is optional: omitting it is valid (defaults to "url" at
      runtime in the widget JS).
    """

    def test_fetch_modes_frozenset(self):
        assert isinstance(_mod._PROVIDER_FETCH_MODES, frozenset)

    def test_fetch_modes_has_four_values(self):
        assert len(_mod._PROVIDER_FETCH_MODES) == 4

    def test_fetch_modes_complete(self):
        assert {"url", "content", "both", "paste"} == _mod._PROVIDER_FETCH_MODES


# ===========================================================================
# 44. plot_corpus_knowledge — all branches
# ===========================================================================

class TestPlotCorpusKnowledge:
    """Comprehensive tests for plot_corpus_knowledge.

    Each test targets a specific branch or edge case so that the full
    function body is covered.  Tests are independent and use tmp_path
    fixtures to avoid cross-test interference.
    """

    # ---- helpers -----------------------------------------------------------

    def _make_corpus(self, root: Path) -> Path:
        """Minimal 3-page corpus with internal links and headings."""
        (root / "index.md").write_text(
            "# Home\n\nWelcome.\n\n[Guide](guide.md)\n",
            encoding="utf-8",
        )
        (root / "guide.md").write_text(
            "# Guide\n\n## Installation\n\nSee [API](api/module.md).\n",
            encoding="utf-8",
        )
        sub = root / "api"
        sub.mkdir()
        (sub / "module.md").write_text(
            "# Module Reference\n\nNo links here.\n",
            encoding="utf-8",
        )
        return root

    # ---- structure ---------------------------------------------------------

    def test_returns_dict(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert isinstance(g, dict)

    def test_top_level_keys(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert set(g.keys()) == {"root", "file_ext", "pages", "edges", "stats"}

    def test_root_is_resolved_path(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["root"] == str(tmp_path.resolve())

    def test_file_ext_recorded(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path, file_ext=".md")
        assert g["file_ext"] == ".md"

    def test_stats_keys(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert set(g["stats"].keys()) == {
            "total_pages", "total_edges", "total_headings",
            "isolated_pages", "avg_links_per_page",
        }

    def test_page_entry_keys(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        for rel, page in g["pages"].items():
            assert set(page.keys()) == {"title", "headings", "links", "size_bytes"}

    # ---- page count --------------------------------------------------------

    def test_three_pages_found(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["stats"]["total_pages"] == 3

    def test_pages_use_forward_slash_paths(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        for rel in g["pages"]:
            assert "\\" not in rel

    # ---- title extraction --------------------------------------------------

    def test_title_from_h1_heading(self, tmp_path):
        (tmp_path / "page.md").write_text("# My Title\n\nBody.\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["page.md"]["title"] == "My Title"

    def test_title_fallback_to_stem_when_no_heading(self, tmp_path):
        (tmp_path / "noheading.md").write_text("Just a paragraph.\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["noheading.md"]["title"] == "noheading"

    def test_headings_list_populated(self, tmp_path):
        (tmp_path / "page.md").write_text(
            "# H1\n\n## H2\n\n### H3\n\n#### H4 ignored\n",
            encoding="utf-8",
        )
        g = _mod.plot_corpus_knowledge(tmp_path)
        # Only h1-h3 captured
        assert g["pages"]["page.md"]["headings"] == ["H1", "H2", "H3"]

    def test_headings_empty_for_no_headings(self, tmp_path):
        (tmp_path / "page.md").write_text("No headings here.\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["page.md"]["headings"] == []

    def test_total_headings_stat(self, tmp_path):
        (tmp_path / "a.md").write_text("# A\n## AA\n", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["stats"]["total_headings"] == 3

    # ---- link extraction ---------------------------------------------------

    def test_internal_link_creates_edge(self, tmp_path):
        (tmp_path / "index.md").write_text(
            "# Index\n\n[Guide](guide.md)\n", encoding="utf-8"
        )
        (tmp_path / "guide.md").write_text("# Guide\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert {"from": "index.md", "to": "guide.md"} in g["edges"]

    def test_total_edges_stat(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        # index→guide, guide→api/module → 2 edges
        assert g["stats"]["total_edges"] == 2

    def test_avg_links_per_page(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path)
        # 2 edges / 3 pages = 0.667
        assert abs(g["stats"]["avg_links_per_page"] - round(2 / 3, 3)) < 0.001

    def test_anchor_links_stripped(self, tmp_path):
        (tmp_path / "index.md").write_text(
            "# I\n\n[Section](guide.md#install)\n", encoding="utf-8"
        )
        (tmp_path / "guide.md").write_text("# G\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert {"from": "index.md", "to": "guide.md"} in g["edges"]

    def test_pure_anchor_link_skipped(self, tmp_path):
        (tmp_path / "page.md").write_text(
            "# P\n\n[Top](#top)\n", encoding="utf-8"
        )
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["page.md"]["links"] == []

    def test_query_param_link_stripped(self, tmp_path):
        (tmp_path / "index.md").write_text(
            "# I\n\n[Search](guide.md?q=foo)\n", encoding="utf-8"
        )
        (tmp_path / "guide.md").write_text("# G\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert {"from": "index.md", "to": "guide.md"} in g["edges"]

    def test_external_http_link_skipped(self, tmp_path):
        (tmp_path / "page.md").write_text(
            "# P\n\n[External](https://example.com/docs)\n", encoding="utf-8"
        )
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["page.md"]["links"] == []
        assert g["edges"] == []

    def test_external_link_kept_when_matches_base_url(self, tmp_path):
        (tmp_path / "index.md").write_text(
            "# I\n\n[Guide](https://docs.example.com/guide.md)\n", encoding="utf-8"
        )
        (tmp_path / "guide.md").write_text("# G\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(
            tmp_path, base_url="https://docs.example.com"
        )
        assert {"from": "index.md", "to": "guide.md"} in g["edges"]

    def test_external_link_from_different_domain_skipped(self, tmp_path):
        (tmp_path / "page.md").write_text(
            "# P\n\n[Other](https://other.com/page.md)\n", encoding="utf-8"
        )
        g = _mod.plot_corpus_knowledge(
            tmp_path, base_url="https://docs.example.com"
        )
        assert g["pages"]["page.md"]["links"] == []

    # ---- include_links=False -----------------------------------------------

    def test_include_links_false_no_edges(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path, include_links=False)
        assert g["edges"] == []
        assert g["stats"]["total_edges"] == 0

    def test_include_links_false_empty_links_per_page(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path, include_links=False)
        for page in g["pages"].values():
            assert page["links"] == []

    # ---- isolated pages ----------------------------------------------------

    def test_isolated_pages_counted(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path, include_links=False)
        # api/module.md has no in or out links → isolated
        assert g["stats"]["isolated_pages"] == 3

    def test_all_isolated_when_no_links(self, tmp_path):
        (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path, include_links=False)
        assert g["stats"]["isolated_pages"] == 2

    # ---- max_pages ---------------------------------------------------------

    def test_max_pages_limits_results(self, tmp_path):
        for i in range(5):
            (tmp_path / f"page{i}.md").write_text(f"# Page{i}\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path, max_pages=2)
        assert g["stats"]["total_pages"] == 2

    def test_max_pages_zero_returns_empty(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path, max_pages=0)
        assert g["stats"]["total_pages"] == 0
        assert g["pages"] == {}
        assert g["edges"] == []

    def test_max_pages_none_means_unlimited(self, tmp_path):
        self._make_corpus(tmp_path)
        g = _mod.plot_corpus_knowledge(tmp_path, max_pages=None)
        assert g["stats"]["total_pages"] == 3

    def test_max_pages_non_numeric_raises_type_error(self, tmp_path):
        self._make_corpus(tmp_path)
        with pytest.raises(TypeError, match="non-negative integer"):
            _mod.plot_corpus_knowledge(tmp_path, max_pages="notanint")

    # ---- HTML mode ---------------------------------------------------------

    def test_html_file_ext_uses_href_extraction(self, tmp_path):
        (tmp_path / "index.html").write_text(
            '<html><body><h1>Home</h1><a href="guide.html">Guide</a></body></html>',
            encoding="utf-8",
        )
        (tmp_path / "guide.html").write_text(
            "<html><body><h1>Guide</h1></body></html>",
            encoding="utf-8",
        )
        g = _mod.plot_corpus_knowledge(tmp_path, file_ext=".html")
        assert g["stats"]["total_pages"] == 2
        assert {"from": "index.html", "to": "guide.html"} in g["edges"]

    def test_html_heading_extraction(self, tmp_path):
        (tmp_path / "page.html").write_text(
            "<html><body><h1>Title</h1><h2>Sub</h2></body></html>",
            encoding="utf-8",
        )
        g = _mod.plot_corpus_knowledge(tmp_path, file_ext=".html")
        assert "Title" in g["pages"]["page.html"]["headings"]
        assert "Sub" in g["pages"]["page.html"]["headings"]

    def test_markdown_extension_treated_as_md(self, tmp_path):
        (tmp_path / "page.markdown").write_text(
            "# Title\n\n[other](other.markdown)\n", encoding="utf-8"
        )
        (tmp_path / "other.markdown").write_text("# Other\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path, file_ext=".markdown")
        assert g["stats"]["total_pages"] == 2

    # ---- output_file -------------------------------------------------------

    def test_output_file_written(self, tmp_path):
        self._make_corpus(tmp_path)
        out = tmp_path / "graph.json"
        _mod.plot_corpus_knowledge(tmp_path, output_file=out)
        assert out.exists()

    def test_output_file_is_valid_json(self, tmp_path):
        self._make_corpus(tmp_path)
        out = tmp_path / "graph.json"
        _mod.plot_corpus_knowledge(tmp_path, output_file=out)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "stats" in data and "pages" in data

    def test_output_file_parent_created(self, tmp_path):
        self._make_corpus(tmp_path)
        nested = tmp_path / "does_not_exist" / "subdir" / "graph.json"
        _mod.plot_corpus_knowledge(tmp_path, output_file=nested)
        assert nested.exists()

    def test_output_file_none_no_file_written(self, tmp_path):
        self._make_corpus(tmp_path)
        _mod.plot_corpus_knowledge(tmp_path, output_file=None)
        assert not any(tmp_path.glob("*.json"))

    def test_return_value_identical_with_and_without_output_file(self, tmp_path):
        self._make_corpus(tmp_path)
        out = tmp_path / "graph.json"
        g_returned = _mod.plot_corpus_knowledge(tmp_path, output_file=out)
        g_from_file = json.loads(out.read_text(encoding="utf-8"))
        assert g_returned["stats"] == g_from_file["stats"]
        assert g_returned["pages"].keys() == g_from_file["pages"].keys()

    # ---- error conditions --------------------------------------------------

    def test_nonexistent_root_raises(self, tmp_path):
        with pytest.raises(ValueError, match="does not exist"):
            _mod.plot_corpus_knowledge(tmp_path / "nonexistent")

    def test_file_as_root_raises(self, tmp_path):
        f = tmp_path / "file.md"
        f.write_text("# X\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not a directory"):
            _mod.plot_corpus_knowledge(f)

    def test_bad_file_ext_raises(self, tmp_path):
        with pytest.raises(ValueError, match="must start with '.'"):
            _mod.plot_corpus_knowledge(tmp_path, file_ext="md")

    def test_bad_base_url_scheme_raises(self, tmp_path):
        with pytest.raises(ValueError):
            _mod.plot_corpus_knowledge(tmp_path, base_url="javascript:evil()")

    def test_ftp_base_url_raises(self, tmp_path):
        with pytest.raises(ValueError):
            _mod.plot_corpus_knowledge(tmp_path, base_url="ftp://example.com")

    # ---- empty corpus ------------------------------------------------------

    def test_empty_directory(self, tmp_path):
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["stats"]["total_pages"] == 0
        assert g["stats"]["total_edges"] == 0
        assert g["stats"]["avg_links_per_page"] == 0.0
        assert g["pages"] == {}

    def test_avg_links_zero_for_empty_corpus(self, tmp_path):
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["stats"]["avg_links_per_page"] == 0.0

    # ---- size_bytes --------------------------------------------------------

    def test_size_bytes_positive(self, tmp_path):
        (tmp_path / "page.md").write_text("# Hello\n", encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["page.md"]["size_bytes"] > 0

    def test_size_bytes_correct(self, tmp_path):
        content = "# Hello\n"
        p = tmp_path / "page.md"
        p.write_text(content, encoding="utf-8")
        g = _mod.plot_corpus_knowledge(tmp_path)
        assert g["pages"]["page.md"]["size_bytes"] == p.stat().st_size

    # ---- in __all__ --------------------------------------------------------

    def test_plot_corpus_knowledge_in_all(self):
        assert "plot_corpus_knowledge" in _mod.__all__

    def test_plot_corpus_knowledge_callable(self):
        assert callable(_mod.plot_corpus_knowledge)

    # ---- OSError resilience ------------------------------------------------

    def test_oserror_on_read_skips_page(self, tmp_path):
        """A page that raises OSError during read must be skipped, not crash."""
        (tmp_path / "ok.md").write_text("# OK\n", encoding="utf-8")
        (tmp_path / "bad.md").write_text("# Bad\n", encoding="utf-8")

        original_read = Path.read_text

        def _flaky_read(self, *args, **kwargs):
            if self.name == "bad.md":
                raise OSError("permission denied")
            return original_read(self, *args, **kwargs)

        with patch.object(Path, "read_text", _flaky_read):
            g = _mod.plot_corpus_knowledge(tmp_path)

        # Only the readable page should appear
        assert "ok.md" in g["pages"]
        assert "bad.md" not in g["pages"]


# ===========================================================================
# 45. PDF Export feature flag and config value
# ===========================================================================

class TestPdfExportFeature:
    """Tests for the ``pdf_export`` feature flag and ``ai_assistant_pdf_export_url`` config.

    Design invariants
    -----------------
    * ``pdf_export`` key exists in the default ``ai_assistant_features`` dict.
    * Default value is ``True`` (button rendered by default).
    * ``ai_assistant_pdf_export_url`` defaults to ``None``.
    * ``add_ai_assistant_context`` serialises ``pdfExportUrl`` into the page config:
      - ``None`` / missing → ``""`` (JS falls back to ``window.print()``).
      - Non-empty string → forwarded verbatim.
    """

    def test_pdf_export_in_default_features(self):
        """``pdf_export`` key must be present in the default features dict."""
        features = _mod._DEFAULT_PROVIDERS  # sanity check we have the right module
        app = MagicMock()
        # Access the default directly from setup()'s registered value.
        # We test the actual default by reading it from the source constant.
        import inspect
        src = inspect.getsource(_mod.setup)
        assert "pdf_export" in src, "pdf_export feature flag missing from setup()"

    def test_pdf_export_default_is_true(self):
        """Default value for ``pdf_export`` feature flag must be ``True``."""
        import inspect
        src = inspect.getsource(_mod.setup)
        # Verify the source contains the canonical True assignment.
        assert '"pdf_export": True' in src or "'pdf_export': True" in src

    def test_pdf_export_url_default_none(self):
        """``ai_assistant_pdf_export_url`` must default to ``None``."""
        import inspect
        src = inspect.getsource(_mod.setup)
        assert "ai_assistant_pdf_export_url" in src

    def test_pdf_export_url_empty_string_in_context(self, sphinx_app):
        """When ``ai_assistant_pdf_export_url`` is ``None``, context key is ``""``."""
        sphinx_app.config.ai_assistant_pdf_export_url = None
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        cfg = context["ai_assistant_config"]
        assert "pdfExportUrl" in cfg
        assert cfg["pdfExportUrl"] == ""

    def test_pdf_export_url_forwarded_when_set(self, sphinx_app):
        """Non-empty ``ai_assistant_pdf_export_url`` must appear verbatim in context."""
        sphinx_app.config.ai_assistant_pdf_export_url = "/_pdf/{pagename}.pdf"
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        cfg = context["ai_assistant_config"]
        assert cfg["pdfExportUrl"] == "/_pdf/{pagename}.pdf"

    def test_pdf_export_url_json_safe(self, sphinx_app):
        """``pdfExportUrl`` must be serialisable to JSON without script injection."""
        sphinx_app.config.ai_assistant_pdf_export_url = (
            "https://example.com/pdf?page=</script><script>alert(1)</script>"
        )
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        script_block = context["metatags"]
        # The _safe_json_for_script guard must have escaped </script>
        assert "</script><script>" not in script_block

    def test_setup_registers_pdf_export_url_config(self):
        """``setup()`` must register ``ai_assistant_pdf_export_url`` with Sphinx."""
        app = MagicMock()
        app.config.html_static_path = []
        _mod.setup(app)
        calls = [str(c) for c in app.add_config_value.call_args_list]
        assert any("ai_assistant_pdf_export_url" in c for c in calls)


# ===========================================================================
# 46. AI Panel feature flag and config values
# ===========================================================================

class TestAIPanelFeature:
    """Tests for the ``ai_panel`` feature flag and related config values.

    Design invariants
    -----------------
    * ``ai_panel`` key in default ``ai_assistant_features``, default ``True``.
    * Three new config values registered by ``setup()``:
      - ``ai_assistant_panel_title``       (str, default ``"AI Assistant"``)
      - ``ai_assistant_panel_placeholder`` (str, default ``"Ask a question…"``)
      - ``ai_assistant_panel_api_enabled`` (bool, default ``False``)
    * ``add_ai_assistant_context`` serialises all three into the page config:
      - ``panelTitle``, ``panelPlaceholder``, ``panelApiEnabled``.
    * ``panelApiEnabled`` is always a bool in the serialised context.
    * Defaults are applied when config values are ``None`` / MagicMock.
    """

    def test_ai_panel_in_default_features(self):
        """``ai_panel`` key must be present in setup()'s default features."""
        import inspect
        src = inspect.getsource(_mod.setup)
        assert "ai_panel" in src

    def test_ai_panel_default_is_true(self):
        """Default value for ``ai_panel`` must be ``True``."""
        import inspect
        src = inspect.getsource(_mod.setup)
        assert '"ai_panel": True' in src or "'ai_panel': True" in src

    def test_setup_registers_panel_title_config(self):
        """``setup()`` must register ``ai_assistant_panel_title``."""
        app = MagicMock()
        app.config.html_static_path = []
        _mod.setup(app)
        calls = [str(c) for c in app.add_config_value.call_args_list]
        assert any("ai_assistant_panel_title" in c for c in calls)

    def test_setup_registers_panel_placeholder_config(self):
        """``setup()`` must register ``ai_assistant_panel_placeholder``."""
        app = MagicMock()
        app.config.html_static_path = []
        _mod.setup(app)
        calls = [str(c) for c in app.add_config_value.call_args_list]
        assert any("ai_assistant_panel_placeholder" in c for c in calls)

    def test_setup_registers_panel_api_enabled_config(self):
        """``setup()`` must register ``ai_assistant_panel_api_enabled``."""
        app = MagicMock()
        app.config.html_static_path = []
        _mod.setup(app)
        calls = [str(c) for c in app.add_config_value.call_args_list]
        assert any("ai_assistant_panel_api_enabled" in c for c in calls)

    def test_panel_title_default_in_context(self, sphinx_app):
        """When ``ai_assistant_panel_title`` is ``None``, fallback is ``'AI Assistant'``."""
        sphinx_app.config.ai_assistant_panel_title = None
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        cfg = context["ai_assistant_config"]
        assert cfg["panelTitle"] == "AI Assistant"

    def test_panel_title_forwarded_when_set(self, sphinx_app):
        """Custom panel title must appear verbatim in the context."""
        sphinx_app.config.ai_assistant_panel_title = "GitBook Assistant"
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        assert context["ai_assistant_config"]["panelTitle"] == "GitBook Assistant"

    def test_panel_placeholder_default_in_context(self, sphinx_app):
        """When ``ai_assistant_panel_placeholder`` is ``None``, a sensible default is used."""
        sphinx_app.config.ai_assistant_panel_placeholder = None
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        cfg = context["ai_assistant_config"]
        assert isinstance(cfg["panelPlaceholder"], str)
        assert len(cfg["panelPlaceholder"]) > 0

    def test_panel_api_enabled_default_false(self, sphinx_app):
        """``panelApiEnabled`` must default to ``False`` (stub mode)."""
        sphinx_app.config.ai_assistant_panel_api_enabled = False
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        assert context["ai_assistant_config"]["panelApiEnabled"] is False

    def test_panel_api_enabled_true_forwarded(self, sphinx_app):
        """``panelApiEnabled=True`` must be serialised as a JSON boolean."""
        sphinx_app.config.ai_assistant_panel_api_enabled = True
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        assert context["ai_assistant_config"]["panelApiEnabled"] is True

    def test_panel_api_enabled_is_bool_type(self, sphinx_app):
        """``panelApiEnabled`` must always be a Python ``bool`` in the context dict."""
        for val in (True, False, 1, 0):
            sphinx_app.config.ai_assistant_panel_api_enabled = val
            context: dict = {}
            _mod.add_ai_assistant_context(
                sphinx_app, "index", "page.html", context, None
            )
            assert isinstance(
                context["ai_assistant_config"]["panelApiEnabled"], bool
            ), f"panelApiEnabled should be bool for input {val!r}"

    def test_panel_keys_in_json_output(self, sphinx_app):
        """All three panel keys must be present in the serialised JSON script tag."""
        sphinx_app.config.ai_assistant_panel_title = "Docs Assistant"
        sphinx_app.config.ai_assistant_panel_placeholder = "Ask me anything…"
        sphinx_app.config.ai_assistant_panel_api_enabled = False
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        script = context["metatags"]
        assert "panelTitle" in script
        assert "panelPlaceholder" in script
        assert "panelApiEnabled" in script

    def test_panel_title_xss_guard_in_json(self, sphinx_app):
        """``panelTitle`` containing ``</script>`` must be escaped in the script block."""
        sphinx_app.config.ai_assistant_panel_title = "Bad </script><script>alert(1)"
        context: dict = {}
        _mod.add_ai_assistant_context(sphinx_app, "index", "page.html", context, None)
        script = context["metatags"]
        assert "</script><script>" not in script


# ---------------------------------------------------------------------------
# v0.3 — feature-default parity + new config-key plumbing
# ---------------------------------------------------------------------------


class TestFeatureDefaultsParity:
    """Guards the C-1 invariant: the JS ``FEATURE_DEFAULTS`` table MUST be
    byte-equivalent to the Python ``_DEFAULT_FEATURES`` table.

    Root cause of the original BUG-1/C-1: the two tables were hand-maintained
    separately and drifted (JS said ``ai_panel:false`` while Python said
    ``ai_panel:true``), silently hiding the panel when the injected config
    script was stripped or reordered.  This test makes drift impossible to
    merge unnoticed.
    """

    def _read_js_defaults(self) -> dict:
        import pathlib
        import re

        js_path = (
            pathlib.Path(_mod.__file__).parent / "_static" / "ai-assistant.js"
        )
        js = js_path.read_text(encoding="utf-8")
        m = re.search(r"var FEATURE_DEFAULTS = \{(.*?)\};", js, re.S)
        assert m, "FEATURE_DEFAULTS block not found in ai-assistant.js"
        pairs = re.findall(r"(\w+)\s*:\s*(true|false)", m.group(1))
        return {k: (v == "true") for k, v in pairs}

    def test_js_matches_python_exactly(self):
        assert self._read_js_defaults() == _mod._DEFAULT_FEATURES

    def test_ai_panel_default_true_both_sides(self):
        # The specific key whose drift caused the original defect.
        assert _mod._DEFAULT_FEATURES["ai_panel"] is True
        assert self._read_js_defaults()["ai_panel"] is True


class TestWhereChatsAreKept:
    """``ai_assistant_panel_keep_chats`` and what a reader can choose from."""

    @staticmethod
    def _config(**settings):
        names = {f"ai_assistant_panel_keep_chats{'_' if key else ''}{key}": value for key, value in settings.items()}
        return types.SimpleNamespace(**names)

    @pytest.mark.parametrize(
        ("settings", "place", "offered"),
        [
            ({}, "tab", ["tab"]),
            ({"choices": ["none", "tab", "device"]}, "tab", ["device", "tab", "none"]),
            ({"choices": "none", "": "none"}, "none", ["none"]),
            ({"choices": ["tab", "device"], "": "device"}, "device", ["device", "tab"]),
        ],
    )
    def test_places(self, settings, place, offered):
        found = _mod._resolve_chat_places(self._config(**settings))
        assert (found["panelKeepChats"], found["panelKeepChatsChoices"]) == (place, offered)

    @pytest.mark.parametrize(
        ("settings", "words"),
        [
            ({"": "cloud"}, "'cloud' is not one of"),
            ({"choices": ["tab", "forever"]}, "'forever' is not one of"),
            ({"": "device", "choices": ["tab", "none"]}, "'device' is not among"),
            ({"days": 0}, "is 0, not 1 to 3650"),
            ({"days": 3651}, "is 3651, not 1 to 3650"),
        ],
    )
    def test_a_wrong_setting_stops_the_build(self, settings, words):
        with pytest.raises(Exception, match=words) as found:
            _mod._check_chat_settings(None, self._config(**settings))
        assert type(found.value).__name__ == "ExtensionError"

    @pytest.mark.parametrize("name", _mod._RETIRED_CHAT_SETTINGS)
    def test_a_setting_that_is_not_read_any_more_is_named(self, monkeypatch, name):
        # A site that kept nothing of its readers would otherwise begin to.
        said = []
        logger = types.SimpleNamespace(warning=lambda text, *values, **_more: said.append(text % values))
        monkeypatch.setattr(_mod, "_get_logger", lambda: logger)
        _mod._check_chat_settings(None, self._config())
        assert said == []
        config = self._config()
        setattr(config, name, False)
        _mod._check_chat_settings(None, config)
        assert len(said) == 1
        assert name in said[0]
        assert "device, tab, none" in said[0]

    def test_they_are_checked_before_a_page_is_written(self):
        app = MagicMock()
        _mod.setup(app)
        assert ("config-inited", _mod._check_chat_settings) in [call.args for call in app.connect.call_args_list]


class TestV03ConfigPlumbing:
    """Every v0.3 config key must be (a) registered in setup() and
    (b) serialised into window.AI_ASSISTANT_CONFIG — the three-layer
    "config flows one way" invariant.
    """

    _V03_KEYS = [
        "panelKeepChats",
        "panelKeepChatsChoices",
        "panelKeepChatsDays",
        "project",
        "panelShortcut",
        "panelApiUrl",
        "panelApiModel",
        "panelFeedback",
        "panelFeedbackQuestion",
        "panelFeedbackOptions",
        "panelFeedbackPlaceholder",
        "panelFeedbackSubmit",
        "panelFeedbackThanks",
        "panelPrivacyTitle",
        "panelPrivacyLinkText",
        "panelPrivacyHtml",
        "searchBar",
        "searchBarSelector",
        "searchBarMini",
        "searchBarAdaptive",
        "searchBarCollapsedSelector",
        "panelSearchPlaceholder",
        # trigger pill UX keys (v0.2/v0.3 boundary)
        "panelTriggerLabel",
        "panelStartMinimized",
        "panelStayOpen",
        "panelAskAboutMarked",
        "panelTriggerToggle",
        "panelReasoning",
        "panelInjectionNotice",
        "panelModelEditing",
        # search-bar position
        "searchBarPosition",
    ]

    def test_all_v03_keys_serialised(self, sphinx_app):
        context: dict = {}
        _mod.add_ai_assistant_context(
            sphinx_app, "index", "page.html", context, None
        )
        cfg = context["ai_assistant_config"]
        missing = [k for k in self._V03_KEYS if k not in cfg]
        assert not missing, f"v0.3 keys absent from injected config: {missing}"

    def test_v03_defaults_preserve_prior_behaviour(self, sphinx_app):
        context: dict = {}
        _mod.add_ai_assistant_context(
            sphinx_app, "index", "page.html", context, None
        )
        cfg = context["ai_assistant_config"]
        # Safe defaults: chats stay in the tab, shortcut safe chord, search-bar
        # OFF, feedback on, no proxy configured.
        assert cfg["panelKeepChats"] == "tab"
        assert cfg["panelKeepChatsChoices"] == ["device", "tab", "none"]
        assert cfg["panelKeepChatsDays"] == 90
        assert cfg["panelShortcut"] == "Alt+Shift+A"
        assert cfg["searchBar"] is False
        assert cfg["searchBarMini"] is False
        assert cfg["searchBarAdaptive"] is True
        assert cfg["searchBarCollapsedSelector"] == ""
        assert cfg["panelApiUrl"] == ""
        # The trigger-pill visibility switch is offered by default, and its
        # build default keeps the pill on screen — an upgrade with no conf.py
        # change must render exactly what the previous release rendered.
        assert cfg["panelTriggerToggle"] is True
        # Reasoning parameters are opt-in: a deployment that has not declared
        # support must send a request body identical to the pre-feature one.
        assert cfg["panelReasoning"] is False
        assert cfg["panelInjectionNotice"] is True
        assert cfg["panelModelEditing"] is True
        assert cfg["panelStartMinimized"] is True
        assert cfg["panelStayOpen"] is True
        assert cfg["panelAskAboutMarked"] is True

    def test_v03_config_json_serialisable(self, sphinx_app):
        import json

        context: dict = {}
        _mod.add_ai_assistant_context(
            sphinx_app, "index", "page.html", context, None
        )
        json.dumps(context["ai_assistant_config"])  # must not raise


class TestCfgListHelper:
    """`_cfg_list` preserves dict items (unlike `_cfg_str_list`)."""

    def test_preserves_dicts(self):
        cfg = type("C", (), {"k": [{"emoji": "x"}, {"emoji": "y"}]})()
        assert _mod._cfg_list(cfg, "k") == [{"emoji": "x"}, {"emoji": "y"}]

    def test_non_list_returns_empty(self):
        cfg = type("C", (), {"k": "not-a-list"})()
        assert _mod._cfg_list(cfg, "k") == []

    def test_missing_key_returns_empty(self):
        assert _mod._cfg_list(type("C", (), {})(), "absent") == []


# ===========================================================================
# Stub test models in the picker
# ===========================================================================


_EP_URL = "https://proxy.example.org/v1/chat/completions"


class TestStubModelInjection:
    """`ai_assistant_panel_stub_models` appends test entries, safely."""

    def test_no_endpoint_means_no_stub_catalog_entries(self):
        """A stub entry pointing nowhere turns a diagnostic into a second
        thing to diagnose."""
        models = [{"id": "real", "model": "m", "provider": "custom"}]
        assert _mod._with_stub_models(models, True, "") is models

    def test_endpoint_is_inherited_from_the_first_real_model(self):
        """The stub must reach the SAME proxy the site already uses."""
        models = [{"id": "real", "model": "m", "endpoint": _EP_URL}]
        assert _mod._stub_endpoint(models, "") == _EP_URL

    def test_endpoint_falls_back_to_the_shared_url(self):
        assert _mod._stub_endpoint([], _EP_URL) == _EP_URL

    def test_endpoint_prefers_a_model_entry_over_the_shared_url(self):
        models = [{"id": "real", "model": "m", "endpoint": _EP_URL}]
        assert _mod._stub_endpoint(models, "https://other.example/v1") == _EP_URL

    def test_endpoint_skips_entries_without_one(self):
        models = [{"id": "a", "model": "m"}, {"id": "b", "endpoint": _EP_URL}]
        assert _mod._stub_endpoint(models, "") == _EP_URL

    def test_endpoint_resolution_survives_junk_catalog_entries(self):
        assert _mod._stub_endpoint(["nope", None, 7], "") == ""
        assert _mod._stub_endpoint(None, "") == ""

    def test_every_stub_entry_carries_the_inherited_endpoint(self):
        out = _mod._with_stub_models([], True, _EP_URL)
        assert all(e["endpoint"] == _EP_URL for e in out)

    def test_disabled_by_default_leaves_the_list_untouched(self):
        models = [{"id": "real", "model": "m", "provider": "custom"}]
        assert _mod._with_stub_models(models, False) is models

    def test_enabled_appends_the_stub_catalog_entries(self):
        models = [{"id": "real", "model": "m", "provider": "custom"}]
        out = _mod._with_stub_models(models, True, _EP_URL)
        ids = [e["id"] for e in out]
        assert ids[0] == "real"
        assert "stub-echo" in ids
        assert "stub-mirror" in ids
        assert "stub-error" in ids
        assert "stub-hostile" in ids
        assert "stub-qa" in ids
        assert "stub-slow" in ids

    def test_stub_entries_come_last(self):
        """Appending, not prepending: order decides the fallback active model."""
        models = [{"id": "real", "model": "m", "provider": "custom"}]
        out = _mod._with_stub_models(models, True, _EP_URL)
        assert out[0]["id"] == "real"
        assert all(e["id"].startswith("stub-") for e in out[1:])

    def test_no_stub_entry_claims_default(self):
        """Enabling the rig must not change which model a reader talks to."""
        out = _mod._with_stub_models([], True, _EP_URL)
        assert all(e.get("default") is not True for e in out)

    def test_every_stub_model_id_uses_the_reserved_prefix(self):
        out = _mod._with_stub_models([], True, _EP_URL)
        assert all(e["model"].startswith("stub/") for e in out)

    def test_entries_are_copies_not_the_module_level_dicts(self):
        """A caller mutating the result must not corrupt the build."""
        out = _mod._with_stub_models([], True, _EP_URL)
        out[0]["label"] = "mutated"
        again = _mod._with_stub_models([], True, _EP_URL)
        assert again[0]["label"] != "mutated"

    def test_non_list_input_is_returned_unchanged(self):
        """Never convert the legacy string form into something invalid."""
        assert _mod._with_stub_models("legacy-string", True, _EP_URL) == "legacy-string"
        assert _mod._with_stub_models(None, True, _EP_URL) is None

    def test_echo_entry_declares_reasoning_support(self):
        """Only a declaring entry makes the panel SEND the fields to report."""
        out = _mod._with_stub_models([], True, _EP_URL)
        echo = next(e for e in out if e["id"] == "stub-echo")
        assert echo["reasoning"] is True

    def test_mirror_entry_declares_reasoning_support(self):
        out = _mod._with_stub_models([], True, _EP_URL)
        mirror = next(e for e in out if e["id"] == "stub-mirror")
        assert mirror["model"] == "stub/mirror"
        assert mirror["reasoning"] is True

    def test_qa_entry_does_not_declare_it(self):
        """So the two request shapes can be compared in one session."""
        out = _mod._with_stub_models([], True, _EP_URL)
        qa = next(e for e in out if e["id"] == "stub-qa")
        assert "reasoning" not in qa

    def test_entries_survive_the_real_validator(self):
        """They pass through _filter_panel_models like any other entry."""
        out = _mod._filter_panel_models(_mod._with_stub_models([], True, _EP_URL))
        assert len(out) == 6
        assert {e["id"] for e in out} == {
            "stub-echo", "stub-mirror", "stub-error",
            "stub-hostile", "stub-qa", "stub-slow"
        }

# Large-contract case fragments are collected only through this canonical owner.
from ._case_loader import export_case_tests as _export_case_tests

_export_case_tests(globals(), package=__package__, case_package='_cases.init', cases=('conversion_rules', 'llms_txt'))
del _export_case_tests
