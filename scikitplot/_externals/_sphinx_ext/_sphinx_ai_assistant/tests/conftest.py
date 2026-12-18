# tests/_externals/_sphinx_ext/_sphinx_ai_assistant/conftest.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Pytest configuration and shared fixtures for
``scikitplot._externals._sphinx_ext._sphinx_ai_assistant`` tests.

Bootstrap
---------
All heavy dependencies (Sphinx, BeautifulSoup, markdownify) are available
when the full package is installed.  When running the submodule in isolation
(extracted ZIP, CI without the full scikitplot wheel), this conftest
registers the local ``__init__.py`` and ``_static/__init__.py`` under their
canonical dotted names so that all test imports work identically in both
environments.

Fixtures
--------
tmp_html_tree
    Minimal HTML directory tree used by integration-style tests.
sphinx_app
    Mock Sphinx application wired to ``tmp_html_tree``.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ._paths import RUNTIME_ROOT

# Recorded before anything below imports a service module; see
# pytest_collection_finish at the end of this file.
import logging as _logging

_ROOT_LOGGING_AT_IMPORT: dict = {
    "handlers": list(_logging.getLogger().handlers),
    "level": _logging.getLogger().level,
}
_SERVICE_LOGGING: dict = {"handlers": [], "level": None}

# ---------------------------------------------------------------------------
# Deployment environment: the services under test never see the ambient one
# ---------------------------------------------------------------------------
#
# DEVELOPER NOTES
# The proxy and model applications are configured by environment variables,
# and they read most of them once, when the module is imported. Test modules
# import them while pytest collects. So whatever the shell or the CI job had
# exported at that moment became the configuration of the service for every
# test of the session.
#
# With nothing exported the tests pass: that is a pull request from a fork,
# where GitHub provides no secrets. A push to ``main`` exported the
# repository's real ``HF_TOKEN``; the Hugging Face executor then reported
# itself ``enabled`` and ``test_model_capability_endpoint_is_on_demand_...``
# failed. More important than the failure: 2 800 tests ran against a service
# that held a live credential. A developer with ``HF_TOKEN`` in the shell is
# in the same position.
#
# So before any service module can be imported, every variable those
# services read by name is taken out of the process, and put back when the
# session ends. A test that needs a value sets it, with ``monkeypatch`` or
# in the environment it gives a child process; nothing is inherited.
#
# The names are read from the service sources, so a variable added to a
# service is covered without anybody remembering to list it here.

#: Directories, next to ``tests``, whose modules are deployed as services.
_SERVICE_PACKAGES: tuple[str, ...] = ("_hf_spaces_proxy", "_hf_spaces_model")


def _is_os_environ(node: ast.AST) -> bool:
    """Return True for the expression ``os.environ``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _literal(node: ast.AST) -> str:
    """Return the string a node spells out, or an empty string."""
    if isinstance(node, ast.Index):  # Python 3.8 wraps a subscript
        node = node.value  # type: ignore[attr-defined]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ""


def _environment_names_read_by(source: str) -> set[str]:
    """
    Return the variable names a module reads from ``os.environ`` by literal.

    Parameters
    ----------
    source : str
        Python source text.

    Returns
    -------
    set of str
        Names in ``os.environ.get("X")``, ``os.environ["X"]``,
        ``os.getenv("X")`` and the ``pop`` and ``setdefault`` forms. A name
        computed at run time is not a literal and is not returned.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        name = ""
        if isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute):
            owner, method = node.func.value, node.func.attr
            if (_is_os_environ(owner) and method in {"get", "pop", "setdefault"}) or (
                isinstance(owner, ast.Name) and owner.id == "os" and method == "getenv"
            ):
                name = _literal(node.args[0])
        elif isinstance(node, ast.Subscript) and _is_os_environ(node.value):
            name = _literal(node.slice)
        if name:
            names.add(name)
    return names


def _service_environment_names(root: Path) -> frozenset[str]:
    """
    Return every variable name the service packages under ``root`` read.

    Raises
    ------
    RuntimeError
        If no name is found although service packages exist: the scan no
        longer matches how the services read their configuration, and
        running on would mean running unprotected.
    """
    names: set[str] = set()
    scanned = 0
    for package in _SERVICE_PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            if "environ" not in text and "getenv" not in text:
                continue
            try:
                names |= _environment_names_read_by(text)
            except (SyntaxError, ValueError):
                # A file Python cannot parse cannot be imported either.
                continue
    if scanned and not names:
        raise RuntimeError(
            "no environment variable was found in the service sources under "
            f"{root}; tests/conftest.py can no longer isolate them"
        )
    return frozenset(names)


def _withhold_ambient_service_environment(names: frozenset[str]) -> dict[str, str]:
    """
    Remove ``names`` from the process environment and return what was there.

    Raises
    ------
    RuntimeError
        If a value was present and a service module is already imported: it
        has read that value, and removing it now would hide the fact.
    """
    held = {name: os.environ[name] for name in sorted(names) if name in os.environ}
    if held:
        prefix = __name__.rsplit(".", 2)[0] + "."
        loaded = sorted(
            module
            for module in sys.modules
            if module.startswith(tuple(prefix + package for package in _SERVICE_PACKAGES))
        )
        if loaded:
            raise RuntimeError(
                f"{loaded[0]} was imported before the test environment was isolated, "
                f"with {', '.join(held)} set; unset the variable(s) or run these "
                "tests so that this conftest is loaded first"
            )
    for name in held:
        del os.environ[name]
    return held


#: Every variable the services read by name.
SERVICE_ENVIRONMENT: frozenset[str] = _service_environment_names(RUNTIME_ROOT)

#: What the process held for those names when this file was imported. Names
#: only are ever shown; the values are kept to be put back.
_AMBIENT_SERVICE_ENVIRONMENT: dict[str, str] = _withhold_ambient_service_environment(
    SERVICE_ENVIRONMENT
)


def pytest_report_header(config: Any) -> "str | None":
    """Say which ambient variables the service tests do not see."""
    if not _AMBIENT_SERVICE_ENVIRONMENT:
        return None
    return (
        "sphinx-ai-assistant tests: withheld from the services under test: "
        + ", ".join(_AMBIENT_SERVICE_ENVIRONMENT)
    )


def pytest_unconfigure(config: Any) -> None:
    """Give the process back what was withheld, unless a test replaced it."""
    while _AMBIENT_SERVICE_ENVIRONMENT:
        name, value = _AMBIENT_SERVICE_ENVIRONMENT.popitem()
        os.environ.setdefault(name, value)

# ---------------------------------------------------------------------------
# Bootstrap: make the submodule importable under its canonical dotted name
# even when running in isolation (full scikitplot package NOT installed).
# ---------------------------------------------------------------------------

_CANONICAL_NAME: str = "scikitplot._externals._sphinx_ext._sphinx_ai_assistant"
_STATIC_NAME: str = _CANONICAL_NAME + "._static"

_PARENT_PACKAGES: tuple[str, ...] = (
    "scikitplot",
    "scikitplot._externals",
    "scikitplot._externals._sphinx_ext",
)


def _bootstrap_submodule() -> None:
    """
    Register the local package files under the canonical dotted path.

    Safe to call multiple times — exits immediately if the module is already
    present in :data:`sys.modules`.

    Notes
    -----
    The function:

    1. Registers stub :class:`types.ModuleType` objects for every missing
       parent package so ``import scikitplot._externals…`` does not raise
       :exc:`ImportError`.
    2. Loads ``_static/__init__.py`` as ``…._sphinx_ai_assistant._static``.
    3. Loads the main ``__init__.py`` as ``…._sphinx_ai_assistant``.

    Attaching ``_static`` as an attribute of the parent module makes
    relative imports (``from ._static import …``) work inside the loaded
    code.
    """
    if _CANONICAL_NAME in sys.modules:
        return  # full package is installed — nothing to do

    # ---- Step 1: stub parent packages ----------------------------------------
    for pkg in _PARENT_PACKAGES:
        if pkg not in sys.modules:
            stub = types.ModuleType(pkg)
            stub.__path__ = []  # type: ignore[attr-defined]
            stub.__package__ = pkg
            sys.modules[pkg] = stub

    _root = Path(__file__).parent.parent  # …/_sphinx_ai_assistant/

    # ---- Step 2: load _static subpackage first --------------------------------
    _static_init = _root / "_static" / "__init__.py"
    if _STATIC_NAME not in sys.modules and _static_init.exists():
        static_spec = importlib.util.spec_from_file_location(
            _STATIC_NAME, str(_static_init)
        )
        static_mod = importlib.util.module_from_spec(static_spec)  # type: ignore[arg-type]
        static_mod.__package__ = _STATIC_NAME
        sys.modules[_STATIC_NAME] = static_mod
        static_spec.loader.exec_module(static_mod)  # type: ignore[union-attr]

    # ---- Step 3: load main __init__.py ----------------------------------------
    main_spec = importlib.util.spec_from_file_location(
        _CANONICAL_NAME,
        str(_root / "__init__.py"),
        submodule_search_locations=[str(_root)],
    )
    main_mod = importlib.util.module_from_spec(main_spec)  # type: ignore[arg-type]
    main_mod.__package__ = _CANONICAL_NAME
    sys.modules[_CANONICAL_NAME] = main_mod
    main_spec.loader.exec_module(main_mod)  # type: ignore[union-attr]

    # Attach _static as attribute so relative imports inside main module work
    if _STATIC_NAME in sys.modules:
        main_mod._static = sys.modules[_STATIC_NAME]  # type: ignore[attr-defined]
        sys.modules[_CANONICAL_NAME + "._static"] = sys.modules[_STATIC_NAME]


# _bootstrap_submodule()


# ---------------------------------------------------------------------------
# Sphinx mock builder / app helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides: Any) -> MagicMock:
    """
    Return a minimal mock of a Sphinx Config object.

    Parameters
    ----------
    **overrides : Any
        Keyword arguments set as attributes on the returned mock.

    Returns
    -------
    unittest.mock.MagicMock
        A mock with sensible defaults for all config values the extension
        reads.

    Notes
    -----
    Keep this function in sync with every ``app.add_config_value`` call in
    :func:`~scikitplot._externals._sphinx_ext._sphinx_ai_assistant.setup`.
    Missing keys will cause ``MagicMock`` auto-attribute creation, which
    returns a new ``MagicMock`` instance and can lead to subtle test
    failures — for example in :func:`_cfg_str` / :func:`_cfg_bool` guards
    that explicitly check ``isinstance(val, str)``.
    """
    cfg = MagicMock()
    # Core toggles
    cfg.ai_assistant_enabled = True
    cfg.ai_assistant_position = "sidebar"
    cfg.ai_assistant_content_selector = "article"
    # Content selectors
    cfg.ai_assistant_content_selectors = [
        "article.bd-article",
        'div[role="main"]',
        'article[role="main"]',
    ]
    cfg.ai_assistant_theme_preset = None
    # Markdown generation
    cfg.ai_assistant_generate_markdown = True
    cfg.ai_assistant_markdown_exclude_patterns = [
        "genindex", "search", "py-modindex",
    ]
    cfg.ai_assistant_strip_tags = ["script", "style", "nav", "footer"]
    cfg.ai_assistant_max_workers = 1
    # llms.txt generation
    cfg.ai_assistant_generate_llms_txt = True
    cfg.ai_assistant_base_url = ""
    cfg.ai_assistant_llms_txt_max_entries = None
    cfg.ai_assistant_llms_txt_full_content = False
    # Features
    cfg.ai_assistant_features = {
        "markdown_export": True,
        "view_markdown": True,
        "ai_chat": True,
        "mcp_integration": False,
        "pdf_export": True,
        "ai_panel": True,
    }
    cfg.ai_assistant_providers = {}
    cfg.ai_assistant_ollama_model = "llama3.2:latest"
    cfg.ai_assistant_mcp_tools = {}
    # Prompt customisation
    cfg.ai_assistant_intention = None
    cfg.ai_assistant_custom_context = None
    cfg.ai_assistant_custom_prompt_prefix = None
    cfg.ai_assistant_include_raw_image = False
    # PDF export
    cfg.ai_assistant_pdf_export_url = None
    # AI panel
    cfg.ai_assistant_panel_title = "AI Assistant"
    cfg.ai_assistant_panel_placeholder = "Ask a question about this page\u2026"
    cfg.ai_assistant_panel_api_enabled = False
    cfg.ai_assistant_panel_page_help = True

    # Modern AI-assistant defaults.  Keep these concrete: a missing attribute
    # on MagicMock becomes another MagicMock, which is intentionally rejected
    # by the extension's strict config validators and can create unrelated
    # warnings/errors in tests that are trying to assert a different signal.
    # This list mirrors the literal defaults registered by setup().
    cfg.ai_assistant_pdf_url_mode_toggle = True
    cfg.ai_assistant_copy_mode = "browser"
    cfg.ai_assistant_copy_mode_toggle = True
    cfg.ai_assistant_llms_txt_format = "structured"
    cfg.ai_assistant_llms_txt_summary = None
    cfg.ai_assistant_llms_txt_sections = None
    cfg.ai_assistant_strict = False

    cfg.ai_assistant_panel_quick_questions = []
    cfg.ai_assistant_panel_speak_banner = True
    cfg.ai_assistant_panel_trigger_label = "Ask AI"
    cfg.ai_assistant_panel_start_minimized = True
    cfg.ai_assistant_panel_trigger_toggle = True
    cfg.ai_assistant_panel_reasoning = False
    cfg.ai_assistant_panel_effort_levels = []
    cfg.ai_assistant_panel_effort_default = ""
    cfg.ai_assistant_panel_stub_models = True
    cfg.ai_assistant_panel_injection_notice = True
    cfg.ai_assistant_panel_model_editing = True
    cfg.ai_assistant_panel_persist = True
    cfg.ai_assistant_panel_remember_conversation = True
    cfg.ai_assistant_panel_current_page_context = True
    cfg.ai_assistant_panel_shortcut = "Alt+Shift+A"
    cfg.ai_assistant_panel_mic_space_shortcut = True
    cfg.ai_assistant_panel_api_url = ""
    cfg.ai_assistant_panel_api_model = ""
    cfg.ai_assistant_panel_api_models = []
    cfg.ai_assistant_panel_api_streaming = True
    cfg.ai_assistant_panel_streaming_default = True
    cfg.ai_assistant_panel_inline_model_picker = True
    cfg.ai_assistant_panel_chat_privacy_banner = True
    cfg.ai_assistant_panel_chat_privacy_text = ""
    cfg.ai_assistant_panel_chat_privacy_more_text = "More information"
    cfg.ai_assistant_panel_activity_timeline = True
    cfg.ai_assistant_panel_activity_auto_collapse = True
    cfg.ai_assistant_panel_generated_file_preview = True

    cfg.ai_assistant_panel_usage_policy = True
    cfg.ai_assistant_panel_usage_policy_title = "Usage Policy"
    cfg.ai_assistant_panel_usage_policy_html = ""
    cfg.ai_assistant_panel_terms = True
    cfg.ai_assistant_panel_terms_title = "Terms of Service"
    cfg.ai_assistant_panel_terms_link_text = "Terms of Service"
    cfg.ai_assistant_panel_terms_html = ""
    cfg.ai_assistant_panel_share = True
    cfg.ai_assistant_panel_share_label = "Share"
    cfg.ai_assistant_panel_share_targets = []
    cfg.ai_assistant_panel_skill_generator = True
    cfg.ai_assistant_panel_links = True
    cfg.ai_assistant_panel_links_title = "Project Links"
    cfg.ai_assistant_panel_links_html = ""

    cfg.ai_assistant_panel_source = True
    cfg.ai_assistant_panel_source_url = ""
    cfg.ai_assistant_panel_source_label = "Source Repository"
    cfg.ai_assistant_panel_source_desc = ""
    cfg.ai_assistant_panel_source_btn_label = "Source"
    cfg.ai_assistant_panel_site = True
    cfg.ai_assistant_panel_site_url = ""
    cfg.ai_assistant_panel_site_label = "Project Website"
    cfg.ai_assistant_panel_site_desc = ""
    cfg.ai_assistant_panel_site_btn_label = "Website"
    cfg.ai_assistant_panel_dataset_repo = ""
    cfg.ai_assistant_panel_hf_space_url = ""
    cfg.ai_assistant_panel_hf_space_label = "HuggingFace Space"
    cfg.ai_assistant_panel_hf_dataset_url = ""
    cfg.ai_assistant_panel_hf_dataset_label = "HuggingFace Dataset"
    cfg.ai_assistant_panel_hf_endpoint_url = ""
    cfg.ai_assistant_panel_hf_endpoint_label = "Active Endpoint"

    cfg.ai_assistant_panel_hamburger = True
    cfg.ai_assistant_panel_feedback = True
    cfg.ai_assistant_panel_feedback_question = "Was this helpful?"
    cfg.ai_assistant_panel_feedback_options = []
    cfg.ai_assistant_panel_feedback_placeholder = ""
    cfg.ai_assistant_panel_feedback_submit = "Send feedback"
    cfg.ai_assistant_panel_feedback_thanks = "Thanks for your feedback!"
    cfg.ai_assistant_panel_feedback_scale = "auto"
    cfg.ai_assistant_panel_feedback_review_default = True
    cfg.ai_assistant_panel_page_integration_default = False

    cfg.ai_assistant_isolation_origin = ""
    cfg.ai_assistant_isolation_frame_path = "/ai-assistant-isolated.html"
    cfg.ai_assistant_isolation_context_max_chars = 200000
    cfg.ai_assistant_isolation_parent_origins = []
    cfg.ai_assistant_isolation_allow_microphone = False

    cfg.ai_assistant_allow_runtime_tokens = False
    cfg.ai_assistant_allow_credentialed_fetch = False
    cfg.ai_assistant_global_share_ttl_days = 30
    cfg.ai_assistant_endpoint_profiles = {}
    cfg.ai_assistant_endpoint_default_profile = ""

    cfg.ai_assistant_panel_privacy_title = "Privacy & Responsibility"
    cfg.ai_assistant_panel_privacy_link_text = "Privacy & Responsibility"
    cfg.ai_assistant_panel_privacy_html = ""
    cfg.ai_assistant_search_bar = False
    cfg.ai_assistant_search_bar_selector = ""
    cfg.ai_assistant_search_bar_position = "top"
    cfg.ai_assistant_search_bar_mini = False
    cfg.ai_assistant_search_bar_adaptive = True
    cfg.ai_assistant_search_bar_collapsed_selector = ""
    cfg.ai_assistant_panel_search_placeholder = "Ask AI about these docs…"

    # Standard Sphinx values
    cfg.html_baseurl = ""
    cfg.html_static_path = []
    cfg.project = "TestProject"
    for key, val in overrides.items():
        setattr(cfg, key, val)
    return cfg


def _make_builder(outdir: str) -> MagicMock:
    """
    Return a mock :class:`sphinx.builders.html.StandaloneHTMLBuilder`.

    Parameters
    ----------
    outdir : str
        Path to the mock build output directory.

    Returns
    -------
    unittest.mock.MagicMock
        Spec'd against the real ``StandaloneHTMLBuilder`` class so that
        ``isinstance`` checks pass.
    """
    from sphinx.builders.html import StandaloneHTMLBuilder  # real class for isinstance
    builder = MagicMock(spec=StandaloneHTMLBuilder)
    builder.outdir = outdir
    return builder


def _make_app(outdir: str, **config_overrides: Any) -> MagicMock:
    """
    Return a mock Sphinx application.

    Parameters
    ----------
    outdir : str
        Build output directory path.
    **config_overrides : Any
        Forwarded to :func:`_make_config`.

    Returns
    -------
    unittest.mock.MagicMock
        Mock app with ``.config`` and ``.builder`` attributes set.
    """
    app = MagicMock()
    app.config = _make_config(**config_overrides)
    app.builder = _make_builder(outdir)
    return app


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_html_tree(tmp_path: Path) -> Path:
    """
    Create a minimal HTML output tree for integration-style tests.

    Returns
    -------
    pathlib.Path
        Root of the temporary output directory.

    Notes
    -----
    Tree layout::

        html/
        ├── index.html          — article[role="main"]
        ├── genindex.html       — div[role="main"]  (excluded by default)
        └── api/
            └── module.html     — article.bd-article
    """
    outdir = tmp_path / "html"
    outdir.mkdir()
    (outdir / "index.html").write_text(
        '<html><body><article role="main"><h1>Hello</h1><p>World</p></article>'
        "</body></html>",
        encoding="utf-8",
    )
    (outdir / "genindex.html").write_text(
        '<html><body><div role="main">Index</div></body></html>',
        encoding="utf-8",
    )
    sub = outdir / "api"
    sub.mkdir()
    (sub / "module.html").write_text(
        '<html><body><article class="bd-article">API docs</article></body></html>',
        encoding="utf-8",
    )
    return outdir


# ---------------------------------------------------------------------------
# Catalog-membership helpers (generate_markdown_files / generate_llms_txt)
# ---------------------------------------------------------------------------
#
# These live here rather than in a test module because three test classes need
# them and a second copy is how two copies of one rule drift apart. Tune the
# stub configuration in one place: ``_AI_APP_DEFAULTS``.


class _AiConfig(types.SimpleNamespace):
    """
    Stand-in for ``app.config``; an unset option reads as ``None``.

    Notes
    -----
    A ``MagicMock`` config cannot be used for these tests: every attribute is
    truthy and iterable, so a hook that asks whether the environment holds any
    documents reads a mock as "present, and empty".
    """

    def __getattr__(self, name: str) -> None:
        return None


#: One place to tune the stub build configuration.
_AI_APP_DEFAULTS: dict[str, Any] = {
    "ai_assistant_generate_markdown": True,
    "ai_assistant_generate_llms_txt": True,
    "ai_assistant_base_url": "https://example.invalid/docs",
    "html_baseurl": "",
    "project": "Probe",
    "ai_assistant_llms_txt_format": "flat",
    "ai_assistant_llms_txt_full_content": False,
    "ai_assistant_llms_txt_max_entries": None,
    "ai_assistant_markdown_exclude_patterns": [],
    "ai_assistant_content_selectors": [],
    "ai_assistant_max_workers": 1,
    # Sphinx supplies a default for this; the stub must too, or the hook fails
    # on the stub rather than on whatever it is being tested for.
    "ai_assistant_strip_tags": ["script", "style"],
}


def _make_ai_app(outdir: Any, **options: Any) -> Any:
    """
    Return a stub application with a real ``StandaloneHTMLBuilder``.

    Parameters
    ----------
    outdir : path-like
        Build output directory.
    **options : Any
        Overrides applied over :data:`_AI_APP_DEFAULTS`.
    """
    from sphinx.builders.html import StandaloneHTMLBuilder  # noqa: PLC0415

    builder = object.__new__(StandaloneHTMLBuilder)
    builder.outdir = str(outdir)
    config = dict(_AI_APP_DEFAULTS)
    config.update(options)
    return types.SimpleNamespace(builder=builder, config=_AiConfig(**config))


def register_generated_markdown(mod: Any, app: Any, names: Any = None) -> list[str]:
    """
    Record the pages a build produced, as the markdown hook would.

    Parameters
    ----------
    mod : module
        The extension module under test.
    app : object
        Application whose registry to populate.
    names : sequence of str or None, optional
        Page names to register. ``None`` registers every ``.md`` file present
        in the build output directory.

    Returns
    -------
    list of str
        The registered names.

    Notes
    -----
    The catalog lists what a build produced, not what is on disk, so a test
    that writes markdown and then calls the catalog hook has to say which of it
    this build produced. Before that rule existed the two were the same thing.
    """
    outdir = Path(app.builder.outdir)
    if names is None:
        names = sorted(
            path.relative_to(outdir).as_posix() for path in outdir.rglob("*.md")
        )
    mod.set_generated_markdown(app, list(names))
    return list(names)


def _seed_catalog(mod: Any, outdir: Any, generated: Any = (), foreign: Any = ()) -> Any:
    """
    Write markdown and return an app whose registry lists ``generated``.

    Parameters
    ----------
    mod : module
        The extension module under test.
    outdir : path-like
        Build output directory.
    generated : sequence of str, optional
        Pages this build produced; these enter the registry.
    foreign : sequence of str, optional
        Markdown present in the output directory that this build did not
        produce -- copied by ``html_extra_path``, shipped under ``_static``, or
        left behind by an earlier build. Written to disk, never registered.
    """
    for name in list(generated) + list(foreign):
        target = Path(outdir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {name}\n\nbody\n", encoding="utf-8")
    app = _make_ai_app(outdir)
    mod.set_generated_markdown(app, list(generated))
    return app


def _read_catalog(outdir: Any) -> Any:
    """Return the written ``llms.txt`` text, or ``None`` if none was written."""
    path = Path(outdir) / "llms.txt"
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _catalog_entries(text: Any) -> list[str]:
    """Return the markdown paths a catalog lists."""
    return [
        line.strip()
        for line in (text or "").splitlines()
        if line.strip().endswith(".md")
    ]


@pytest.fixture()
def ai_app():
    """Return the :func:`_make_ai_app` factory."""
    return _make_ai_app


@pytest.fixture()
def failed_build():
    """Return an exception standing for a build that did not succeed."""
    return RuntimeError("build failed")


@pytest.fixture()
def sphinx_app(tmp_html_tree: Path) -> MagicMock:
    """Mock Sphinx app wired to the ``tmp_html_tree`` output directory."""
    return _make_app(str(tmp_html_tree))


# Re-export helpers so test modules can do:
#   from conftest import _make_app
__all__ = [
    "_make_config",
    "_make_builder",
    "_make_app",
    "_make_ai_app",
    "_seed_catalog",
    "_read_catalog",
    "_catalog_entries",
    "register_generated_markdown",
]


# ---------------------------------------------------------------------------
# Root logging: the service configuration stays inside this package
# ---------------------------------------------------------------------------


def _held_service_handlers() -> list:
    """Return the service handlers taken off the root logger after collection."""
    return _SERVICE_LOGGING["handlers"]


def pytest_collection_finish(session: Any) -> None:
    """
    Take the service's logging configuration off the root logger.

    Notes
    -----
    **Developer notes.** The proxy and model applications configure logging
    for a service when they are imported: they replace the root logger's
    handlers with one whose filter rewrites URLs in a log record *in place*,
    and lower the root level to ``INFO``. Test modules import them while
    pytest collects, so by the time the first test of the whole session ran
    that handler was on the root logger, and it stayed there for every test
    in every package: a test anywhere that read a URL from a captured record
    found ``<url-redacted>``.

    Whatever was added to the root logger between the import of this file and
    the end of collection is removed here and held, and the level is put
    back. :func:`_service_logging_inside_this_package` installs it again for
    the tests of this package only, so they run as they always have.
    """
    import logging

    root = logging.getLogger()
    before = _ROOT_LOGGING_AT_IMPORT
    added = [handler for handler in root.handlers if handler not in before["handlers"]]
    _SERVICE_LOGGING["handlers"] = added
    _SERVICE_LOGGING["level"] = root.level
    for handler in added:
        root.removeHandler(handler)
    root.setLevel(before["level"])


@pytest.fixture(scope="package", autouse=True)
def _service_logging_inside_this_package():
    """Install the service's root handlers for this package's tests only."""
    import logging

    root = logging.getLogger()
    outside_level = root.level
    outside = list(root.handlers)
    for handler in reversed(_held_service_handlers()):
        if handler not in root.handlers:
            root.handlers.insert(0, handler)
    if _SERVICE_LOGGING["level"] is not None:
        root.setLevel(_SERVICE_LOGGING["level"])
    try:
        yield
    finally:
        _remove_handlers_added_since(outside)
        root.setLevel(outside_level)


@pytest.fixture(autouse=True)
def _root_logging_restored_after_each_test():
    """
    Undo any root-logger change a test makes, after that test.

    Notes
    -----
    **Developer notes.** Some code under test configures the root logger as a
    side effect: ``deduplicate_dataset.main()`` installs CLI handlers, and
    importing a service app replaces the handlers outright. Inside a test that
    change outlived the test, so the next test on the same xdist worker ran
    with the wrong handlers; ``test_root_logging_isolation`` failed whenever
    the scheduler put it after ``test_deduplicate_dataset`` or
    ``test_bounded_remote_response``. Each test now starts from, and leaves,
    the root logger it was given.
    """
    import logging

    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    try:
        yield
    finally:
        _restore_root_logging(handlers, level)


def _restore_root_logging(handlers: list, level: int) -> None:
    """
    Put the root logger back to *handlers* and *level*.

    Parameters
    ----------
    handlers : list of logging.Handler
        The root handlers to restore, in order.
    level : int
        The root level to restore.

    Notes
    -----
    pytest's own capture handlers come and go around each test phase and are
    left alone.
    """
    import logging

    root = logging.getLogger()
    for handler in list(root.handlers):
        ours = type(handler).__module__.startswith("_pytest.")
        if handler not in handlers and not ours:
            root.removeHandler(handler)
    for index, handler in enumerate(handlers):
        if handler not in root.handlers:
            root.handlers.insert(min(index, len(root.handlers)), handler)
    root.setLevel(level)


def _remove_handlers_added_since(outside: list) -> None:
    """
    Remove root handlers that are neither in ``outside`` nor pytest's own.

    Parameters
    ----------
    outside : list of logging.Handler
        The root logger's handlers before this package's tests ran.

    Notes
    -----
    **Developer notes.** A test here may configure service logging again, so
    the handlers to remove are not only the ones held after collection.
    pytest attaches and detaches its own capture handlers around every test
    phase; those are recognised by their module and left for pytest.
    """
    import logging

    root = logging.getLogger()
    for handler in list(root.handlers):
        ours = type(handler).__module__.startswith("_pytest.")
        if handler not in outside and not ours:
            root.removeHandler(handler)


# ---------------------------------------------------------------------------
# Optional dependencies: a missing one skips the module, not the session
# ---------------------------------------------------------------------------
#
# The same rule holds when a test body imports one (directly, or through the
# service it calls): ``pytest_runtest_makereport`` turns that failure into a
# skip. A test that runs a service in a subprocess cannot see the child's
# import error, so it declares what it needs with
# ``@pytest.mark.optional_deps("fastapi", ...)`` and is skipped up front.
#
# An installed scikit-plots does not pull in the proxy's or the HTML
# converter's packages, so their test modules used to fail collection by the
# dozen and hide real errors. Importing the module here first lets a missing
# package from ``_optional.OPTIONAL_IMPORTS`` become a visible skip
# (``pytest -rs``); every other import failure is left to pytest unchanged.


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: Any):
    from ._optional import missing_optional_import

    missing = None
    if isinstance(collector, pytest.Module):
        try:
            collector.obj  # noqa: B018 -- imports the module (cached on success)
        except collector.CollectError as exc:
            missing = missing_optional_import(exc)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001,S110 -- pytest reports it below
            # A module-level skip or any other outcome: pytest's own import,
            # after the yield, raises it again and reports it as usual.
            pass
    outcome = yield
    if missing is None:
        return
    report = outcome.get_result()
    if report.failed:
        report.outcome = "skipped"
        report.longrepr = (
            str(collector.path),
            0,
            f"Skipped: optional dependency {missing!r} is not installed",
        )
        report.result = []


def pytest_configure(config: Any) -> None:
    config.addinivalue_line(
        "markers",
        "optional_deps(*names): skip unless every named optional package imports "
        "(see tests/_optional.py)",
    )


def pytest_runtest_setup(item: Any) -> None:
    from ._optional import absent_optional_imports

    marker = item.get_closest_marker("optional_deps")
    if marker is None:
        return
    absent = absent_optional_imports(marker.args)
    if absent:
        pytest.skip(f"optional dependency {absent[0]!r} is not installed")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: Any, call: Any):
    from ._optional import missing_optional_import

    outcome = yield
    report = outcome.get_result()
    if not (report.failed and call.excinfo is not None):
        return
    missing = missing_optional_import(call.excinfo.value)
    if missing is not None:
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.location[1] or 0,
            f"Skipped: optional dependency {missing!r} is not installed",
        )
