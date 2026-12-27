"""Tests for :mod:`_extension_setup`: one import root, and no setting unread in silence."""

from __future__ import annotations

import ast
import shutil
import types
from pathlib import Path

import pytest
from sphinx.errors import ExtensionError

from .. import _CORE_PRIVATE_SUBMODULES, _OPTIONAL_PRIVATE_SUBMODULES
from .._extension_setup import (
    RETIRED_MEMBERS,
    SETTING_PREFIXES,
    STACK_MEMBERS,
    check_namespace,
    split_stack_name,
    unknown_settings,
    watch_settings,
)

INSTALLED = "scikitplot._externals._sphinx_ext"
LOCAL = "_sphinx_ext"


def _app(configured=(), loaded=(), previous=None):
    app = types.SimpleNamespace(
        config=types.SimpleNamespace(extensions=list(configured)),
        extensions={name: object() for name in loaded},
        connected=[],
    )
    app.connect = lambda event, handler, priority=500: app.connected.append(event)
    if previous is not None:
        app._scikitplot_sphinx_extension_root = previous
    return app


class TestOneNamespace:
    @pytest.mark.parametrize("root", [INSTALLED, LOCAL])
    def test_a_single_root_is_accepted_and_recorded(self, root):
        app = _app([root + "._sphinx_gallery_grid", "sphinx.ext.autodoc"])
        check_namespace(app, root)
        assert app._scikitplot_sphinx_extension_root == root

    def test_unrelated_extensions_do_not_count_as_a_root(self):
        app = _app(["sphinx.ext.autodoc", "myst_parser"])
        check_namespace(app, LOCAL)
        assert app._scikitplot_sphinx_extension_root == LOCAL

    @pytest.mark.parametrize(
        "helper",
        [
            # The documentation's own helper package is also called
            # ``_sphinx_ext``; it is not the stack and is not a second root.
            LOCAL + ".mpl_ext.redirect_from",
            LOCAL + ".sklearn_ext.doi_role",
            LOCAL + ".skplt_ext.version_info_extension",
            LOCAL + ".pydata_ext.gallery_directive",
            LOCAL,
        ],
    )
    def test_a_non_stack_package_named_like_the_local_root_is_ignored(self, helper):
        app = _app([helper, INSTALLED + "._sphinx_gallery_grid"], loaded=[helper])
        check_namespace(app, INSTALLED)
        assert app._scikitplot_sphinx_extension_root == INSTALLED

    def test_a_second_call_with_the_same_root_is_idempotent(self):
        app = _app([LOCAL + "._sphinx_collection"])
        check_namespace(app, LOCAL)
        check_namespace(app, LOCAL)
        assert app._scikitplot_sphinx_extension_root == LOCAL


class TestMixedNamespaces:
    def test_configured_extensions_from_two_roots_are_refused(self):
        app = _app([INSTALLED + "._sphinx_gallery_grid", LOCAL + "._sphinx_collection"])
        with pytest.raises(
            ExtensionError, match="Mixed scikit-plots extension namespaces"
        ):
            check_namespace(app, INSTALLED)

    def test_the_message_names_both_roots(self):
        app = _app([LOCAL + "._sphinx_collection"])
        with pytest.raises(ExtensionError) as caught:
            check_namespace(app, INSTALLED)
        assert INSTALLED in str(caught.value)
        assert LOCAL in str(caught.value)

    def test_an_already_loaded_extension_counts(self):
        app = _app(loaded=[LOCAL + "._sphinx_collection"])
        with pytest.raises(ExtensionError, match="Mixed"):
            check_namespace(app, INSTALLED)

    def test_a_root_recorded_by_an_earlier_extension_counts(self):
        app = _app(previous=LOCAL)
        with pytest.raises(ExtensionError, match="Mixed"):
            check_namespace(app, INSTALLED)

    def test_a_refused_call_does_not_record_its_root(self):
        app = _app(previous=LOCAL)
        with pytest.raises(ExtensionError):
            check_namespace(app, INSTALLED)
        assert app._scikitplot_sphinx_extension_root == LOCAL


class TestRetiredNames:
    @pytest.mark.parametrize(
        ("name", "replacement"),
        [
            (LOCAL + ".youtube_catalog", "_sphinx_youtube_gallery"),
            (INSTALLED + ".youtube_catalog", "_sphinx_youtube_gallery"),
            (LOCAL + ".collection", "_sphinx_collection"),
            (LOCAL + "._pydata_sphinx_theme", "_sphinx_gallery_grid"),
            (LOCAL + "._pydata_sphinx_theme.gallery_grid", "_pydata_component_list"),
        ],
    )
    def test_a_retired_entry_is_refused_with_its_replacement(self, name, replacement):
        with pytest.raises(ExtensionError) as caught:
            check_namespace(_app([name]), LOCAL)
        assert replacement in str(caught.value)
        assert "rebuild with -E" in str(caught.value)

    def test_the_current_collection_name_is_not_mistaken_for_the_retired_one(self):
        app = _app([LOCAL + "._sphinx_collection"])
        check_namespace(app, LOCAL)
        assert app._scikitplot_sphinx_extension_root == LOCAL


class TestSplitStackName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (INSTALLED + "._sphinx_collection", (INSTALLED, "_sphinx_collection")),
            (LOCAL + "._sphinx_collection.setup", (LOCAL, "_sphinx_collection")),
            (
                "vendor." + LOCAL + "._sphinx_rawfiles",
                ("vendor." + LOCAL, "_sphinx_rawfiles"),
            ),
            (LOCAL + ".youtube_catalog", (LOCAL, "youtube_catalog")),
            (LOCAL + ".mpl_ext.github", None),
            (LOCAL, None),
            ("sphinx.ext.autodoc", None),
            ("_sphinx_collection", None),
            ("scikitplot.externals._sphinxext.sphinx_tabs_patch", None),
            (None, None),
        ],
    )
    def test_only_declared_or_retired_members_are_stack_names(self, name, expected):
        assert split_stack_name(name) == expected

    def test_the_member_list_is_the_declared_registry(self):
        assert STACK_MEMBERS == _CORE_PRIVATE_SUBMODULES | _OPTIONAL_PRIVATE_SUBMODULES
        assert not STACK_MEMBERS & set(RETIRED_MEMBERS)


class TestUnknownSettings:
    KNOWN = ("ai_assistant_panel_title", "ai_assistant_position", "project")
    LOADED = ("_sphinx_ai_assistant",)

    def _names(self, *written, known=KNOWN, loaded=LOADED):
        return unknown_settings(written, known, loaded)

    def test_a_misspelled_name_is_found_with_the_nearest_one(self):
        assert self._names("ai_assistant_panl_title") == [
            ("ai_assistant_panl_title", "ai_assistant_panel_title")
        ]

    def test_only_what_follows_the_beginning_decides_which_name_is_near(self):
        # The beginning alone makes any two of our names look alike.
        assert self._names("ai_assistant_zzzz") == [("ai_assistant_zzzz", None)]

    def test_a_registered_name_is_no_mistake(self):
        assert self._names("ai_assistant_panel_title") == []

    @pytest.mark.parametrize(
        "name",
        [
            "_ai_assistant_helper",  # an underscore in front: the author's own
            "html_theme_optons",  # of Sphinx or of another extension
            "ai_assistan_position",  # does not begin like ours
        ],
    )
    def test_names_that_do_not_begin_like_ours_are_left_alone(self, name):
        assert self._names(name) == []

    def test_a_setting_of_an_extension_that_is_not_loaded_is_left_alone(self):
        assert self._names("feedback_endpoint") == []
        assert self._names("ai_assistant_position", known=(), loaded=()) == []

    def test_the_longest_beginning_says_whose_setting_it_is(self):
        name = "llms_txt_docref_title_prefix"
        known = ("llms_txt_exclude",)
        docref = "_sphinx_llm.sphinx_llm.docref"
        assert self._names(name, known=known, loaded=["_sphinx_llm"]) == []
        assert self._names(name, known=known, loaded=["_sphinx_llm", docref]) == [
            (name, None)
        ]

    def test_the_names_come_in_the_order_of_conf_py(self):
        found = self._names("ai_assistant_b", "ai_assistant_a")
        assert [name for name, _ in found] == ["ai_assistant_b", "ai_assistant_a"]

    def test_every_setting_of_the_stack_begins_like_a_listed_one(self):
        stack = Path(__file__).resolve().parents[1]
        prefixes = tuple(p for group in SETTING_PREFIXES.values() for p in group)
        names = {
            node.args[0].value
            for source in stack.rglob("*.py")
            if "tests" not in source.relative_to(stack).parts
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "add_config_value"
            and isinstance(node.args[0], ast.Constant)
        }
        assert "ai_assistant_panel_title" in names
        others = {name for name in names if not name.startswith(prefixes)}
        assert others == {"rawfiles"}  # one word: it has no beginning to go by

    def test_the_list_names_members_of_the_stack(self):
        members = {module.split(".")[0] for module in SETTING_PREFIXES}
        assert members <= STACK_MEMBERS


class TestWatchSettings:
    def test_several_extensions_ask_for_one_look(self):
        app = _app()
        watch_settings(app)
        watch_settings(app)
        check_namespace(app, INSTALLED)
        assert app.connected == ["config-inited"]

    def test_a_refused_extension_does_not_watch(self):
        app = _app(previous=LOCAL)
        with pytest.raises(ExtensionError):
            check_namespace(app, INSTALLED)
        assert app.connected == []


class TestBuildWithAWrongSetting:
    """Real builds, because Sphinx keeps the names of ``conf.py`` to itself."""

    PACKAGE = __package__.rsplit(".", 1)[0]

    def _warnings(self, sphinx_test_app, tmp_path, *lines, members=("_sphinx_feedback",)):
        pytest.importorskip("sphinx_design")
        source = tmp_path / "source"
        (source / "learn-ai").mkdir(parents=True)
        extensions = [f"{self.PACKAGE}.{member}" for member in members]
        conf = [f"extensions = {extensions!r}", *lines]
        (source / "conf.py").write_text("\n".join(conf) + "\n", encoding="utf-8")
        (source / "index.rst").write_text("Home\n====\n", encoding="utf-8")
        app, _ = sphinx_test_app(source, tmp_path / "build")
        text = app.warning.getvalue()
        return [line for line in text.splitlines() if "conf.py:" in line]

    def test_the_build_warns_once_and_names_the_right_setting(
        self, sphinx_test_app, tmp_path
    ):
        found = self._warnings(
            sphinx_test_app,
            tmp_path,
            "feedback_positon = 'sidebar'",
            members=("_sphinx_feedback", "_sphinx_gallery_grid"),
        )
        assert len(found) == 1
        assert "'feedback_positon'" in found[0]
        assert "'feedback_position'" in found[0]

    def test_a_removed_setting_is_told_without_a_wrong_hint(
        self, sphinx_test_app, tmp_path
    ):
        found = self._warnings(
            sphinx_test_app,
            tmp_path,
            "ai_learn_explorer_search_variant = 'classic'",
            members=("_sphinx_ai_learn",),
        )
        assert len(found) == 1
        assert "'ai_learn_explorer_search_variant'" in found[0]
        assert "nearest" not in found[0]

    @pytest.mark.parametrize(
        ("member", "name"),
        [
            ("_sphinx_ai_assistant", "ai_assistant_panl_title"),
            ("_sphinx_feedback", "feedback_endpont"),
            ("_sphinx_gallery_grid", "collection_show_mor"),
            ("_sphinx_jinja_render", "index_template_kwarg"),
            ("_sphinx_llm", "llms_txt_excludee"),
            ("_sphinxcontrib_youtube", "video_download_limt"),
            ("_sphinx_youtube_gallery", "youtube_catalog_pth"),
        ],
    )
    def test_every_extension_with_settings_looks(
        self, sphinx_test_app, tmp_path, member, name
    ):
        if member == "_sphinx_llm":
            pytest.importorskip("sphinx_markdown_builder")
        found = self._warnings(
            sphinx_test_app,
            tmp_path,
            f"{name} = None",
            "llms_txt_enabled = False",  # its second build has a log of its own
            members=(member,),
        )
        assert len(found) == 1
        assert repr(name) in found[0]

    def test_what_is_right_or_not_ours_is_not_told(self, sphinx_test_app, tmp_path):
        assert not self._warnings(
            sphinx_test_app,
            tmp_path,
            "import types as feedback_tools",
            "feedback_position = 'sidebar'",
            "_feedback_helper = 1",
            "ai_assistant_panl_title = 'not loaded'",
            "def setup(app):",
            "    app.add_config_value('feedback_of_this_site', '', 'html')",
            "feedback_of_this_site = 'x'",
        )

    def test_what_can_be_called_is_no_setting(self, sphinx_test_app, tmp_path):
        found = self._warnings(
            sphinx_test_app,
            tmp_path,
            "from functools import partial",
            "from os.path import join as feedback_join",
            "def feedback_url(): return 'x'",
            "class feedback_Tool: pass",
            "feedback_later = partial(feedback_url)",
            "feedback_positon = feedback_url()",
        )
        assert len(found) == 1
        assert "'feedback_positon'" in found[0]

    def test_it_is_told_before_an_extension_reads_its_settings(
        self, sphinx_test_app, tmp_path
    ):
        # One that stops the build here would hide the misspelled name.
        found = self._warnings(
            sphinx_test_app,
            tmp_path,
            "feedback_positon = 'sidebar'",
            "def read(app, config):",
            "    from sphinx.util import logging",
            "    logging.getLogger('site').warning('conf.py: stopped')",
            "def setup(app):",
            "    app.connect('config-inited', read)",
        )
        assert ["stopped" in line for line in found] == [False, True]

    def test_the_assistant_works_when_its_folder_was_copied_alone(
        self, sphinx_test_app, tmp_path, monkeypatch
    ):
        # Its README allows that. There is no shared file to look at the names.
        assistant = Path(__file__).resolve().parents[1] / "_sphinx_ai_assistant"
        copied = tmp_path / "ext" / "copied_ext" / "_sphinx_ai_assistant"
        copied.mkdir(parents=True)
        shutil.copy(assistant / "__init__.py", copied)
        monkeypatch.syspath_prepend(str(tmp_path / "ext"))
        source = tmp_path / "source"
        source.mkdir()
        conf = 'extensions = ["copied_ext._sphinx_ai_assistant"]\n'
        (source / "conf.py").write_text(conf, encoding="utf-8")
        (source / "index.rst").write_text("Home\n====\n", encoding="utf-8")
        app, _ = sphinx_test_app(source, tmp_path / "build")
        assert "copied_ext._sphinx_ai_assistant" in app.extensions
        assert "ai_assistant_panel_title" in app.config

    def test_the_warning_can_be_switched_off(self, sphinx_test_app, tmp_path):
        assert not self._warnings(
            sphinx_test_app,
            tmp_path,
            "feedback_positon = 'sidebar'",
            "suppress_warnings = ['scikitplot.unknown_setting']",
        )
