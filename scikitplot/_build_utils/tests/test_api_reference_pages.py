# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The pages rendered from ``docs/source/apis``: every row of the index leads somewhere."""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "source"

pytestmark = pytest.mark.skipif(
    not (DOCS / "apis_reference.py").is_file(), reason="needs a source checkout"
)


def _functions():
    """The page logic of ``apis_reference.py`` without its data, which imports the package."""
    source = (DOCS / "apis_reference.py").read_text(encoding="utf-8")
    module = types.ModuleType("apis_reference_logic")
    logic = source[: source.index("CONFIGURING APIS_REFERENCE")]
    exec(compile(logic[: logic.rindex('"""')], "apis_reference.py", "exec"), module.__dict__)
    return module


def _render(name, **values):
    jinja2 = pytest.importorskip("jinja2")
    environment = jinja2.Environment(undefined=jinja2.StrictUndefined)
    _functions().register_api_jinja_globals(environment)
    text = (DOCS / "apis" / f"{name}.rst.template").read_text(encoding="utf-8")
    return environment.from_string(text).render(**values)


def _submodule(document_in=None):
    """A description about ``json.decoder``, which any interpreter can import."""
    return _functions()._get_submodule("json", "decoder", document_in=document_in)


def _module_info(*sections):
    return {"short_summary": "S.", "description": None, "sections": list(sections)}


def _page_targets(page):
    """Full names a page documents, read as Sphinx reads it: ``currentmodule`` holds until the next."""
    current, inside, names = None, False, []
    for line in page.splitlines():
        directive = re.match(r"\.\. (\w+):: ?(.*)", line)
        if directive:
            inside = directive[1] == "autosummary"
            if directive[1] in ("automodule", "currentmodule"):
                current = directive[2]
        elif inside and re.match(r"  [A-Za-z_]", line):
            names.append(f"{current}.{line.strip()}")
    return names


def test_the_index_links_what_the_page_documents():
    info = _module_info(
        {"title": "A", "description": _submodule(document_in="public"), "autosummary": ["f", "g"]},
        {"title": "B", "description": None, "autosummary": ["h"]},
    )
    page = _render("module", module="public", module_info=info)
    index = _render("index", APIS_REFERENCE=[("public", info)], DEPRECATED_APIS_REFERENCE=[])
    assert _page_targets(page) == ["public.f", "public.g", "public.h"]
    assert re.findall(r":obj:`~([^`]+)`", index) == _page_targets(page)
    assert re.findall(r"autoshortsummary:: (\S+)", index) == _page_targets(page)


def test_without_document_in_the_names_stay_with_the_submodule():
    info = _module_info({"title": "A", "description": _submodule(), "autosummary": ["f"]})
    assert _page_targets(_render("module", module="public", module_info=info)) == ["json.f"]


def test_a_documented_submodule_is_not_listed_again():
    info = _module_info(
        {
            "title": "A",
            "description": _submodule(),
            "autosummary": ["decoder", "decoder.f"],
            "classes": ["json.decoder", "decoder.F"],
        }
    )
    page = _render("module", module="json", module_info=info)
    assert _page_targets(page) == ["json.decoder.f"]
    assert ".. inheritance-diagram:: decoder.F\n" in page


def test_equal_titles_get_different_anchors():
    info = _module_info(*({"title": "Same title", "description": None, "autosummary": ["f"]} for _ in range(3)))
    page = _render("module", module="scikitplot.x", module_info=info)
    assert re.findall(r"_(x_ref-\S+):", page) == [
        "x_ref-same-title", "x_ref-same-title-2", "x_ref-same-title-3",
    ]  # fmt: skip


def test_a_type_alias_has_a_page(tmp_path):
    """``dict[str, Any]``: numpydoc's signature for it made Sphinx drop the whole entry."""
    pytest.importorskip("numpydoc")
    application = pytest.importorskip("sphinx.application")
    (tmp_path / "aliases_of_test.py").write_text(
        "from typing import Any\nMetadataDict = dict[str, Any]\n"
        "def f(a, b=1):\n    '''Do.'''\n",
        encoding="utf-8",
    )
    (tmp_path / "index.rst").write_text(
        "T\n=\n\n.. autodata:: aliases_of_test.MetadataDict\n\n.. autofunction:: aliases_of_test.f\n",
        encoding="utf-8",
    )
    (tmp_path / "conf.py").write_text(
        f"import sys\nsys.path[:0] = [{str(tmp_path)!r}, {str(DOCS / '_sphinx_ext')!r}]\n"
        "extensions = ['sphinx.ext.autodoc', 'numpydoc', 'skplt_ext.autodoc_extension']\n",
        encoding="utf-8",
    )
    # As ``sphinx-build`` does: what a build registers in docutils must not
    # stay for the next build of this process.
    with pytest.importorskip("sphinx.util.docutils").docutils_namespace():
        app = application.Sphinx(
            tmp_path, tmp_path, tmp_path / "out", tmp_path / "trees", "html", status=None, warning=None
        )
        app.build()
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert 'id="aliases_of_test.MetadataDict"' in page
    assert "new empty dictionary" not in re.sub(r"<dd>.*?</dd>", "", page, flags=re.S)
    assert '<span class="n"><span class="pre">b</span></span>' in page  # functions keep theirs


# The small package whose constants the next tests document.
_WORDS = {
    "__init__.py": """
        from math import pi as COMPILED

        from ._hub import *
        from ._hub import RENAMED, WITH_WORDS
        from ._values import *
        """,
    "_hub.py": """
        from ._one import *
        from ._two import *
        from ._types import *
        from ._types import _LONG_NAME as RENAMED
        """,
    "_one.py": """
        #: The size of one.
        SIZE = 10
        """,
    "_two.py": """
        #: The size of two.
        SIZE = 10
        """,
    "_types.py": """
        from dataclasses import dataclass

        #: Zero-based offset. More words
        #: follow.
        Offset = int
        #: Any metadata.
        Metadata = dict[str, int]
        #: Its words, not its value.
        WITH_WORDS = 5
        #: Said behind two imports.
        _LONG_NAME = (1, 2)


        class Tuned:
            \"""The words of the class.\"""

            def __init__(self, words=None):
                if words:
                    self.__doc__ = words


        OWN_WORDS = Tuned("The words of the instance.")
        CLASS_WORDS = Tuned()


        @dataclass(frozen=True)
        class Policy:
            \"""The words of the policy.\"""

            schemes: frozenset


        #: Three schemes.
        POLICY = Policy(frozenset({"http", "https", "file"}))
        """,
    "_values.py": """
        import os
        from pathlib import Path

        if not os:
            from . import ROUND
        ROUND = -5
        NUMBER = 0.5
        FLAG = True
        SAME = NUMBER
        TEXT_60 = "%s"
        TEXT_61 = "%s."
        PAIR = ("a", 1)
        NESTED = (("a", 1),)
        LONG_PAIR = ("%s", "b")
        ONE = ["x"]
        TABLE = {"a": Path, "b": Path}
        FILLED = {}
        FILLED["a"] = 1
        A_SET = frozenset({"a", "b", "c", "d"})
        SHORT_SET = {"a", "b", "c", "d"}
        for name in ("FROM_A_LOOP",):
            globals()[name] = 7
        CACHE = Path.home() / "cache"
        CACHE_TEXT = str(CACHE)
        if os.environ["PYTHONHASHSEED"] == "1":
            DEPENDS = "one"
        else:
            DEPENDS = "other"
        """
    % ("x" * 58, "x" * 58, "x" * 58),
}


@pytest.fixture(scope="module")
def two_builds(tmp_path_factory):
    """The index row and the page of each constant, built on two computers that differ."""
    pytest.importorskip("numpydoc")
    pytest.importorskip("sphinx", minversion="8.2")  # what the page template needs
    builds = []
    for seed in "12":
        root = tmp_path_factory.mktemp(f"computer{seed}")
        (root / "words_of_test").mkdir()
        for name, text in _WORDS.items():
            (root / "words_of_test" / name).write_text(textwrap.dedent(text), encoding="utf-8")
        names = sorted(set(re.findall(r"(?m)^ +([A-Z]\w+) = ", "".join(_WORDS.values()))))
        names += ["COMPILED", "RENAMED", "FROM_A_LOOP"]
        rows = [f"{name}\n   .. autoshortsummary:: words_of_test.{name}\n" for name in names]
        (root / "index.rst").write_text("\n".join(["T\n=\n", *rows]), encoding="utf-8")
        entries = [f".. auto{'class' if name == 'Offset' else 'data'}:: words_of_test.{name}\n" for name in names]
        (root / "pages.rst").write_text("\n".join([":orphan:\n\nP\n=\n", *entries]), encoding="utf-8")
        (root / "conf.py").write_text(
            f"import sys\nsys.path[:0] = [{str(root)!r}, {str(DOCS)!r}]\n"
            "extensions = ['sphinx.ext.autodoc', 'numpydoc',\n"
            "    '_sphinx_ext.skplt_ext.autodoc_extension', '_sphinx_ext.sklearn_ext.autoshortsummary']\n"
            "numpydoc_show_class_members = False\n",
            encoding="utf-8",
        )
        home = {"HOME": str(root), "USERPROFILE": str(root), "PYTHONHASHSEED": seed}
        subprocess.run(
            [sys.executable, "-m", "sphinx", "-q", "-W", str(root), str(root / "out")],
            env={**os.environ, **home}, check=True,
        )  # fmt: skip
        index, pages = ((root / "out" / f"{name}.html").read_text(encoding="utf-8") for name in ("index", "pages"))
        row = r"<dt>%s</dt>\s*<dd>(.*?)</dd>"
        page = r'(?s)<dt [^>]*id="words_of_test\.%s">(.*?)</dt>\s*<dd>(.*?)</dd>\s*</dl>'
        builds.append(
            {
                name: (_text(re.search("(?s)" + row % name, index)[1]), *map(_text, re.search(page % name, pages).groups()))
                for name in names
            }
        )
    return builds


def _text(markup):
    return " ".join(html.unescape(re.sub(r"<[^>]*>", "", markup)).replace("\u00b6", "").split())


@pytest.fixture(scope="module")
def rows(two_builds):
    return {name: row for name, (row, _, _) in two_builds[0].items()}


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("Offset", "Zero-based offset."),
        ("Metadata", "Any metadata."),
        ("WITH_WORDS", "Its words, not its value."),
        ("RENAMED", "Said behind two imports."),
        ("SIZE", "The size of two."),  # the last import counts, though both are 10
        ("POLICY", "Three schemes."),
        ("OWN_WORDS", "The words of the instance."),
    ],
)
def test_a_constant_shows_its_own_words(rows, name, words):
    assert rows[name] == words


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("NUMBER", "Value: 0.5"),
        ("ROUND", "Value: -5"),  # its imports go in a circle
        ("SAME", "Value: 0.5"),
        ("FLAG", "Value: True"),
        ("PAIR", "Value: ('a', 1)"),
        ("TEXT_60", f"Value: '{'x' * 58}'"),
        ("TEXT_61", ""),
        ("NESTED", "1 entry"),
        ("LONG_PAIR", "2 entries"),
        ("ONE", "1 entry"),
        ("TABLE", "2 entries"),
        ("FILLED", ""),  # the source says 0
        ("CLASS_WORDS", ""),
        ("COMPILED", ""),
        ("FROM_A_LOOP", ""),
    ],
)
def test_without_words_only_a_short_value_is_shown(rows, name, words):
    assert rows[name] == words


def test_no_value_depends_on_the_computer(two_builds):
    for build in two_builds:
        assert [build[name][0] for name in ("CACHE", "CACHE_TEXT", "DEPENDS")] == ["", "", ""]
        for name in ("CACHE", "CACHE_TEXT"):
            assert build[name][1:] == (f"words_of_test.{name}", "")


def test_a_set_gives_the_same_page_in_two_builds(two_builds):
    first, second = two_builds
    assert first["A_SET"][0] == first["SHORT_SET"][0] == "4 entries"
    for name in ("A_SET", "SHORT_SET", "POLICY"):
        assert first[name] == second[name]
    assert first["SHORT_SET"][1] == "words_of_test.SHORT_SET = {'a', 'b', 'c', 'd'}"
    assert first["POLICY"][1:] == ("words_of_test.POLICY", "Three schemes.")


def test_the_page_of_a_constant_shows_its_words_too(two_builds):
    pages = {name: page for name, (_, *page) in two_builds[0].items()}
    if pytest.importorskip("sphinx").version_info >= (9,):  # before, autodoc asks nobody for a class
        assert pages["Offset"][1] == "Zero-based offset. More words follow. alias of int"
    assert pages["Metadata"][1] == "Any metadata. alias of dict[str, int]"
    assert pages["NUMBER"] == ["words_of_test.NUMBER = 0.5", ""]  # nothing of float, nor of numpydoc
    assert pages["OWN_WORDS"][1] == "The words of the instance."


def test_conf_connects_the_logic_and_the_extension():
    conf = (DOCS / "conf.py").read_text(encoding="utf-8")
    assert re.search(r"(?m)^register_api_jinja_globals\(jinja_env\)", conf)
    assert re.search(r'(?m)^    "_sphinx_ext.skplt_ext.autodoc_extension",', conf)
