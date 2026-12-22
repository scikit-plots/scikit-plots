# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The pages rendered from ``docs/source/apis``: every row of the index leads somewhere."""

from __future__ import annotations

import re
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


def test_conf_connects_the_logic_and_the_extension():
    conf = (DOCS / "conf.py").read_text(encoding="utf-8")
    assert re.search(r"(?m)^register_api_jinja_globals\(jinja_env\)", conf)
    assert re.search(r'(?m)^    "_sphinx_ext.skplt_ext.autodoc_extension",', conf)
