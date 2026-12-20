"""
Paths AI Learn reads from canonical JSON or writes as generated RST.

Notes
-----
These tests need no documentation site. Every refused value below is safe
on POSIX but leaves the folder on Windows (``"/x"`` goes to the drive root,
``"C:x"`` to another drive), so it is refused on every platform: a content
tree one contributor's machine accepts is accepted by every machine.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from .._materialize import _safe_docname, _safe_target
from .._schema import LearnValidationError, is_contained_relative_path

#: Paths that leave a folder on POSIX, on Windows, or on both.
ESCAPING_PATHS = (
    "/x", "\\x", "C:x", "C:\\x", "c:/x", "//server/share/x", "\\\\server\\share\\x",
    "..", "a/../../x", "a\\..\\..\\x",
)
#: Paths that stay inside a folder under both rules.
CONTAINED_PATHS = ("x", "a/b.json", "a\\b", "a..b", ".hidden", "a/./b")


@pytest.mark.parametrize("value", ESCAPING_PATHS)
def test_a_path_that_leaves_the_folder_under_either_rule_is_refused(value):
    assert is_contained_relative_path(value) is False


@pytest.mark.parametrize("value", CONTAINED_PATHS)
def test_a_path_that_stays_inside_under_both_rules_is_accepted(value):
    assert is_contained_relative_path(value) is True


@pytest.mark.parametrize("value", [None, 7, b"x", "", "a\x00b"])
def test_a_non_string_empty_or_nul_path_is_refused(value):
    assert is_contained_relative_path(value) is False


@pytest.mark.parametrize("value", ESCAPING_PATHS)
def test_a_docname_that_leaves_the_folder_is_refused(value):
    with pytest.raises(LearnValidationError, match="unsafe docname"):
        _safe_docname(value, "index.json.children")


@pytest.mark.parametrize(
    "rel", ["C:x.rst", "c:/x.rst", "//server/share/x.rst", "a/../../x.rst"]
)
def test_a_generated_rst_path_that_leaves_the_root_is_refused(tmp_path, rel):
    with pytest.raises(LearnValidationError, match="unsafe materialized RST path"):
        _safe_target(tmp_path, Path(rel))


def test_a_generated_rst_path_inside_the_root_is_accepted(tmp_path):
    assert _safe_target(tmp_path, Path("topics/a.rst")) == tmp_path / "topics" / "a.rst"
