"""
The release-gate guides live in the maintenance plane, indexed in one table.

The gates (``_hf_spaces_proxy/security/``, ``ci/``) ship with the library
for now; their guides and the bootstrap that starts them do not. ``maintenances/.../_hf_spaces_proxy/security/README.md``
maps every module ``gate.py --list`` prints to its guide. These tests keep the
table, the folder and the gate list in step, so a new gate or guide cannot be
added without its row and a moved guide cannot leave a dead link.
"""

from __future__ import annotations

import re

import subprocess
import sys

from .. import _paths
from .._paths import RUNTIME_ROOT, proxy_guide

PROXY = RUNTIME_ROOT / "_hf_spaces_proxy"
#: ``| `security.x` | [`GUIDE.md`](GUIDE.md) | ... |``
_ROW = re.compile(r"^\| `((?:security|ci)\.[a-z][a-z0-9_]*)` \| \[`[^`]+`\]\(([^)\s]+)\) \|", re.M)
_LINK = re.compile(r"\]\(([^)\s#]+)\)")


def _runnable() -> list[str]:
    """The gates the bootstrap can start, as ``gate.py --list`` prints them."""
    done = subprocess.run(
        [sys.executable, "-I", str(_paths.RELEASE_BOOTSTRAP), "--list"],
        capture_output=True, encoding="utf-8", timeout=60, check=True,
    )  # fmt: skip
    return done.stdout.split()


def _index() -> str:
    """Return the index's tables: the history below them does not index a guide."""
    text = proxy_guide("security", "README.md").read_text(encoding="utf-8")
    head, sep, _ = text.partition("\n## History\n")
    assert sep, "the index lost its History section boundary"
    return head


def test_every_gate_module_has_exactly_one_row() -> None:
    rows = [module for module, _ in _ROW.findall(_index())]
    assert len(rows) == len(set(rows)), "a module is listed twice"
    assert sorted(rows) == sorted(_runnable())


def test_every_link_in_the_index_resolves() -> None:
    folder = proxy_guide("security")
    targets = set(_LINK.findall(_index()))
    assert targets
    missing = sorted(t for t in targets if not (folder / t).resolve().is_file())
    assert missing == []


def test_every_guide_in_the_folder_is_indexed() -> None:
    folder = proxy_guide("security")
    linked = {
        (folder / t).resolve() for t in _LINK.findall(_index())
    }
    guides = {p.resolve() for p in folder.glob("*.md") if p.name != "README.md"}
    assert guides, "the guides are missing from the maintenance plane"
    assert sorted(p.name for p in guides - linked) == []


def test_the_area_index_points_at_both_folders() -> None:
    text = proxy_guide("README.md").read_text(encoding="utf-8")
    for rel in ("security/README.md", "ci/README.md"):
        assert rel in text
        assert proxy_guide(*rel.split("/")).is_file()


def test_no_guide_ships_with_the_gates() -> None:
    """The library keeps the gates and their data, never their guides."""
    shipped = sorted(
        p.relative_to(PROXY).as_posix()
        for folder in ("security", "ci")
        for p in (PROXY / folder).rglob("*.md")
    )
    assert shipped == []
