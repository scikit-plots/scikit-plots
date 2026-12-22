"""
A Space names only documents the Space owner actually has.

Each HF Space folder (``_hf_spaces_proxy``, ``_hf_spaces_model``) is uploaded
to its own Space repository. A ``.md`` file named by its code (an error a
Space owner reads in the logs) or linked from its documents must be in that
folder, or the owner is sent to a file that does not exist there.
"""

from __future__ import annotations

import re

import pytest

from .._paths import RUNTIME_ROOT
from ..._hf_spaces_proxy._space._utils._shared_logic import _validate_env

SPACES = ("_hf_spaces_proxy", "_hf_spaces_model")
#: A document named in code, with its folder when it has one (``_dataset/storage.md``).
_NAMED = re.compile(r"\b([A-Za-z0-9_][A-Za-z0-9_./-]*\.md)\b")
#: A web address may end in ``.md`` too; it is not a file of the folder.
_ADDRESS = re.compile(r"https?://\S+")
_LINK = re.compile(r"\]\(([^)\s#]+\.md)(?:#[^)\s]*)?\)")


def _code(space: str) -> list:
    folder = RUNTIME_ROOT / space
    if space == "_hf_spaces_proxy":
        return [folder / "app.py", *sorted((folder / "_dataset").rglob("*.py")),
                *sorted((folder / "_space").rglob("*.py"))]  # fmt: skip
    return sorted(folder.glob("*.py"))


def _named(text: str) -> set:
    return set(_NAMED.findall(_ADDRESS.sub(" ", text)))


def test_an_address_on_the_web_is_not_a_document_of_the_folder() -> None:
    text = "see README.md, _dataset/storage.md\n.. [1] https://example.com/docs/overview.md\n"
    assert _named(text) == {"README.md", "_dataset/storage.md"}


@pytest.mark.parametrize("space", SPACES)
def test_code_names_only_documents_the_space_ships(space: str) -> None:
    folder = RUNTIME_ROOT / space
    missing = sorted(
        f"{path.relative_to(folder).as_posix()}: {name}"
        for path in _code(space)
        for name in _named(path.read_text(encoding="utf-8"))
        if not (folder / name).is_file()
    )
    assert missing == []


@pytest.mark.parametrize("space", SPACES)
def test_document_links_resolve_inside_the_space(space: str) -> None:
    folder = RUNTIME_ROOT / space
    broken = sorted(
        f"{doc.name}: {target}"
        for doc in folder.rglob("*.md")
        for target in _LINK.findall(doc.read_text(encoding="utf-8"))
        if "://" not in target
        and not (doc.parent / target).resolve().is_file()
    )
    assert broken == []


SERVER = RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "_server.py"


def _heading_key(text: str) -> str:
    return re.sub(r"[\s\u2014\u2013-]+", " ", text).strip().lower()


def test_the_setup_error_matches_the_readme_paths() -> None:
    """The error's path numbers and section are the README's, not another doc's."""
    with pytest.raises(RuntimeError) as caught:
        _validate_env("", "", "")
    message = str(caught.value)
    readme = (RUNTIME_ROOT / "_hf_spaces_proxy" / "README.md").read_text(encoding="utf-8")
    headings = {_heading_key(h) for h in re.findall(r"^#{2,4} (.+)$", readme, re.M)}
    section = re.search(r"See README\.md, '([^']+)'", message)
    assert section and _heading_key(section.group(1)) in headings
    # README's tree: Path 1 BACKEND_URL, Path 2 the model Space, Path 3 HF_TOKEN.
    blocks = dict(re.findall(r"^  (Path [123]) .*?\n((?:    .*\n)+)", message, re.M))
    assert sorted(blocks) == ["Path 1", "Path 2", "Path 3"]
    assert "BACKEND_URL" in blocks["Path 1"] and "Secret   BACKEND_AUTH_TOKEN" in blocks["Path 1"]
    assert "HF_SPACES_MODEL_URL" in blocks["Path 2"]
    assert "Secret   HF_TOKEN" in blocks["Path 3"]
    # The README's diagram numbers the same endpoints the same way.
    for number, endpoint in enumerate(("backend", "model-space", "huggingface"), 1):
        assert re.search(rf"^#   {endpoint} +\(Path {number}\)", SERVER.read_text(encoding="utf-8"), re.M)
    assert re.search(r"\(Path 3\) +\(Path 2, optional\) +\(Path 1, if set\)", readme)
