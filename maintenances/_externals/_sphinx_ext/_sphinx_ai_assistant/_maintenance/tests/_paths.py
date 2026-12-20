# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Path authorities for the release-tooling tests in the maintenance plane.

The tests here check the HF Spaces proxy's release tooling, which lives
beside them in ``maintenances/.../_hf_spaces_proxy/``, against the runtime it
verifies in ``scikitplot/.../_hf_spaces_proxy/``. Every path comes from the
bootstrap (``gate.py``), the one file that knows how the two folders pair,
never from a test file's depth.

Notes
-----
**User notes.** These tests run only from a source checkout, which is the
only place the release tooling exists. ``conftest.py`` registers the package
``_hf_spaces_proxy`` before any test module is imported, so a test imports a
gate as ``from _hf_spaces_proxy.security import verify_release_evidence``.

**Developer notes.** The names mirror ``scikitplot/.../tests/_paths.py`` where
the meaning is the same (``RUNTIME_ROOT``, ``STACK_ROOT``, ``REPOSITORY_ROOT``,
``RELEASE_BOOTSTRAP``, :func:`proxy_guide`), so a test moved between the two
trees changes only the names that point at the tooling: ``TOOLING_ROOT`` is
the maintenance folder of ``security/``, ``ci/`` and the guides.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path, PurePosixPath, PureWindowsPath

__all__ = [
    "MAINTENANCE_ROOT",
    "RELEASE_BOOTSTRAP",
    "REPOSITORY_ROOT",
    "RUNTIME_ROOT",
    "STACK_ROOT",
    "TESTS_ROOT",
    "TOOLING_ROOT",
    "bootstrap",
    "proxy_guide",
]

#: This test tree: ``maintenances/.../_sphinx_ai_assistant/_maintenance/tests``.
TESTS_ROOT = Path(__file__).resolve().parent
#: The area's maintenance folder: ``maintenances/.../_sphinx_ai_assistant``.
MAINTENANCE_ROOT = TESTS_ROOT.parent.parent
#: The release tooling: ``security/``, ``ci/``, guides, ``gate.py``.
TOOLING_ROOT = MAINTENANCE_ROOT / "_hf_spaces_proxy"
#: The bootstrap that joins the tooling and the runtime into one package.
RELEASE_BOOTSTRAP = TOOLING_ROOT / "gate.py"


def bootstrap():
    """
    Return the bootstrap module, loaded once from :data:`RELEASE_BOOTSTRAP`.

    Returns
    -------
    module
        ``gate.py`` as the module ``_hf_spaces_proxy_bootstrap``.
    """
    import sys

    name = "_hf_spaces_proxy_bootstrap"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, RELEASE_BOOTSTRAP)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


#: The runtime proxy folder the tooling checks, as the bootstrap pairs it.
_PROXY = bootstrap().runtime_folder(TOOLING_ROOT)
#: The extension the runtime proxy belongs to: ``scikitplot/.../_sphinx_ai_assistant``.
RUNTIME_ROOT = _PROXY.parent
#: The Sphinx extension stack around it: ``scikitplot/_externals/_sphinx_ext``.
STACK_ROOT = RUNTIME_ROOT.parent
#: The source checkout: the folder that holds ``scikitplot/`` and ``maintenances/``.
REPOSITORY_ROOT = next(p for p in TOOLING_ROOT.parents if p.name == "maintenances").parent


def _inside_part(part: str) -> bool:
    if not isinstance(part, str) or not part:
        return False
    for flavour in (PurePosixPath, PureWindowsPath):
        pure = flavour(part)
        if pure.anchor or ".." in pure.parts:
            return False
    return True


def proxy_guide(*parts: str) -> Path:
    """
    Return a file of the release tooling, usually a maintainer guide.

    Parameters
    ----------
    *parts : str
        The path below :data:`TOOLING_ROOT`, for example
        ``("security", "RELEASE_EVIDENCE_GUIDE.md")``.

    Returns
    -------
    pathlib.Path
        ``TOOLING_ROOT / parts...``.

    Raises
    ------
    ValueError
        If no part is given, or a part is absolute or climbs with ``..``.
    """
    if not parts or not all(_inside_part(part) for part in parts):
        raise ValueError(f"proxy_guide takes relative parts inside the folder, not {parts!r}")
    return TOOLING_ROOT.joinpath(*parts)
