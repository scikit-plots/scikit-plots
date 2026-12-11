# .github/scripts/pipfile_from_reqs.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
Write the Pipfile of one Python version from flat requirements, without installing.

The Pipenv counterpart of ``uv_project_from_reqs.py``: ``pipenv lock`` then
resolves the Pipfile, and only the runtime set needs installing to check it
(``pipenv sync``), as ``uv sync --no-dev`` does for the uv store.

WHY NOT ``pipenv install -r``
-----------------------------
``pipenv install -r requirements.txt`` imports the requirements into the
Pipfile *and installs them*. For the development set (about 260 packages)
that builds every package without a wheel for the interpreter: on a new
Python (3.15 while in beta) ``catboost`` and ``h5py`` have none and their
source builds fail, so the lock was never written although it resolves.
Installing is also not what the store publishes: the lock is. Older Pipenv
(2024.x, the newest on Python 3.8) also wrote the lock before importing
``-r``, which left ``[dev-packages]`` out of it.

Format
------
The text is what ``pipenv install -r`` writes, byte for byte (checked
against the committed ``docker/env_pipenv/py310`` ... ``py314``), so
committed Pipfiles do not change when only the method does:

* ``name = "SPEC"``, the specifiers as ``packaging`` prints them (``"*"``
  when there are none), in requirement order;
* then, in requirement order, inline tables for requirements with extras, a
  marker or a ``git+https`` source: keys ``extras``, ``version``,
  ``markers``, or ``ref``, ``git``, ``subdirectory``, ``markers``;
* a development requirement that repeats a runtime one is written in both
  sections; within one section a repeated name is merged by meaning
  (:func:`_merge`) and stands at its last occurrence;
* names are lower case with ``_`` as ``-``, as Pipenv writes them.

Usage
-----
::

    python flatten_reqs.py requirements/default.txt requirements/all.txt \
        /tmp/flat/runtime.txt /tmp/flat/dev.txt 3.11
    python pipfile_from_reqs.py /tmp/flat/runtime.txt /tmp/flat/dev.txt \
        docker/env_pipenv/py311 3.11
    PIPENV_PIPFILE=docker/env_pipenv/py311/Pipfile pipenv lock
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

__all__ = ["main", "render_pipfile", "section"]

_VERSION = re.compile(r"^3\.(\d{1,2})$")
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _requirement(line: str):
    """Parse one requirement line with ``packaging`` (pip's vendored copy as a fallback)."""
    try:
        from packaging.requirements import Requirement  # noqa: PLC0415
    except ImportError:  # pragma: no cover - CI installs packaging
        from pip._vendor.packaging.requirements import Requirement  # type: ignore[no-redef]  # noqa: PLC0415, TID251
    return Requirement(line)


def _pipenv_name(name: str) -> str:
    """Return the name as Pipenv writes it: lower case, ``_`` as ``-``."""
    return name.lower().replace("_", "-")


def _key(name: str) -> str:
    """Return a TOML key: bare when it can be, quoted otherwise."""
    return name if _BARE_KEY.match(name) else json.dumps(name)


def _vcs_fields(url: str) -> list[str]:
    """
    Pipfile fields for a ``git+https`` direct reference, as Pipenv writes them.

    ``git+https://host/repo.git@REF#subdirectory=DIR`` becomes
    ``ref = "REF", git = "https://host/repo.git", subdirectory = "DIR"``.

    Raises
    ------
    ValueError
        For any other scheme (a local path or an archive URL).
    """
    if not url.startswith("git+https://"):
        raise ValueError(
            f"direct reference {url!r}: only git+https URLs have a Pipfile form here"
        )
    location, _, fragment = url[len("git+") :].partition("#")
    scheme, _, rest = location.partition("://")
    path, at, ref = (
        rest.rpartition("@") if "@" in rest.split("/", 1)[-1] else (rest, "", "")
    )
    fields = [f"ref = {json.dumps(ref)}"] if at else []
    fields.append(f"git = {json.dumps(scheme + '://' + path)}")
    params = dict(p.partition("=")[::2] for p in fragment.split("&") if p)
    if params.get("subdirectory"):
        fields.append(f"subdirectory = {json.dumps(params['subdirectory'])}")
    return fields


def _value(req) -> str:
    """Return the Pipfile value of one requirement."""
    fields = []
    if req.url:
        fields += _vcs_fields(req.url)
    else:
        version = str(req.specifier) or "*"
        if req.extras:
            fields.append(f"extras = {json.dumps(sorted(req.extras))}")
        if req.extras or req.marker:
            fields.append(f"version = {json.dumps(version)}")
    if req.marker:
        fields.append(f"markers = {json.dumps(str(req.marker))}")
    return (
        "{" + ", ".join(fields) + "}"
        if fields
        else json.dumps(str(req.specifier) or "*")
    )


def _merge(first, second, number: int):
    """
    Combine two requirements of one name into the one both lists ask for.

    * Same marker (or none), same extras and source: the specifiers are
      intersected (``pydantic`` and ``pydantic>=2,<3`` give ``>=2,<3``).
    * Same specifiers, extras and source, one unmarked: unmarked (needed
      everywhere if one list needs it everywhere: ``tomli-w`` and
      ``tomli-w; python_version < "3.11"`` give ``tomli-w``).
    * Anything else: ``ValueError``, naming the line; no guess.
    """
    same_extras = first.extras == second.extras and first.url == second.url
    marker_a = str(first.marker) if first.marker else None
    marker_b = str(second.marker) if second.marker else None
    if same_extras and marker_a == marker_b:
        merged = _requirement(str(second))
        merged.specifier = first.specifier & second.specifier
        return merged
    if (
        same_extras
        and str(first.specifier) == str(second.specifier)
        and None in (marker_a, marker_b)
    ):
        return first if marker_a is None else second
    raise ValueError(
        f"line {number}: {second.name} is required twice in ways that do not "
        f"combine ({first} and {second}); make the requirement files agree"
    )


def section(lines: list[str]) -> list[str]:
    """
    Return the Pipfile entries for requirement lines, in order.

    Parameters
    ----------
    lines : list of str
        Requirement lines (no pip options; comments and blanks allowed).

    Returns
    -------
    list of str
        One ``name = ...`` line per distinct requirement.

    Raises
    ------
    ValueError
        On a pip option, a direct reference other than ``git+https``, or one
        name required twice in ways :func:`_merge` cannot combine.
    """
    merged: dict[str, object] = {}  # canonical name -> Requirement (merged)
    for number, raw in enumerate(lines, 1):
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-"):
            raise ValueError(
                f"line {number}: pip option {line!r}; flatten the requirements first"
            )
        req = _requirement(line)
        name = re.sub(r"[-_.]+", "-", req.name).lower()
        previous = merged.pop(name, None)
        if previous is not None:
            req = _merge(previous, req, number)
        merged[name] = (
            req  # re-inserted: a repeated name stands where it was last required
        )
    entries = [(_pipenv_name(req.name), _value(req)) for req in merged.values()]
    # Pipenv writes plain entries first and inline tables after them, each
    # group in requirement order.
    plain = [f"{_key(n)} = {v}" for n, v in entries if not v.startswith("{")]
    tables = [f"{_key(n)} = {v}" for n, v in entries if v.startswith("{")]
    return plain + tables


def render_pipfile(py_version: str, runtime: list[str], dev: list[str]) -> str:
    """
    Return the Pipfile text for one Python version.

    Parameters
    ----------
    py_version : str
        ``"3.X"``.
    runtime, dev : list of str
        Requirement lines for ``[packages]`` and ``[dev-packages]``.

    Returns
    -------
    str
        The same text for the same inputs.

    Raises
    ------
    ValueError
        If ``py_version`` is not ``3.X``, or from :func:`section`.
    """
    if not _VERSION.match(py_version):
        raise ValueError(f"py_version must look like '3.11', got {py_version!r}")
    return (
        "[[source]]\n"
        'url = "https://pypi.org/simple"\n'
        "verify_ssl = true\n"
        'name = "pypi"\n'
        "\n"
        "[requires]\n"
        f'python_version = "{py_version}"\n'
        "\n"
        "[packages]\n" + "".join(f"{e}\n" for e in section(runtime)) + "\n"
        "[dev-packages]\n" + "".join(f"{e}\n" for e in section(dev))
    )


def main(argv: list[str] | None = None) -> int:
    """
    Command line: ``RUNTIME DEV OUT_DIR PY_VERSION``.

    Writes ``OUT_DIR/Pipfile``; returns 0, 1 on invalid requirements, or 2
    for wrong arguments.
    """
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 4:  # noqa: PLR2004
        sys.stderr.write(__doc__.split("Usage")[1])
        return 2
    runtime_file, dev_file, out_dir, py_version = args
    try:
        text = render_pipfile(
            py_version,
            Path(runtime_file).read_text(encoding="utf-8").splitlines(),
            Path(dev_file).read_text(encoding="utf-8").splitlines(),
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"pipfile_from_reqs.py: error: {exc}\n")
        return 1
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "Pipfile").write_text(text, encoding="utf-8")
    sys.stdout.write(f"wrote {out / 'Pipfile'} for Python {py_version}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
