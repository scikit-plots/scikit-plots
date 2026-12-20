"""
Tests for ``install_meson_features._needs_update``: content, not timestamps.
"""

from __future__ import annotations

import os

from ..install_meson_features import _needs_update


def _package(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


FILES = {"__init__.py": "", "module.py": "A = 1\n", "feature.py": "B = 2\n"}


def test_an_absent_destination_needs_an_update(tmp_path):
    assert _needs_update(str(_package(tmp_path / "src", FILES)), str(tmp_path / "dst"))


def test_an_identical_destination_is_up_to_date(tmp_path):
    src = _package(tmp_path / "src", FILES)
    dst = _package(tmp_path / "dst", FILES)
    assert not _needs_update(str(src), str(dst))


def test_a_newer_destination_with_other_content_needs_an_update(tmp_path):
    src = _package(tmp_path / "src", FILES)
    dst = _package(tmp_path / "dst", {**FILES, "module.py": "A = 'edited'\n"})
    old = os.stat(src / "module.py").st_mtime - 100
    os.utime(src / "module.py", (old, old))  # the source is older
    assert _needs_update(str(src), str(dst))


def test_a_destination_only_file_needs_an_update(tmp_path):
    src = _package(tmp_path / "src", FILES)
    dst = _package(tmp_path / "dst", {**FILES, "removed_from_source.py": "C = 3\n"})
    assert _needs_update(str(src), str(dst))


def test_a_missing_destination_file_needs_an_update(tmp_path):
    src = _package(tmp_path / "src", FILES)
    dst = _package(
        tmp_path / "dst", {k: v for k, v in FILES.items() if k != "feature.py"}
    )
    assert _needs_update(str(src), str(dst))


def test_bytecode_on_either_side_is_ignored(tmp_path):
    src = _package(
        tmp_path / "src", {**FILES, "__pycache__/module.cpython-313.pyc": "x"}
    )
    dst = _package(
        tmp_path / "dst",
        {**FILES, "__pycache__/feature.cpython-312.pyc": "y", "stray.pyc": "z"},
    )
    assert not _needs_update(str(src), str(dst))


def test_nested_files_are_compared(tmp_path):
    src = _package(tmp_path / "src", {**FILES, "sub/x.py": "1\n"})
    dst = _package(tmp_path / "dst", {**FILES, "sub/x.py": "2\n"})
    assert _needs_update(str(src), str(dst))


# ---------------------------------------------------------------------------
# What the module needs from Meson (Meson 1.13 replaced four decorators)
# ---------------------------------------------------------------------------

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from .. import install_meson_features as imf  # noqa: E402

_SOURCE = (
    "from __future__ import annotations\n"
    "import os\n"
    "from typing import TYPE_CHECKING\n"
    "from ... import mlog\n"
    "from ...interpreterbase.decorators import (KwargInfo, noKwargs)\n"
    "from ...absent import Gone\n"
    "from .. import ModuleInfo\n"
    "from . import feature\n"
    "if TYPE_CHECKING:\n"
    "    from ...typing_only import Hint\n"
)
_CHOICE = (
    "try:\n"
    "    from ...interpreterbase.decorators import noKwargs\n"
    "except ImportError:\n"
    "    from ...interpreterbase.decorators import TypedArgs\n"
)
_NO_CHOICE = (
    "try:\n"
    "    from ...interpreterbase.decorators import noKwargs\n"
    "except ImportError:\n"
    "    from ...interpreterbase.decorators import Missing\n"
)
_OTHER_HANDLER = (
    "try:\n"
    "    from ...interpreterbase.decorators import Missing\n"
    "except ValueError:\n"
    "    pass\n"
)


def _fake_meson(root):
    """``fakemeson``: ``mlog`` is a submodule; decorators have KwargInfo and TypedArgs only."""
    _package(
        root / "fakemeson",
        {
            "__init__.py": "",
            "mlog.py": "",
            "modules/__init__.py": "ModuleInfo = object\n",
            "interpreterbase/__init__.py": "",
            "interpreterbase/decorators.py": "KwargInfo = TypedArgs = object\n",
        },
    )


@pytest.fixture
def fake(tmp_path, monkeypatch):
    _fake_meson(tmp_path / "site")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setattr(imf, "_INSTALLED_AS", "fakemeson.modules.features")
    yield tmp_path
    for name in [
        m for m in sys.modules if m == "fakemeson" or m.startswith("fakemeson.")
    ]:
        del sys.modules[name]


def test_requirements_are_plain_imports_then_import_error_choices(tmp_path):
    src = _package(
        tmp_path / "src",
        {
            "a.py": _SOURCE,
            "b.py": _CHOICE,
            "c.py": _OTHER_HANDLER,
            "x.txt": "from ... import y\n",
        },
    )
    assert imf._meson_requirements(str(src)) == [
        [
            {
                "mesonbuild": ["mlog"],
                "mesonbuild.absent": ["Gone"],
                "mesonbuild.interpreterbase.decorators": ["KwargInfo", "noKwargs"],
                "mesonbuild.modules": ["ModuleInfo"],
            }
        ],
        [
            {"mesonbuild.interpreterbase.decorators": ["noKwargs"]},
            {"mesonbuild.interpreterbase.decorators": ["TypedArgs"]},
        ],
    ]


def test_plain_imports_report_names_and_modules_and_submodules_count(fake):
    src = _package(fake / "src", {"a.py": _SOURCE})
    assert imf._missing_meson_api(str(src)) == [
        [
            [
                ("fakemeson.absent", "*"),
                ("fakemeson.interpreterbase.decorators", "noKwargs"),
            ]
        ]
    ]


def test_a_choice_is_met_by_any_one_branch(fake):
    src = _package(fake / "src", {"b.py": _CHOICE})
    assert imf._missing_meson_api(str(src)) == []


def test_a_choice_with_no_branch_met_reports_every_branch(fake):
    src = _package(fake / "src", {"b.py": _NO_CHOICE})
    unmet = imf._missing_meson_api(str(src))
    D = "fakemeson.interpreterbase.decorators"
    assert unmet == [[[(D, "noKwargs")], [(D, "Missing")]]]
    assert imf._describe(unmet) == f"one of: ({D}.noKwargs) | ({D}.Missing)"


def test_an_import_beyond_the_package_is_missing_not_imported(fake, monkeypatch):
    src = _package(fake / "src", {"a.py": "from ..... import os\n"})
    seen = []
    real = imf.importlib.import_module
    monkeypatch.setattr(
        imf.importlib, "import_module", lambda n: seen.append(n) or real(n)
    )
    unmet = imf._missing_meson_api(str(src))
    assert unmet == [[[("<5 dots beyond fakemeson.modules.features>", "*")]]]
    assert "os" not in seen and not any(n.startswith("os") for n in seen)


def test_main_stops_before_copying_and_says_what_to_do(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mesonbuild.modules")
    src = _package(tmp_path / "src", FILES)
    monkeypatch.setattr(
        imf, "_missing_meson_api", lambda _src: [[[("mesonbuild.x", "noKwargs")]]]
    )
    monkeypatch.setattr(
        imf, "_needs_update", lambda *a: pytest.fail("checked after the API check")
    )
    monkeypatch.setattr(sys, "argv", ["install_meson_features.py", str(src)])
    with pytest.raises(SystemExit) as exc:
        imf.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "mesonbuild.x.noKwargs" in err
    assert "pip install 'meson>=1.10,<" in err


def test_the_vendored_module_imports_on_the_installed_meson():
    pytest.importorskip("mesonbuild.interpreterbase.decorators")
    assert (
        imf._missing_meson_api(str(Path(imf.__file__).parent / "_meson_features")) == []
    )


def test_the_vendored_module_chooses_its_argument_decorators():
    requirements = imf._meson_requirements(
        str(Path(imf.__file__).parent / "_meson_features")
    )
    D = "mesonbuild.interpreterbase.decorators"
    old = {"noKwargs", "noPosargs", "typed_kwargs", "typed_pos_args"}
    assert not old & set(
        requirements[0][0].get(D, [])
    )  # never imported unconditionally
    assert [
        {D: sorted(old)},
        {D: ["OptArgInfo", "PosArgInfo", "TypedArgs", "VarArgInfo"]},
    ] in requirements[1:]
