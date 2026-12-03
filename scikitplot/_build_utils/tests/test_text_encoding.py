# scikitplot/_build_utils/tests/test_text_encoding.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Build helpers read and write UTF-8 whatever the locale.

Each test runs the helper in a subprocess under an ASCII locale with Python's
UTF-8 fallbacks off (``LC_ALL=C``, ``PYTHONUTF8=0``,
``PYTHONCOERCECLOCALE=0``), the mismatch a Windows code page or a minimal
container gives, and uses non-ASCII text. Without an explicit encoding the
helpers raise ``UnicodeDecodeError`` or ``UnicodeEncodeError`` there.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # scikitplot/_build_utils
TEXT = "/* caf\u00e9 \u2014 r\u00e9sum\u00e9 */\n"


def _run_ascii(*argv: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    return subprocess.run(  # noqa: S603 - this interpreter, fixed arguments
        [sys.executable, *argv],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _load(name: str) -> str:
    """Python source that loads a build helper by path, as the build does."""
    return (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location({name!r}, {str(HERE / (name + '.py'))!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
    )


def test_conv_template_reads_and_writes_utf8(tmp_path):
    source = tmp_path / "demo.c.src"
    source.write_text(TEXT + "int x;\n", encoding="utf-8")
    done = _run_ascii(str(HERE / "conv_template.py"), str(source))
    assert done.returncode == 0, done.stderr
    assert TEXT in (tmp_path / "demo.c").read_text(encoding="utf-8")


def test_process_src_template_writes_utf8(tmp_path):
    source, target = tmp_path / "demo.c.src", tmp_path / "demo.c"
    source.write_text(TEXT, encoding="utf-8")
    code = (
        _load("process_src_template")
        + "mod.process_and_write_file(sys.argv[1], sys.argv[2])\n"
    )
    done = _run_ascii("-c", code, str(source), str(target))
    assert done.returncode == 0, done.stderr
    assert TEXT in target.read_text(encoding="utf-8")


def test_silenced_output_may_be_non_ascii():
    code = _load("gitversion") + (
        "def noisy():\n"
        "    print('caf\\u00e9')\n"
        "    return 7\n"
        "assert mod.run_with_debug(noisy, debug=False) == 7\n"
        "assert mod.debug_wrapper(noisy)(debug=False) == 7\n"
    )
    done = _run_ascii("-c", code)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""
