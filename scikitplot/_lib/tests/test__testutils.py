import os
import subprocess
import sys

import pytest

from .._testutils import _get_mem_available, _parse_size, _write_interpreter_native_file


def test__parse_size():
    expected = {
        "12": 12e6,
        "12 b": 12,
        "12k": 12e3,
        "  12  M  ": 12e6,
        "  12  G  ": 12e9,
        " 12Tb ": 12e12,
        "12  Mib ": 12 * 1024.0**2,
        "12Tib": 12 * 1024.0**4,
    }

    for inp, outp in sorted(expected.items()):
        if outp is None:
            with pytest.raises(ValueError):
                _parse_size(inp)
        else:
            assert _parse_size(inp) == outp


def test__mem_available():
    # May return None on non-Linux platforms
    available = _get_mem_available()
    if sys.platform.startswith("linux"):
        assert available >= 0
    else:
        assert available is None or available >= 0


def test_native_file_holds_the_interpreter_path_bytes(tmp_path):
    executable = "/opt/caf\u00e9/bin/python"
    _write_interpreter_native_file(tmp_path / "n.ini", executable)
    expected = b"[binaries]\npython = '" + os.fsencode(executable) + b"'"
    assert (tmp_path / "n.ini").read_bytes() == expected


def test_native_file_is_utf8_whatever_the_locale(tmp_path):
    # Meson reads machine files as UTF-8; an interpreter path with non-ASCII
    # characters must be written so under an ASCII locale too. There the path
    # reaches Python as surrogate escapes (as sys.executable would), which no
    # text encoding can write; its original bytes must be written.
    target = tmp_path / "native.ini"
    executable = "/opt/caf\u00e9/bin/python"
    code = (
        "import sys\n"
        "from scikitplot._lib._testutils import _write_interpreter_native_file\n"
        "print(_write_interpreter_native_file(sys.argv[1], sys.argv[2]) == sys.argv[1])\n"
    )
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    done = subprocess.run(  # noqa: S603 - this interpreter, fixed arguments
        [sys.executable, "-c", code, str(target), executable],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "True"
    assert target.read_bytes() == f"[binaries]\npython = '{executable}'".encode("utf-8")
