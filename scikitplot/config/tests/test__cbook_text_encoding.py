# scikitplot/config/tests/test__cbook_text_encoding.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""get_sample_data opens text sample files as UTF-8 whatever the locale."""

from __future__ import annotations

import os
import subprocess
import sys


def test_text_sample_files_open_as_utf8_under_an_ascii_locale():
    code = (
        "import codecs\n"
        "from scikitplot.config._cbook import get_sample_data\n"
        "with get_sample_data('msft.csv') as f:\n"
        "    assert f.read(4)\n"
        "    print(codecs.lookup(f.encoding).name)\n"
    )
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    done = subprocess.run(  # noqa: S603 - this interpreter, fixed arguments
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "utf-8"
