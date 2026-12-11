# .github/scripts/tests/test_floors_from_uv_lock.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for floors_from_uv_lock.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import floors_from_uv_lock as mod  # noqa: E402

LOCK = """version = 1

[[package]]
name = "env"
source = { virtual = "." }

[[package]]
name = "NumPy"
version = "2.0.2"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "numpy"
version = "1.24.4"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "sphinx_gallery"
version = "0.19.0"

[package.metadata]
requires-dist = [{ name = "x", version = "9" }]
"""


class TestLockVersions(unittest.TestCase):
    EXPECTED = {"numpy": "1.24.4", "sphinx-gallery": "0.19.0"}

    def test_lowest_version_and_canonical_names(self):
        self.assertEqual(mod.lock_versions(LOCK), self.EXPECTED)

    def test_fallback_reader_matches(self):
        real_import = __import__

        def no_tomllib(name, *args, **kwargs):
            if name == "tomllib":
                raise ModuleNotFoundError(name)
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=no_tomllib):
            self.assertEqual(mod.lock_versions(LOCK), self.EXPECTED)

    def test_version_key_is_numeric(self):
        self.assertLess(mod._version_key("1.9.0"), mod._version_key("1.10.0"))


class TestAddFloor(unittest.TestCase):
    V = {"numpy": "1.24.4", "sphinx-gallery": "0.19.0", "pillow": "10.4.0"}

    def test_cases(self):
        cases = {
            "sphinx-gallery": "sphinx-gallery>=0.19.0",
            "Sphinx_Gallery": "Sphinx_Gallery>=0.19.0",
            "numpy>=1.20,!=1.24.0;python_version<'3.9'": "numpy>=1.20,!=1.24.0,>=1.24.4;python_version<'3.9'",
            "pillow[xmp] >=6.2.0": "pillow[xmp]>=6.2.0,>=10.4.0",
            "numpy==1.24.4": "numpy==1.24.4",
            "numpy @ https://example.invalid/n.whl": "numpy @ https://example.invalid/n.whl",
            "pywinpty>=2; sys_platform == 'win32'": "pywinpty>=2; sys_platform == 'win32'",
        }
        for line, want in cases.items():
            with self.subTest(line=line):
                self.assertEqual(mod.add_floor(line, self.V), want)

    def test_idempotent(self):
        once = mod.add_floor("numpy>=1.20", self.V)
        self.assertEqual(mod.add_floor(once, self.V), once)


class TestMain(unittest.TestCase):
    def test_round_trip_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "uv.lock").write_text(LOCK, encoding="utf-8")
            (root / "in.txt").write_text("# c\n\nnumpy\nscipy\n", encoding="utf-8")
            code = mod.main([str(root / "in.txt"), str(root / "uv.lock"), str(root / "out.txt")])
            self.assertEqual(code, 0)
            self.assertEqual((root / "out.txt").read_text(encoding="utf-8"), "numpy>=1.24.4\nscipy\n")
            self.assertEqual(mod.main([str(root / "in.txt")]), 1)
            self.assertEqual(mod.main([str(root / "x"), str(root / "uv.lock"), str(root / "o")]), 1)


if __name__ == "__main__":
    unittest.main()
