# .github/scripts/tests/test_pipfile_from_reqs.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for pipfile_from_reqs.py, including byte identity with the committed Pipfiles."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipfile_from_reqs import main, render_pipfile, section  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[3]
STORE = REPOSITORY / "docker" / "env_pipenv"
SCRIPTS = REPOSITORY / ".github" / "scripts"

try:
    import packaging  # noqa: F401

    HAVE_PACKAGING = True
except ImportError:  # pragma: no cover - CI images ship packaging
    HAVE_PACKAGING = False


@unittest.skipUnless(HAVE_PACKAGING, "needs packaging")
class TestSection(unittest.TestCase):
    def test_plain_entries_then_tables_in_order(self):
        self.assertEqual(
            section(
                [
                    "numpy>=1.20,!=1.24.0",
                    "sphinx[testing]>=5,<100",
                    "h5py; python_version >= '3.10'",
                    "Typing_Extensions",
                    "# a comment",
                    "",
                ]
            ),
            [
                'numpy = "!=1.24.0,>=1.20"',
                'typing-extensions = "*"',
                'sphinx = {extras = ["testing"], version = "<100,>=5"}',
                'h5py = {version = "*", markers = "python_version >= \\"3.10\\""}',
            ],
        )

    def test_git_reference(self):
        line = 'voyager @ git+https://github.com/spotify/voyager.git@v2.1.1#subdirectory=python ; python_version >= "3.13"'
        self.assertEqual(
            section([line]),
            [
                'voyager = {ref = "v2.1.1", git = "https://github.com/spotify/voyager.git", '
                'subdirectory = "python", markers = "python_version >= \\"3.13\\""}'
            ],
        )

    def test_repeats_merge_by_meaning_at_the_last_position(self):
        # Specifiers intersect under one marker, whatever the order.
        for lines in (["pydantic", "x", "pydantic>=2,<3"], ["pydantic>=2,<3", "x", "pydantic"]):
            with self.subTest(lines=lines):
                self.assertEqual(section(lines), ['x = "*"', 'pydantic = "<3,>=2"'])
        # Needed everywhere by one list: unmarked.
        for lines in (["tomli-w; python_version < '3.11'", "a", "tomli-w"], ["tomli-w", "a", "tomli-w; python_version < '3.11'"]):
            with self.subTest(lines=lines):
                self.assertEqual(section(lines), ['a = "*"', 'tomli-w = "*"'])
        self.assertEqual(section(["packaging", "a", "packaging"]), ['a = "*"', 'packaging = "*"'])

    def test_refusals(self):
        cases = {
            "pip option": ["-r other.txt"],
            "conflicting markers and specifiers": ["a>=1; python_version < '3.10'", "a<1"],
            "different extras": ["a[x]", "a[y]"],
            "non-git reference": ["a @ https://example.invalid/a.whl"],
            "ssh git": ["a @ git+ssh://git@example.invalid/a.git"],
        }
        for label, lines in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                section(lines)


@unittest.skipUnless(HAVE_PACKAGING, "needs packaging")
class TestRender(unittest.TestCase):
    def test_header_and_sections(self):
        text = render_pipfile("3.15", ["numpy"], ["numpy", "pytest"])
        self.assertTrue(text.startswith('[[source]]\nurl = "https://pypi.org/simple"\n'))
        self.assertIn('[requires]\npython_version = "3.15"\n', text)
        self.assertIn('[packages]\nnumpy = "*"\n\n[dev-packages]\nnumpy = "*"\npytest = "*"\n', text)
        self.assertTrue(text.endswith("\n"))

    def test_bad_version(self):
        for bad in ("3", "3.x", "2.7.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_pipfile(bad, [], [])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "r.txt").write_text("numpy\n", encoding="utf-8")
            (root / "d.txt").write_text("a>=1; python_version < '3.10'\na<1\n", encoding="utf-8")
            self.assertEqual(main([str(root / "r.txt"), str(root / "r.txt"), str(root / "out"), "3.11"]), 0)
            self.assertTrue((root / "out" / "Pipfile").is_file())
            self.assertEqual(main([str(root / "r.txt"), str(root / "d.txt"), str(root / "o2"), "3.11"]), 1)
            self.assertEqual(main([str(root / "r.txt")]), 2)


@unittest.skipUnless(HAVE_PACKAGING, "needs packaging")
class TestCommittedPipfiles(unittest.TestCase):
    """The generator writes exactly what Pipenv's `install -r` wrote for each committed version."""

    def test_byte_identical(self):
        versions = sorted(p.name for p in STORE.glob("py3*") if (p / "Pipfile").is_file())
        self.assertTrue(versions)
        for folder in versions:
            version = f"3.{folder[3:]}"
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                flat = Path(tmp)
                subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "flatten_reqs.py"),
                        str(REPOSITORY / "requirements" / "default.txt"),
                        str(REPOSITORY / "requirements" / "all.txt"),
                        str(flat / "r.txt"),
                        str(flat / "d.txt"),
                        version,
                        "--env-markers",
                        str(REPOSITORY / "docker" / "environments.json"),
                    ],
                    check=True,
                    capture_output=True,
                )
                runtime = (flat / "r.txt").read_text(encoding="utf-8").splitlines()
                dev = (flat / "d.txt").read_text(encoding="utf-8").splitlines()
                committed = (STORE / folder / "Pipfile").read_text(encoding="utf-8")
                self.assertEqual(render_pipfile(version, runtime, dev), committed)


if __name__ == "__main__":
    unittest.main()
