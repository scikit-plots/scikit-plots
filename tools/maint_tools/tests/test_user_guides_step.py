# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
The step that checks the user guides is green only when every check ran.

The step's own lines run here, as GitHub starts them, on a small guide. Only
``pip`` is left out. Neither the package nor the network is needed.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "pr_check_maint_tools.yml"

RUNS = "def test_a_page_is_linked():\n    assert True\n"
FAILS = "def test_a_page_is_linked():\n    assert False\n"
LOST = "import pytest\n\n\ndef test_examples_run():\n    pytest.importorskip('a_module_with_another_name')\n"
ALL_LOST = "import pytest\n\npytest.importorskip('a_module_with_another_name')\n\n\ndef test_examples_run():\n    pass\n"


@unittest.skipUnless(shutil.which("bash") and os.name == "posix", "needs bash")
class TheStepOfTheUserGuides(unittest.TestCase):
    def run_step(self, **env):
        """Return the exit code and the output of the step for this guide."""
        text = WORKFLOW.read_text(encoding="utf-8")
        step = text.split("The user guides fit the code", 1)[1].split("run: |\n", 1)[1]
        script = textwrap.dedent(step.split("\n\n", 1)[0]) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            guide = root / "docs" / "source" / "user_guide"
            guide.mkdir(parents=True)
            for name, code in self.files.items():
                (guide / name).write_text(code, encoding="utf-8")
            python = root / "bin" / "python"
            python.parent.mkdir()
            python.write_text(f'#!/bin/sh\n[ "$2" = pip ] || exec "{sys.executable}" "$@"\n', encoding="utf-8")
            python.chmod(0o755)
            done = subprocess.run(
                ["bash", "-e", "-c", script],
                cwd=root,
                env={**os.environ, "PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": folder, **env},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                check=False,
            )
        return done.returncode, done.stdout

    def test_every_check_ran(self):
        self.files = {"test_a.py": RUNS, "test_b.py": RUNS}
        code, said = self.run_step()
        self.assertEqual((code, "2 passed" in said, "::error::" in said), (0, True, False), said)

    def test_a_check_that_was_skipped_is_not_green(self):
        for lost in (LOST, ALL_LOST):
            for env in ({}, {"FORCE_COLOR": "1"}):
                with self.subTest(lost=lost, env=env):
                    self.files = {"test_a.py": RUNS, "test_b.py": lost}
                    code, said = self.run_step(**env)
                    self.assertEqual(code, 1, said)
                    self.assertIn("a_module_with_another_name", said)
                    self.assertIn("::error::", said)

    def test_a_check_that_fails_stays_red(self):
        self.files = {"test_a.py": RUNS, "test_b.py": FAILS}
        code, said = self.run_step()
        self.assertEqual((code, "1 failed" in said, "::error::" in said), (1, True, False), said)

    def test_a_guide_that_cannot_be_read_or_is_gone_is_red(self):
        for files in ({"test_a.py": RUNS, "test_b.py": "def broken(:\n"}, {}):
            with self.subTest(files=files):
                self.files = files
                self.assertNotEqual(self.run_step()[0], 0)

    def test_a_guide_that_cannot_be_imported_does_not_stop_the_others(self):
        self.files = {"test_a.py": "import a_module_that_is_not_here\n", "test_b.py": RUNS}
        code, said = self.run_step()
        self.assertEqual((code, "1 passed, 1 error" in said, "::error::" in said), (1, True, False), said)

    def test_every_package_has_a_version_range(self):
        lines = [line.strip() for line in WORKFLOW.read_text(encoding="utf-8").splitlines()]
        installs = [line.split(" pip install ", 1)[1] for line in lines if line[:1] != "#" and " pip install " in line]
        self.assertGreaterEqual(len(installs), 2)
        for install in installs:
            words = shlex.split(install.replace("--only-binary :all:", ""))
            packages = [word for before, word in zip([""] + words, words) if "-r" not in (before, word)]
            for package in packages:
                with self.subTest(package=package):
                    self.assertRegex(package, r"^[\w-]+>=\d")



if __name__ == "__main__":
    unittest.main()
