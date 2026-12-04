# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/vendor_repo.sh maintenance flags (no network, no build)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "vendor_repo.sh"
BASH = shutil.which("bash")


def run(*args):
    return subprocess.run(
        [BASH, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


@unittest.skipIf(BASH is None, "bash is not available")
class LineEndingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "vendored"
        (self.root / "sub" / ".git").mkdir(parents=True)
        (self.root / "a.hpp").write_bytes(b"one\r\ntwo\r\n")
        (self.root / "sub" / "b.h").write_bytes(b"lone\rcr\n")
        (self.root / "lf.py").write_bytes(b"x = 1\n")
        (self.root / "blob.bin").write_bytes(b"\0binary\r\n")
        (self.root / "sub" / ".git" / "config").write_bytes(b"keep\r\n")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_text_files_become_lf_and_others_are_left_alone(self) -> None:
        done = run("--target-dir", str(self.root), "--lf-line-endings")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.root / "a.hpp").read_bytes(), b"one\ntwo\n")
        self.assertEqual((self.root / "sub" / "b.h").read_bytes(), b"lone\ncr\n")
        self.assertEqual((self.root / "lf.py").read_bytes(), b"x = 1\n")
        self.assertEqual((self.root / "blob.bin").read_bytes(), b"\0binary\r\n")
        self.assertEqual((self.root / "sub" / ".git" / "config").read_bytes(), b"keep\r\n")
        self.assertIn("2 file(s) converted", done.stdout)
        again = run("--target-dir", str(self.root), "-L")  # idempotent
        self.assertIn("0 file(s) converted", again.stdout)

    def test_dry_run_writes_nothing(self) -> None:
        done = run("--target-dir", str(self.root), "-L", "--dry-run")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("2 file(s) to convert", done.stdout)
        self.assertEqual((self.root / "a.hpp").read_bytes(), b"one\r\ntwo\r\n")

    def test_check_stays_read_only(self) -> None:
        done = run("--target-dir", str(self.root), "--check", "-L")
        self.assertIn("ignored under --check", done.stderr)
        self.assertEqual((self.root / "a.hpp").read_bytes(), b"one\r\ntwo\r\n")


if __name__ == "__main__":
    unittest.main()
