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


@unittest.skipIf(BASH is None, "bash is not available")
class LockHashTests(unittest.TestCase):
    """--update-hash writes the portable hash, and verify_vendor.py accepts it."""

    def test_update_hash_then_verify_anywhere(self) -> None:
        import importlib.util
        import json
        import sys

        check_spec = importlib.util.spec_from_file_location(
            "vendor_check_for_lock", SCRIPT.parent / "vendor_check.py"
        )
        check = importlib.util.module_from_spec(check_spec)
        check_spec.loader.exec_module(check)
        verify_spec = importlib.util.spec_from_file_location(
            "verify_vendor_for_lock", SCRIPT.parent / "verify_vendor.py"
        )
        verify = importlib.util.module_from_spec(verify_spec)
        sys.modules[verify_spec.name] = verify
        verify_spec.loader.exec_module(verify)
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "vendored"
            tree.mkdir()
            (tree / "a.py").write_bytes(b"x = 1\r\n")
            (tree / "vendor.lock.json").write_text(
                json.dumps({"repository": "r", "version": "1", "tree_mode": "bash-sha256sum", "tree_hash": "0"})
            )
            ok, info = verify.verify_vendor_lock(tree / "vendor.lock.json")
            self.assertFalse(ok)  # an old mode is reported, not matched
            self.assertEqual(info["expected_mode"], "bash-sha256sum")
            done = run("--target-dir", str(tree), "--update-hash")
            self.assertEqual(done.returncode, 0, done.stderr)
            lock = json.loads((tree / "vendor.lock.json").read_text())
            self.assertEqual(lock["tree_mode"], "sha256-tree-v1")
            self.assertEqual(lock["tree_hash"], check.tree_hash(tree))
            moved = Path(tmp) / "elsewhere" / "copy"
            shutil.copytree(tree, moved)
            (moved / "a.py").write_bytes(b"x = 1\n")  # an LF checkout
            ok, info = verify.verify_vendor_lock(moved / "vendor.lock.json")
            self.assertTrue(ok, info)


if __name__ == "__main__":
    unittest.main()
