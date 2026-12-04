# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/vendor_check.py (no network, no build)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "vendor_check.py"
SPEC = importlib.util.spec_from_file_location("vendor_check", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class StableTagTests(unittest.TestCase):
    def test_pre_releases_and_non_versions_are_dropped_and_sorted(self) -> None:
        tags = ["v0.11.5", "v0.9.0", "v0.11.0rc1", "v0.10.0.dev0", "Version_2.18.0",
                "1.16", "1.9", "v1.0b2", "v1.0^{}", "latest", "debian/0.17.0-3", "sprint01"]
        self.assertEqual(
            MODULE.stable_tags(tags),
            ["v0.9.0", "v0.11.5", "1.9", "1.16", "Version_2.18.0"],
        )

    def test_upstream_reports_each_lock_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, version in (("a", "1.12"), ("b", "1.16")):
                d = Path(tmp) / name
                d.mkdir()
                (d / "vendor.lock.json").write_text(json.dumps(
                    {"repository": f"https://example.invalid/{name}.git", "version": version,
                     "commit_hash": "c" * 40}))
            rows = MODULE.upstream(Path(tmp), ls_remote=lambda url: (["1.12", "1.16", "1.17rc1"], "f" * 40))
        self.assertEqual([r["pinned"] for r in rows], ["1.12", "1.16"])
        self.assertEqual([r["latest_release"] for r in rows], ["1.16", "1.16"])
        self.assertEqual([r["pinned_is_latest_release"] for r in rows], [False, True])
        self.assertEqual(rows[0]["default_head"], "f" * 40)

    def test_an_unreachable_repository_is_an_error_row(self) -> None:
        def fail(url):
            raise RuntimeError("no network")

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "vendor.lock.json").write_text(json.dumps({"repository": "u", "version": "1"}))
            rows = MODULE.upstream(Path(tmp), ls_remote=fail)
        self.assertEqual(rows[0]["error"], "no network")


class ClassifyTests(unittest.TestCase):
    def test_noise_and_hand_edits_are_told_apart(self) -> None:
        result = MODULE.classify([
            ("M", "pkg/crlf.hpp", b"a\nb\n", b"a\r\nb\r\n"),
            ("M", "pkg/ws.py", b"x = 1\n", b"x = 1   \n\n"),
            ("M", "pkg/vendor.lock.json", b"{}", b'{"x": 1}'),
            ("M", "pkg/README.md", b"old", b"new"),
            ("M", "pkg/doc.py", b"Gauss Newton\n", b"Gauss\x96Newton\n"),
            ("D", "pkg/__init__.py", b"", None),
            ("A", "pkg/new.py", None, b"y = 2\n"),
        ])
        self.assertEqual(result["noise"], ["pkg/README.md", "pkg/crlf.hpp", "pkg/vendor.lock.json", "pkg/ws.py"])
        self.assertEqual(result["modified"], ["pkg/doc.py"])
        self.assertEqual(result["deleted"], ["pkg/__init__.py"])
        self.assertEqual(result["added"], ["pkg/new.py"])


class TidyTests(unittest.TestCase):
    def test_bytes_rules(self) -> None:
        self.assertEqual(MODULE.tidy_bytes(b"a \xef\xbf\xbd b\n"), b"a   b\n")
        self.assertEqual(MODULE.tidy_bytes(b"no newline"), b"no newline\n")
        self.assertEqual(MODULE.tidy_bytes(b"many\n\n\n"), b"many\n")
        self.assertEqual(MODULE.tidy_bytes(b"crlf\r\n\r\n"), b"crlf\r\n")
        self.assertEqual(MODULE.tidy_bytes(b""), b"")
        self.assertEqual(MODULE.tidy_bytes(b"\n\n"), b"\n\n")  # only blank: left as is
        self.assertIsNone(MODULE.tidy_bytes(b"bin\0ary"))
        self.assertIsNone(MODULE.tidy_bytes(b"latin \x96 dash"))

    def test_tidy_is_idempotent_and_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "h.hpp").write_bytes(b"Gauss\xef\xbf\xbdNewton")
            (root / "ok.h").write_bytes(b"fine\n")
            (root / "b.bin").write_bytes(b"\0")
            self.assertEqual(MODULE.tidy(root, dry_run=True), {"changed": ["h.hpp"], "skipped": ["b.bin"]})
            self.assertEqual((root / "h.hpp").read_bytes(), b"Gauss\xef\xbf\xbdNewton")
            MODULE.tidy(root)
            self.assertEqual((root / "h.hpp").read_bytes(), b"Gauss Newton\n")
            self.assertEqual(MODULE.tidy(root)["changed"], [])


class TreeHashTests(unittest.TestCase):
    """The lock hash depends on the tree only (mode sha256-tree-v1)."""

    def _tree(self, root: Path, crlf=False) -> Path:
        nl = b"\r\n" if crlf else b"\n"
        (root / "pkg" / "sub").mkdir(parents=True)
        (root / "pkg" / "a.py").write_bytes(b"x = 1" + nl + b"y = 2" + nl)
        (root / "pkg" / "sub" / "b.h").write_bytes(b"int b;" + nl)
        (root / "pkg" / "blob.bin").write_bytes(b"\0\r\n")
        return root / "pkg"

    def test_same_tree_same_hash_anywhere_and_through_crlf(self) -> None:
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first = MODULE.tree_hash(self._tree(Path(one)))
            second_dir = self._tree(Path(two) / "deeper", crlf=True)
            self.assertEqual(MODULE.tree_hash(second_dir), first)
            # generated files never count
            (second_dir / "vendor.lock.json").write_text("{}")
            (second_dir / "README.md").write_text("generated")
            (second_dir / ".gitignore").write_text("*")
            (second_dir / "__pycache__").mkdir()
            (second_dir / "__pycache__" / "a.cpython-313.pyc").write_bytes(b"\0")
            (second_dir / "sub" / "b.cpython-38.pyc").write_bytes(b"\0")
            self.assertEqual(MODULE.tree_hash(second_dir), first)
            self.assertEqual(MODULE.TREE_MODE, "sha256-tree-v1")

    def test_content_names_and_binary_bytes_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = self._tree(Path(tmp))
            base = MODULE.tree_hash(tree)
            (tree / "a.py").write_bytes(b"x = 1\ny = 3\n")
            changed = MODULE.tree_hash(tree)
            self.assertNotEqual(changed, base)
            (tree / "a.py").rename(tree / "c.py")
            self.assertNotEqual(MODULE.tree_hash(tree), changed)
            (tree / "blob.bin").write_bytes(b"\0\n")  # binary: CR is content
            renamed = MODULE.tree_hash(tree)
            (tree / "blob.bin").write_bytes(b"\0\r\n")
            self.assertNotEqual(MODULE.tree_hash(tree), renamed)

    def test_main_hash_prints_mode_and_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree = self._tree(Path(tmp))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["hash", str(tree)]), 0)
            self.assertEqual(out.getvalue().split(), ["sha256-tree-v1", MODULE.tree_hash(tree)])


class FloorTests(unittest.TestCase):
    def test_parse_floor_names_the_file_and_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok.py").write_text("x: int = 1\n")
            (root / "sub").mkdir()
            (root / "sub" / "new.py").write_text("x = 1\nmatch x:\n    case 1:\n        pass\n")
            # The line reported depends on the parser (the statement's first
            # or last line): the file and the count are what is checked.
            failures = MODULE.parse_floor(root, (3, 8))
            self.assertEqual(len(failures), 1)
            self.assertRegex(failures[0], r"^sub/new\.py:\d+ ")
            if sys.version_info >= (3, 10):  # feature_version only lowers the grammar
                self.assertEqual(MODULE.parse_floor(root, (3, 10)), [])

    def test_import_floor_reports_the_last_error_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "good.py").write_text("x = 1\n")
            (Path(tmp) / "bad.py").write_text("raise ImportError('needs 3.10')\n")
            got = MODULE.import_floor(sys.executable, tmp, ["good", "bad"])
        self.assertIsNone(got["good"])
        self.assertEqual(got["bad"], "ImportError: needs 3.10")

    def test_main_floor_exit_status_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.py").write_text("x = 1\n")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(MODULE.main(["floor", tmp, "--json"]), 0)
            self.assertEqual(json.loads(out.getvalue()), {"imports": {}, "parse_failures": []})
            (Path(tmp) / "b.py").write_text("match 1:\n    case 1:\n        pass\n")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(MODULE.main(["floor", tmp]), 1)

    def test_the_tool_imports_nothing_from_scikitplot(self) -> None:
        self.assertNotIn("scikitplot", MODULE.__dict__)


if __name__ == "__main__":
    unittest.main()
