# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/vendor_check.py (no network, no build)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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
        self.assertEqual(MODULE.tidy_bytes(b"x = 1  \ny\t\r\n"), b"x = 1\ny\r\n")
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


class PatchTests(unittest.TestCase):
    """Patches are files applied in order; one that no longer applies is named."""

    def _tree(self, root: Path) -> Path:
        tree = root / "vendored"
        tree.mkdir()
        (tree / "m.py").write_text("a = 1\nb = 2\n")
        return tree

    def _patch(self, folder: Path, name: str, old: str, new: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(
            "--- a/m.py\n+++ b/m.py\n@@ -1,2 +1,2 @@\n"
            f"-{old}\n+{new}\n b = 2\n"
        )

    def test_applies_in_name_order_and_check_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree, patches = self._tree(Path(tmp)), Path(tmp) / "patches"
            self._patch(patches, "0002-second.patch", "a = 10", "a = 100")
            self._patch(patches, "0001-first.patch", "a = 1", "a = 10")
            with self.assertRaises(RuntimeError):  # 0002 cannot be checked alone
                MODULE.apply_patches(tree, patches, check=True)
            self.assertEqual((tree / "m.py").read_text(), "a = 1\nb = 2\n")
            self.assertEqual(
                MODULE.apply_patches(tree, patches), ["0001-first.patch", "0002-second.patch"]
            )
            self.assertEqual((tree / "m.py").read_text(), "a = 100\nb = 2\n")

    def test_subfolders_apply_in_relative_path_order(self) -> None:
        # One patch per upstream file, or a folder of numbered parts for a
        # large one: "m/01" < "m/02" < "n.patch" as relative paths.
        with tempfile.TemporaryDirectory() as tmp:
            tree, patches = self._tree(Path(tmp)), Path(tmp) / "patches"
            self._patch(patches / "m", "02-second.patch", "a = 10", "a = 100")
            self._patch(patches / "m", "01-first.patch", "a = 1", "a = 10")
            self.assertEqual(
                MODULE.apply_patches(tree, patches), ["m/01-first.patch", "m/02-second.patch"]
            )
            self.assertEqual((tree / "m.py").read_text(), "a = 100\nb = 2\n")
            # Reversed last first, the tree is the original again.
            self.assertEqual(
                MODULE.reverse_patches(tree, patches), ["m/02-second.patch", "m/01-first.patch"]
            )
            self.assertEqual((tree / "m.py").read_text(), "a = 1\nb = 2\n")

    def test_a_stale_patch_is_named_and_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree, patches = self._tree(Path(tmp)), Path(tmp) / "patches"
            self._patch(patches, "0001-stale.patch", "a = 5", "a = 6")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(MODULE.main(["patch", str(tree), str(patches)]), 1)
            self.assertIn("0001-stale.patch does not apply", err.getvalue())
            self.assertEqual((tree / "m.py").read_text(), "a = 1\nb = 2\n")

    def test_a_tree_inside_a_repository_is_patched_too(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            tree = Path(tmp) / "deep" / "vendored"
            tree.mkdir(parents=True)
            (tree / "m.py").write_text("a = 1\nb = 2\n")
            patches = Path(tmp) / "patches"
            self._patch(patches, "0001.patch", "a = 1", "a = 2")
            self.assertEqual(MODULE.apply_patches(tree, patches), ["0001.patch"])
            self.assertEqual((tree / "m.py").read_text(), "a = 2\nb = 2\n")

    def test_every_committed_patch_is_in_its_vendored_tree(self) -> None:
        # Applying a committed patch in reverse must succeed: the vendored
        # tree carries it (else tree and patch have drifted apart).
        repo = SCRIPT.parents[2]
        root = repo / "tools" / "submodules" / "patches"
        if not root.is_dir():
            self.skipTest("no patches in this checkout")
        import shutil

        targets = {
            "array_api_compat": repo / "scikitplot" / "externals" / "array_api_compat",
            "visualkeras": repo / "scikitplot" / "externals" / "_visualkeras",
            "seaborn": repo / "scikitplot" / "externals" / "_seaborn",
            "astropy": repo / "scikitplot" / "cexternals" / "_astropy",
            "sphinx_llm": repo / "scikitplot" / "_externals" / "_sphinx_ext" / "_sphinx_llm" / "sphinx_llm",
            "sphinxcontrib_youtube": repo / "scikitplot" / "_externals" / "_sphinx_ext" / "_sphinxcontrib_youtube",
            "meson_features": repo / "scikitplot" / "_build_utils" / "_meson_features",
            "meson_cpu": repo / "meson_cpu",
            "numpy_cpu_common": repo / "scikitplot" / "_core" / "src" / "common",
        }
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            self.assertIn(folder.name, targets, f"no vendored folder known for {folder.name}")
            # Reverse every patch, last first, on a copy: parts that change
            # one file in sequence reverse only in that order.
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / folder.name
                shutil.copytree(targets[folder.name], copy)
                MODULE.reverse_patches(copy, folder)
            # Every removed upstream path stays out of the tree.
            for entry in MODULE.removals(folder):
                self.assertFalse((targets[folder.name] / entry).exists(), f"{folder.name}: {entry}")

    def test_remove_list_runs_first_and_checks_each_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree, patches = self._tree(Path(tmp)), Path(tmp) / "patches"
            (tree / "tests").mkdir()
            (tree / "tests" / "t.py").write_text("x = 1\n")
            (tree / "extra.txt").write_text("e\n")
            self._patch(patches, "0001.patch", "a = 1", "a = 2")
            (patches / "remove.txt").write_text("# upstream tests\ntests\nextra.txt  # a file\n\n")
            self.assertEqual(
                MODULE.apply_patches(tree, patches, check=True), ["remove.txt", "0001.patch"]
            )
            self.assertTrue((tree / "tests").is_dir())  # check changes nothing
            self.assertEqual(MODULE.apply_patches(tree, patches), ["remove.txt", "0001.patch"])
            self.assertFalse((tree / "tests").exists() or (tree / "extra.txt").exists())
            self.assertEqual((tree / "m.py").read_text(), "a = 2\nb = 2\n")
            # Run again on the patched tree: the listed path is gone (upstream
            # moved it, or the target ran twice) and the step stops, by name.
            with self.assertRaisesRegex(RuntimeError, "tests is not in"):
                MODULE.apply_patches(tree, patches)

    def test_remove_list_rejects_paths_outside_the_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tree, patches = self._tree(Path(tmp)), Path(tmp) / "patches"
            patches.mkdir()
            for bad in ("../m.py", "/etc/passwd", "a//b", "./m.py", "a\\b", "m.py\nm.py"):
                (patches / "remove.txt").write_text(bad + "\n")
                with self.assertRaises(RuntimeError, msg=bad):
                    MODULE.removals(patches)
            self.assertTrue((tree / "m.py").is_file())
            (patches / "remove.txt").unlink()
            self.assertEqual(MODULE.removals(patches), [])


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

    def test_floor_typing_names_come_from_the_rewriter(self) -> None:
        names = MODULE.floor_typing_names()
        self.assertEqual(names["typing.Self"], "Python 3.11")
        self.assertEqual(names["numpy.typing.NDArray"], "NumPy 1.21")

    def test_typing_floor_reports_runtime_imports_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text("from typing import Self, Literal\n", encoding="utf-8")
            (root / "b.py").write_text(
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from typing import Self\n"
                "try:\n    from typing import TypeAlias\nexcept ImportError:\n    TypeAlias = object\n",
                encoding="utf-8",
            )
            (root / "c.py").write_text("from .x import Self\nfrom numpy.typing import NDArray\n", encoding="utf-8")
            (root / "bad.py").write_text("def f(:\n", encoding="utf-8")
            found = MODULE.typing_floor(root)
        self.assertEqual(
            found,
            ["a.py:1 typing.Self (needs Python 3.11)", "c.py:2 numpy.typing.NDArray (needs NumPy 1.21)"],
        )

    def test_bundled_astropy_has_no_runtime_typing_import_above_the_floor(self) -> None:
        # scikitplot.stats re-exports this copy; a 3.10+ runtime import there
        # removed its functions on Python 3.8-3.10 without a word.
        copy = Path(__file__).resolve().parents[3] / "scikitplot" / "cexternals" / "_astropy"
        self.assertEqual(MODULE.typing_floor(copy), [])
        self.assertEqual(MODULE.parse_floor(copy, (3, 8)), [])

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
            self.assertEqual(
                json.loads(out.getvalue()), {"imports": {}, "parse_failures": [], "typing_floor": []}
            )
            (Path(tmp) / "b.py").write_text("match 1:\n    case 1:\n        pass\n")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(MODULE.main(["floor", tmp]), 1)
            (Path(tmp) / "b.py").write_text("from typing import Self\n")  # parses on 3.8
            with redirect_stdout(io.StringIO()):
                self.assertEqual(MODULE.main(["floor", tmp]), 1)

    def test_the_tool_imports_nothing_from_scikitplot(self) -> None:
        self.assertNotIn("scikitplot", MODULE.__dict__)


if __name__ == "__main__":
    unittest.main()


class SelfImportTests(unittest.TestCase):
    """``selfimports``: vendored copies must not import their upstream absolutely."""

    def _tree(self, root: Path, rel: str, files: dict, lock: dict = None) -> Path:
        tree = root / rel
        tree.mkdir(parents=True)
        (tree / "vendor.lock.json").write_text(json.dumps(lock or {}))
        for name, text in files.items():
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            (tree / name).write_text(text)
        return tree

    def test_finds_every_kind_of_absolute_self_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scikitplot"
            self._tree(root, "externals/_pkg", {
                "a.py": "from pkg.utils import x\nimport os\n",
                "b.py": "def f():\n    import pkg.core as c\n",
                "c.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pkg import t\n",
                "ok.py": "from .utils import x\nimport pkgextra\nfrom pkg_other import y\n",
            })
            got = MODULE.self_imports(root, repo=Path(tmp))
        self.assertEqual(got["trees"], {"scikitplot/externals/_pkg": "pkg"})
        self.assertEqual(got["found"], [
            "scikitplot/externals/_pkg/a.py:1 pkg.utils",
            "scikitplot/externals/_pkg/b.py:2 pkg.core",
            "scikitplot/externals/_pkg/c.py:3 pkg",
        ])

    def test_finds_literal_module_names_passed_to_import_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scikitplot"
            self._tree(root, "_pkg", {
                "a.py": (
                    "import importlib\n"
                    "def setup(app):\n"
                    "    app.setup_extension('pkg.summary')\n"
                    "    importlib.import_module('pkg')\n"
                    "    __import__('pkg.x')\n"
                    "    app.setup_extension(__name__ + '.summary')\n"
                    "    importlib.import_module('other.pkg')\n"
                    "    app.setup_extension('pkgextra')\n"
                ),
            })
            got = MODULE.self_imports(root, repo=Path(tmp))
        self.assertEqual(got["found"], [
            "scikitplot/_pkg/a.py:3 pkg.summary",
            "scikitplot/_pkg/a.py:4 pkg",
            "scikitplot/_pkg/a.py:5 pkg.x",
        ])

    def test_one_tree_inside_a_checkout_keeps_checkout_paths(self) -> None:
        # Makefile targets check a single tree: acknowledged keys still match.
        key = ("scikitplot/externals/_pkg", "a.py", "pkg.config")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tools").mkdir()
            tree = self._tree(Path(tmp) / "scikitplot", "externals/_pkg",
                              {"a.py": "import pkg.config\n"})
            old = dict(MODULE.ACKNOWLEDGED_SELF_IMPORTS)
            try:
                MODULE.ACKNOWLEDGED_SELF_IMPORTS.clear()
                MODULE.ACKNOWLEDGED_SELF_IMPORTS[key] = "test"
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(MODULE.main(["selfimports", "--root", str(tree), "--json"]), 0)
            finally:
                MODULE.ACKNOWLEDGED_SELF_IMPORTS.clear()
                MODULE.ACKNOWLEDGED_SELF_IMPORTS.update(old)
        self.assertEqual(json.loads(out.getvalue())["acknowledged"],
                         ["scikitplot/externals/_pkg/a.py pkg.config"])

    def test_lock_import_name_overrides_folder_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scikitplot"
            self._tree(root, "x/_vendored", {"a.py": "import realname.sub as s\n"},
                       lock={"import_name": "realname"})
            got = MODULE.self_imports(root, repo=Path(tmp))
        self.assertEqual(got["found"], ["scikitplot/x/_vendored/a.py:1 realname.sub"])

    def test_unparsable_file_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scikitplot"
            self._tree(root, "_pkg", {"bad.py": "def f(:\n"})
            got = MODULE.self_imports(root, repo=Path(tmp))
        self.assertEqual(got["found"], ["scikitplot/_pkg/bad.py: unparsable"])

    def test_acknowledged_and_stale_sites(self) -> None:
        key = ("scikitplot/_pkg", "a.py", "pkg.config")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scikitplot"
            self._tree(root, "_pkg", {"a.py": "try:\n    import pkg.config\nexcept ImportError:\n    pass\n"})
            old = dict(MODULE.ACKNOWLEDGED_SELF_IMPORTS)
            try:
                MODULE.ACKNOWLEDGED_SELF_IMPORTS.clear()
                MODULE.ACKNOWLEDGED_SELF_IMPORTS[key] = "test"
                got = MODULE.self_imports(root, repo=Path(tmp))
                self.assertEqual((got["found"], got["acknowledged"], got["stale"]),
                                 ([], ["scikitplot/_pkg/a.py pkg.config"], []))
                (root / "_pkg" / "a.py").write_text("x = 1\n")
                got = MODULE.self_imports(root, repo=Path(tmp))
                self.assertEqual(got["stale"], ["scikitplot/_pkg/a.py pkg.config"])
            finally:
                MODULE.ACKNOWLEDGED_SELF_IMPORTS.clear()
                MODULE.ACKNOWLEDGED_SELF_IMPORTS.update(old)

    def test_repository_vendored_copies_are_self_contained(self) -> None:
        repo = SCRIPT.parents[2]
        got = MODULE.self_imports(repo / "scikitplot", repo=repo)
        self.assertEqual(got["found"], [], "vendored copy imports its upstream absolutely")
        self.assertEqual(got["stale"], [], "remove fixed sites from ACKNOWLEDGED_SELF_IMPORTS")
        self.assertIn("scikitplot/externals/_seaborn", got["trees"])
        self.assertIn("scikitplot/cexternals/_astropy", got["trees"])

    def test_every_import_rewriting_target_ends_with_its_own_guard(self) -> None:
        # tools/Makefile: a target that rewrites a vendored package's imports
        # uses the v2 rewriter (v1 edited strings and comments) and checks
        # the same tree with selfimports, so a re-vendor cannot reintroduce
        # an absolute self-import unnoticed.
        import re

        makefile = SCRIPT.parents[1] / "Makefile"
        recipes, name = {}, None
        for line in makefile.read_text(encoding="utf-8").splitlines():
            head = re.match(r"^([A-Za-z_][\w-]*):", line)
            if head:
                name = head.group(1)
                recipes[name] = []
            elif name and line.startswith("\t"):
                recipes[name].append(line)
        rewriting = {}
        for target, lines in recipes.items():
            text = "\n".join(lines)
            self.assertNotRegex(text, r"fix_submodule_import\.py", f"{target}: v1 rewriter")
            root = re.search(r"fix_submodule_import_v2\.py[^\n]*\n(?:[^\n]*\n)*?[^\n]*-r '([^']+)'", text + "\n")
            if root:
                rewriting[target] = root.group(1)
                self.assertIn(f"selfimports --root {root.group(1)}", text, target)
        self.assertGreaterEqual(set(rewriting), {"seaborn", "visualkeras", "ast", "sllm"})

    def test_main_exit_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "scikitplot"
            self._tree(root, "_pkg", {"a.py": "from pkg import x\n"})
            with redirect_stdout(io.StringIO()):
                self.assertEqual(MODULE.main(["selfimports", "--root", str(root)]), 1)
            (root / "_pkg" / "a.py").write_text("from . import x\n")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(MODULE.main(["selfimports", "--root", str(root)]), 0)
