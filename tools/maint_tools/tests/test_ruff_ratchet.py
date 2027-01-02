# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/ruff_ratchet.py (a ruff rule's debt list that only shrinks)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ruff_ratchet.py"
SPEC = importlib.util.spec_from_file_location("ruff_ratchet", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

#: A ruff to run the integration tests with: $RUFF, or one on PATH.
RUFF = os.environ.get("RUFF") or shutil.which("ruff")

CONFIG_HEAD = """\
[lint]
select = ["I002", "TC003"]

[lint.isort]
required-imports = ["from __future__ import annotations"]

[lint.extend-per-file-ignores]
"scikitplot/_testing/*" = ["T201"]
"""


def _config(entries=None) -> str:
    return CONFIG_HEAD + MODULE.render_block(entries or {}) + MODULE.END + "\n"


class SplitRenderTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        entries = {"scikitplot/b.py": ["TC003", "I002"], "scikitplot/a.py": ["TC001"]}
        before, parsed, after = MODULE.split_config(_config(entries))
        self.assertEqual(before, CONFIG_HEAD)
        self.assertEqual(parsed, {"scikitplot/a.py": ["TC001"], "scikitplot/b.py": ["I002", "TC003"]})
        self.assertEqual(after, MODULE.END + "\n")
        self.assertEqual(before + MODULE.render_block(parsed) + after, _config(entries))

    def test_an_empty_entry_is_not_written(self) -> None:
        self.assertNotIn("a.py", MODULE.render_block({"a.py": []}))

    def test_each_malformed_config_is_refused(self) -> None:
        good = _config({"scikitplot/a.py": ["TC001"]})
        cases = [
            (CONFIG_HEAD, "needs one ratchet block"),
            (good + MODULE.BEGIN + "\n" + MODULE.END + "\n", "needs one ratchet block"),
            (good.replace(MODULE.BEGIN, "#x").replace(MODULE.END, MODULE.BEGIN).replace("#x", MODULE.END), "needs one ratchet block"),
            (good.replace("[lint.extend-per-file-ignores]", "[lint.per-file-ignores]"), "end of the"),
            (good + "[format]\n", "end of the"),
            (good.replace('"scikitplot/a.py" = ["TC001"]', "scikitplot/a.py = TC001"), "not a ratchet entry"),
            (good.replace('["TC001"]', '["TC003", "TC001"]'), "sorted and unique"),
            (good.replace('["TC001"]', '["TC001", "TC001"]'), "sorted and unique"),
            (good.replace('["TC001"]', "[]"), "sorted and unique"),
            (good.replace('"scikitplot/a.py" = ["TC001"]\n', '"scikitplot/a.py" = ["TC001"]\n"scikitplot/a.py" = ["TC003"]\n'), "listed once"),
        ]
        for text, message in cases:
            with self.subTest(message=message), self.assertRaises(ValueError) as caught:
                MODULE.split_config(text)
            self.assertIn(message, str(caught.exception))

    def test_compare(self) -> None:
        listed = {"a.py": ["TC001", "TC003"], "b.py": ["I002"]}
        found = {"a.py": ["TC001"], "c.py": ["TC002"]}
        self.assertEqual(
            MODULE.compare(listed, found),
            {"new": ["c.py: TC002"], "stale": ["a.py: TC003", "b.py: I002"]},
        )
        self.assertEqual(MODULE.compare(found, found), {"new": [], "stale": []})


@unittest.skipUnless(RUFF, "needs ruff ($RUFF or on PATH)")
class RuffTests(unittest.TestCase):
    """Against a real ruff, in a scratch checkout."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        package = self.root / "scikitplot"
        (package / "_testing").mkdir(parents=True)
        (package / "clean.py").write_text("from __future__ import annotations\n\nX = 1\n", encoding="utf-8")
        (package / "old.py").write_text("X = 1\n", encoding="utf-8")  # I002
        (package / "_testing" / "t.py").write_text("X = 1\n", encoding="utf-8")  # I002

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["--root", str(self.root), *argv, "--ruff", RUFF])
        return code, out.getvalue(), err.getvalue()

    def config(self, entries) -> None:
        (self.root / MODULE.CONFIG).write_text(_config(entries), encoding="utf-8")

    def test_findings_see_through_the_block_and_leave_no_file(self) -> None:
        self.config({"scikitplot/old.py": ["I002"]})
        found = MODULE.findings(self.root, ruff=RUFF)
        self.assertEqual(found, {"scikitplot/_testing/t.py": ["I002"], "scikitplot/old.py": ["I002"]})
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [MODULE.CONFIG, "scikitplot"])

    def test_check_new_stale_and_clean(self) -> None:
        self.config({"scikitplot/old.py": ["I002"]})
        code, out, _ = self.main("check")
        self.assertEqual(code, 1)
        self.assertIn("scikitplot/_testing/t.py: I002  (fix it", out)
        self.config({"scikitplot/old.py": ["I002"], "scikitplot/_testing/t.py": ["I002"], "scikitplot/clean.py": ["I002"]})
        code, out, _ = self.main("check", "--json")
        self.assertEqual((code, json.loads(out)), (1, {"new": [], "stale": ["scikitplot/clean.py: I002"]}))
        self.config({"scikitplot/old.py": ["I002"], "scikitplot/_testing/t.py": ["I002"]})
        self.assertEqual(self.main("check")[0], 0)

    def test_write_only_shrinks_unless_allowed(self) -> None:
        self.config({"scikitplot/old.py": ["I002"], "scikitplot/clean.py": ["I002"]})
        code, _, err = self.main("write")
        self.assertEqual(code, 2)
        self.assertIn("only shrinks", err)
        self.assertIn('"scikitplot/clean.py"', (self.root / MODULE.CONFIG).read_text(encoding="utf-8"))  # untouched
        code, out, _ = self.main("write", "--allow-new")
        self.assertEqual(code, 0)
        self.assertIn("removed 1, added 1", out)
        _, entries, _ = MODULE.split_config((self.root / MODULE.CONFIG).read_text(encoding="utf-8"))
        self.assertEqual(entries, {"scikitplot/_testing/t.py": ["I002"], "scikitplot/old.py": ["I002"]})
        (self.root / "scikitplot" / "old.py").write_text("from __future__ import annotations\n\nX = 1\n", encoding="utf-8")
        code, out, _ = self.main("write")  # a fix shrinks it without --allow-new
        self.assertEqual((code, out.strip()), (0, "scikitplot/old.py: I002  (fixed: remove it with `write`)\nremoved 1, added 0"))
        self.assertEqual(self.main("check")[0], 0)

    def test_a_folder_that_ruff_excludes_is_checked_too(self) -> None:
        """Only our own folders: a copy of other people's code stays hidden."""
        for folder in ("api", "externals"):
            (self.root / "scikitplot" / folder).mkdir()
            (self.root / "scikitplot" / folder / "x.py").write_text("X = 1\n", encoding="utf-8")
        text = 'exclude = ["scikitplot/api", "scikitplot/externals"]\n' + _config()
        (self.root / MODULE.CONFIG).write_text(text, encoding="utf-8")
        found = MODULE.findings(self.root, ruff=RUFF)
        self.assertEqual(sorted(found), ["scikitplot/_testing/t.py", "scikitplot/api/x.py", "scikitplot/old.py"])

    def test_named_files_show_also_what_is_listed(self) -> None:
        self.config({"scikitplot/old.py": ["I002"], "scikitplot/_testing/t.py": ["I002"]})
        old, clean = (str(self.root / "scikitplot" / name) for name in ("old.py", "clean.py"))
        code, out, _ = self.main("check", clean, old)
        self.assertEqual((code, out), (1, "scikitplot/old.py: I002  (fix it in this change)\n"))
        self.assertEqual(self.main("check", clean)[:2], (0, ""))
        for hidden in ("scikitplot/tests/test_a.py", "scikitplot/externals/b.py"):
            path = self.root / hidden
            path.parent.mkdir(exist_ok=True)
            path.write_text("X = 1\n", encoding="utf-8")
            text = f'exclude = ["**tests", "scikitplot/externals"]\n{_config()}'
            (self.root / MODULE.CONFIG).write_text(text, encoding="utf-8")
            self.assertEqual(self.main("check", str(path))[:2], (1, f"{hidden}: I002  (fix it in this change)\n"))
        broken = self.root / "scikitplot" / "tests" / "test_b.py"
        broken.write_text("X = = 1\n", encoding="utf-8")
        code, out, _ = self.main("check", str(broken))
        self.assertEqual(code, 1)
        self.assertIn("invalid-syntax", out)
        for comment in ("ruff: noqa", "ruff: noqa -- why", "ruff: noqa: F401, I002", "flake8: noqa", "flake8: noqa: I002"):
            broken.write_text(f"# {comment}\nX = 1\n", encoding="utf-8")
            said = "scikitplot/tests/test_b.py: I002 switched off in the file  (fix it in this change)\n"
            self.assertEqual(self.main("check", str(broken))[:2], (1, said), comment)
        broken.write_text("# ruff: noqa: PGH004\nX = 1\n", encoding="utf-8")  # another code: the usual answer
        self.assertEqual(self.main("check", str(broken))[1], "scikitplot/tests/test_b.py: I002  (fix it in this change)\n")
        broken.write_text("# ruff: noqa\nfrom __future__ import annotations\n\nX = 1\n", encoding="utf-8")
        self.assertEqual(self.main("check", str(broken))[:2], (0, ""))  # nothing to hide
        code, out, err = self.main("check", clean, str(self.root / MODULE.CONFIG), str(self.root / "scikitplot"))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("nothing was checked: .ruff.toml, scikitplot", err)
        code, _, err = self.main("check", old + "x")  # a wrong name is not "nothing found"
        self.assertEqual(code, 2)
        self.assertIn("old.pyx", err)

    def test_unusable_ruff_or_config(self) -> None:
        self.config({})
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = MODULE.main(["--root", str(self.root), "check", "--ruff", str(self.root / "no-ruff")])
        self.assertEqual(code, 2)
        self.assertIn("cannot run ruff", err.getvalue())
        (self.root / MODULE.CONFIG).write_text(CONFIG_HEAD, encoding="utf-8")
        self.assertEqual(self.main("check")[0], 2)


class RepositoryTests(unittest.TestCase):
    def test_the_committed_block_parses(self) -> None:
        root = MODULE.repo_root(SCRIPT.parent)
        _, entries, _ = MODULE.split_config((root / MODULE.CONFIG).read_text(encoding="utf-8"))
        self.assertTrue(all(set(codes) <= set(MODULE.CODES) for codes in entries.values()))

    @unittest.skipUnless(RUFF, "needs ruff ($RUFF or on PATH)")
    def test_no_file_is_hidden_without_a_decision(self) -> None:
        """Ruff itself says which files it reads, so no way to write an exclude gets past this."""
        root = MODULE.repo_root(SCRIPT.parent)
        command = [RUFF, "check", "--show-files", ".", *MODULE.EXCLUDED]
        done = subprocess.run(command, cwd=str(root), capture_output=True, text=True, check=True)
        read = {Path(line).resolve() for line in done.stdout.splitlines()}
        listed = subprocess.run(
            ["git", "ls-files", "scikitplot/*.py"], cwd=str(root), capture_output=True, text=True, check=True
        ).stdout.splitlines()
        self.assertGreater(len(listed), 100)
        hidden = [
            path
            for path in listed
            if (root / path).resolve() not in read
            and not path.startswith(tuple(f"{folder}/" for folder in MODULE.LEFT_OUT))
            and not re.search(r"(^|/)[^/]*tests/|conftest\.py$", path)
        ]
        self.assertEqual(hidden, [], "add the folder to EXCLUDED, or to LEFT_OUT with its reason")

    @unittest.skipUnless(RUFF, "needs ruff ($RUFF or on PATH)")
    def test_the_committed_block_matches_ruff(self) -> None:
        root = MODULE.repo_root(SCRIPT.parent)
        _, entries, _ = MODULE.split_config((root / MODULE.CONFIG).read_text(encoding="utf-8"))
        self.assertEqual(MODULE.compare(entries, MODULE.findings(root, ruff=RUFF)), {"new": [], "stale": []})


if __name__ == "__main__":
    unittest.main()
