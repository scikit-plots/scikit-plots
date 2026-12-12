"""Tests for ``tools/maint_tools/check_install_overlap.py`` (no build, no Meson)."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "check_install_overlap.py"
_SPEC = importlib.util.spec_from_file_location("check_install_overlap", _PATH)
MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MODULE)

ROOT_BUILD = """\
project('demo')
# install_subdir('ignored', install_dir: py.get_install_dir() / 'scikitplot/x')
install_subdir(
  'scikitplot',
  install_dir: py.get_install_dir(),  # site-packages
  exclude_directories: ['js', 'skip/me'],
  exclude_files: ['keep_out.txt'],
)
subdir('scikitplot')
"""


class Repo:
    """A synthetic checkout with a root install of the whole package tree."""

    def __init__(self, root_build: str = ROOT_BUILD) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        # The checkout is one level down, so a path outside it stays inside
        # the temporary folder.
        self.outside = Path(self._tmp.name)
        self.root = self.outside / "repo"
        self.write("meson.build", root_build)
        self.write("scikitplot/meson.build", "subdir('pkg')\n")
        self.write("scikitplot/pkg/_static/a.css", "a")
        self.write("scikitplot/pkg/_static/sub/b.svg", "b")
        self.write("scikitplot/pkg/data.txt", "d")
        self.write("scikitplot/js/app.js", "j")
        self.write("scikitplot/skip/me/x.txt", "x")
        self.write("scikitplot/keep_out.txt", "k")

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def close(self) -> None:
        self._tmp.cleanup()


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = Repo()
        self.addCleanup(self.repo.close)

    def _check(self):
        return MODULE.check(self.repo.root)

    def test_a_subtree_installed_again_is_an_overlap(self) -> None:
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "install_subdir(\n  '_static',\n"
            "  install_dir: py.get_install_dir() / 'scikitplot/pkg'\n)\n",
        )
        got = self._check()
        self.assertFalse(got["ok"])
        (item,) = got["overlaps"]
        self.assertEqual((item["file"], item["line"], item["call"], item["count"]),
                         ("scikitplot/pkg/meson.build", 1, "install_subdir", 2))
        self.assertEqual(item["examples"][0], "scikitplot/pkg/_static/a.css")

    def test_install_data_and_install_sources_are_read(self) -> None:
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "install_data(['data.txt'], install_dir: py.get_install_dir() / 'scikitplot/pkg')\n"
            "py.install_sources(['data.txt'], subdir: 'scikitplot/pkg')\n",
        )
        got = self._check()
        self.assertEqual([i["call"] for i in got["overlaps"]], ["install_data", "py.install_sources"])

    def test_a_different_destination_is_not_an_overlap(self) -> None:
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "install_subdir('_static', install_dir: py.get_install_dir() / 'scikitplot/other')\n"
            "install_data(['data.txt'], install_dir: py.get_install_dir() / 'elsewhere')\n",
        )
        self.assertTrue(self._check()["ok"])

    def test_excluded_folders_and_files_are_not_overlaps(self) -> None:
        self.repo.write(
            "scikitplot/meson.build",
            "subdir('pkg')\n"
            "install_subdir('js', install_dir: py.get_install_dir() / 'scikitplot')\n"
            "install_subdir('skip/me', install_dir: py.get_install_dir() / 'scikitplot/skip')\n"
            "install_data(['keep_out.txt'], install_dir: py.get_install_dir() / 'scikitplot')\n",
        )
        got = self._check()
        self.assertEqual(got["overlaps"], [], got)
        # The same rules without the exclusions are overlaps.
        self.repo.write("meson.build", ROOT_BUILD.replace("'js', 'skip/me'", "").replace("'keep_out.txt'", ""))
        self.assertEqual(len(self._check()["overlaps"]), 3)

    def test_commented_rules_and_unreached_files_are_ignored(self) -> None:
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "# install_subdir('_static', install_dir: py.get_install_dir() / 'scikitplot/pkg')\n",
        )
        self.repo.write(
            "scikitplot/orphan/meson.build",
            "install_subdir('_static', install_dir: py.get_install_dir() / 'scikitplot/orphan')\n",
        )
        self.repo.write("scikitplot/orphan/_static/c.css", "c")
        got = self._check()
        self.assertTrue(got["ok"], got)
        self.assertEqual(got["inactive"], ["scikitplot/orphan/meson.build"])

    def test_a_hash_inside_a_string_is_not_a_comment(self) -> None:
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "message('#1 is not a comment')\n"
            "install_subdir('_static', install_dir: py.get_install_dir() / 'scikitplot/pkg')\n",
        )
        self.assertEqual(self._check()["overlaps"][0]["line"], 2)

    def test_an_unread_destination_is_reported_not_failed(self) -> None:
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "install_subdir('_static', install_dir: get_option('datadir') / 'x')\n",
        )
        got = self._check()
        self.assertTrue(got["ok"])
        self.assertEqual(got["unchecked"], [
            {"file": "scikitplot/pkg/meson.build", "line": 1, "call": "install_subdir"}])

    def test_no_whole_tree_rule_means_no_overlap(self) -> None:
        self.repo.write("meson.build", "project('demo')\nsubdir('scikitplot')\n")
        self.repo.write(
            "scikitplot/pkg/meson.build",
            "install_subdir('_static', install_dir: py.get_install_dir() / 'scikitplot/pkg')\n",
        )
        got = self._check()
        self.assertIsNone(got["tree"])
        self.assertTrue(got["ok"])

    def test_subdir_outside_the_checkout_is_not_followed(self) -> None:
        self.repo.write("scikitplot/meson.build", "subdir('../../outside')\nsubdir('pkg')\n")
        (self.repo.outside / "outside").mkdir()
        (self.repo.outside / "outside" / "meson.build").write_text(
            "install_subdir('x', install_dir: py.get_install_dir() / 'scikitplot')\n"
        )
        got = self._check()
        self.assertTrue(got["ok"])
        self.assertNotIn("outside", " ".join(got["inactive"]))


class HelperTests(unittest.TestCase):
    def test_install_dir_forms(self) -> None:
        self.assertEqual(MODULE.install_dir("py.get_install_dir()"), "")
        self.assertEqual(MODULE.install_dir("py.get_install_dir() / 'scikitplot/a/'"), "scikitplot/a")
        self.assertEqual(MODULE.install_dir("py.get_install_dir()\n   /   'x'"), "x")
        self.assertIsNone(MODULE.install_dir("get_option('datadir') / 'x'"))
        self.assertIsNone(MODULE.install_dir(None))

    def test_strip_comments_keeps_lines(self) -> None:
        text = "a('#x') # c\n# whole\nb()\n"
        self.assertEqual(MODULE.strip_comments(text), "a('#x') \n\nb()\n")


class CliTests(unittest.TestCase):
    def test_exit_status_json_and_refusal(self) -> None:
        repo = Repo()
        self.addCleanup(repo.close)
        repo.write(
            "scikitplot/pkg/meson.build",
            "install_subdir('_static', install_dir: py.get_install_dir() / 'scikitplot/pkg')\n",
        )
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(MODULE.main(["check", "--repo", str(repo.root)]), 1)
        self.assertIn("overlap   scikitplot/pkg/meson.build:1", out.getvalue())
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(MODULE.main(["check", "--repo", str(repo.root), "--json"]), 1)
        self.assertEqual(json.loads(out.getvalue())["overlaps"][0]["count"], 2)
        repo.write("scikitplot/pkg/meson.build", "\n")
        with redirect_stdout(StringIO()):
            self.assertEqual(MODULE.main(["check", "--repo", str(repo.root)]), 0)
        with tempfile.TemporaryDirectory() as empty, redirect_stderr(StringIO()) as err:
            self.assertEqual(MODULE.main(["check", "--repo", empty]), 2)
        self.assertIn("no scikit-plots checkout", err.getvalue())

    def test_the_repository_has_no_overlap(self) -> None:
        # The real checkout this test lives in.
        root = Path(__file__).resolve().parents[3]
        got = MODULE.check(root)
        self.assertEqual(got["overlaps"], [], got["overlaps"])


if __name__ == "__main__":
    unittest.main()
