# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for ``pr_labeler.cjs``: its Node suite, and its preview command run
against a stand-in ``gh``.

``pr_labeler.cjs`` is the script .github/workflows/pr_labeler.yml runs on
``workflow_run``. Such a workflow runs only from the default branch, so these
tests are what checks it before a merge. Standard library only; skipped when
Node is not installed (GitHub's runners have it).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "pr_labeler.cjs"
SUITE = HERE / "pr_labeler.test.cjs"
NODE = shutil.which("node")

SHA = "a" * 40

#: ``gh api`` stand-in: answers from FAKE_GH_ROUTES, logs each call to FAKE_GH_LOG.
FAKE_GH = textwrap.dedent(
    """\
    import json, os, sys
    args = sys.argv[1:]
    with open(os.environ["FAKE_GH_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(args) + "\\n")
    if args[:3] != ["api", "--method", "GET"]:
        sys.stderr.write("unexpected gh call: %r\\n" % (args,))
        sys.exit(9)
    routes = json.load(open(os.environ["FAKE_GH_ROUTES"], encoding="utf-8"))
    route = args[3]
    if route not in routes:
        sys.stderr.write("gh: Not Found (HTTP 404)\\n")
        sys.exit(1)
    data = routes[route]
    json.dump([data] if "--slurp" in args else data, sys.stdout)
    """
)


@unittest.skipUnless(NODE, "node is not installed")
class NodeSuiteTests(unittest.TestCase):
    def test_suite_passes(self):
        result = subprocess.run(  # noqa: S603
            # TAP output is the same on every Node version; the default
            # reporter depends on the version and on whether stdout is a tty.
            [NODE, "--test", "--test-reporter=tap", str(SUITE)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:])
        self.assertIn("# fail 0", result.stdout)


@unittest.skipUnless(NODE, "node is not installed")
@unittest.skipIf(os.name == "nt", "the stand-in gh is a script with a shebang")
class PreviewCommandTests(unittest.TestCase):
    """``node pr_labeler.cjs N`` with a stand-in ``gh`` first on PATH."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        gh = root / "bin" / "gh"
        gh.parent.mkdir()
        gh.write_text(f"#!{sys.executable}\n{FAKE_GH}", encoding="utf-8")
        gh.chmod(0o755)
        self.routes = root / "routes.json"
        self.log = root / "calls.jsonl"
        self.env = dict(
            os.environ,
            PATH=str(gh.parent) + os.pathsep + os.environ.get("PATH", ""),
            FAKE_GH_ROUTES=str(self.routes),
            FAKE_GH_LOG=str(self.log),
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_preview(self, routes, *args):
        self.routes.write_text(json.dumps(routes), encoding="utf-8")
        return subprocess.run(  # noqa: S603
            [NODE, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=120,
            env=self.env,
            check=False,
        )

    def calls(self):
        if not self.log.is_file():
            return []
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def test_fork_pull_request_report(self):
        pull = {
            "number": 12,
            "state": "open",
            "draft": False,
            "body": "text",
            "head": {"ref": "fix/a&b", "sha": SHA, "repo": {"full_name": "Someone/r", "owner": {"login": "Someone"}}},
        }
        routes = {
            "repos/o/r/pulls/12": pull,
            "repos/o/r/pulls": [{"number": 12, "head": {"sha": SHA, "repo": {"full_name": "Someone/r"}}}],
            "repos/o/r/issues/12/comments": [
                {"user": {"login": "github-actions[bot]"}, "body": "## Maintainer's Pull Request Review Checklist"},
            ],
        }
        result = self.run_preview(routes, "12", "--repo", "o/r", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["found"], [12])
        self.assertEqual(report["comments"], {"12": {"posted": [], "present": ["reviewer checklist"]}})
        self.assertEqual(report["head"], "Someone/r:fix/a&b")
        calls = self.calls()
        # Every call is a GET; the branch reaches gh as one argument, unquoted.
        self.assertTrue(all(call[:3] == ["api", "--method", "GET"] for call in calls), calls)
        listing = [call for call in calls if call[3] == "repos/o/r/pulls"]
        self.assertEqual(len(listing), 1)
        self.assertIn("head=Someone:fix/a&b", listing[0])
        self.assertIn("state=open", listing[0])
        self.assertIn("--paginate", listing[0])

    def test_text_report_and_errors(self):
        result = self.run_preview({}, "5", "--repo", "o/r")
        self.assertEqual(result.returncode, 1)
        self.assertIn("HTTP 404", result.stderr)
        before = len(self.calls())
        result = self.run_preview({}, "five")
        self.assertEqual(result.returncode, 2)
        self.assertTrue(result.stderr.startswith("usage: "), result.stderr)
        self.assertEqual(len(self.calls()), before, "a usage error must not call gh")

    def test_gh_missing(self):
        env = dict(self.env, PATH=str(Path(self.tmp.name) / "empty"))
        self.routes.write_text("{}", encoding="utf-8")
        result = subprocess.run(  # noqa: S603
            [NODE, str(SCRIPT), "5"],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("gh could not be run", result.stderr)


if __name__ == "__main__":
    unittest.main()
