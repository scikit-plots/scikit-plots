# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for what one click on ``ci_docs_stack.yml`` starts.

The conditions are read from the workflow file and evaluated, with the answers
of ``docs_stack_status.py`` for recorded states, so a test names a click and a
state and gets the jobs that run. No network, no token, no build.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = (ROOT / ".github" / "workflows" / "ci_docs_stack.yml").read_text(encoding="utf-8")
SPEC = importlib.util.spec_from_file_location(
    "docs_stack_status_one_click", ROOT / "tools" / "maint_tools" / "docs_stack_status.py")
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

MAIN, OLD, NEW = "a" * 40, "b" * 40, "c" * 40
EXT = "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_static/x.js"
PROXY = "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_space/_server.py"


def tool(argv, learn=MAIN, template=MAIN, space=MAIN):
    """Run the tool on one state; ``None`` is a record that cannot be read. Exit code, table, outputs."""
    compare = f"{MODULE.GITHUB_API}/repos/{MODULE.UPSTREAM}/compare/"
    data = {
        MODULE.LEARN_LOCK: {"commit_hash": learn},
        MODULE.TEMPLATE_LOCK: {"source": {"commit": template}},
        MODULE.SPACE_COMMITS: [{"title": f"Deploy scikit-plots@{(space or MAIN)[:12]}",
                                "message": f"scikit-plots commit {space}"}],
        MODULE.SPACE_RUNTIME: {"stage": "RUNNING"},
        MODULE.DOCS_COMMITS: [{"commit": {"message": f"Pushing the docs to dev/ for branch: main, commit {MAIN}"}}],
        # OLD lacks a change of everything; NEW has two commits that MAIN has not.
        f"{compare}{OLD}...{MAIN}": {"status": "ahead", "ahead_by": 3, "behind_by": 0,
                                     "files": [{"filename": EXT}, {"filename": PROXY}]},
        f"{compare}{NEW}...{MAIN}": {"status": "behind", "ahead_by": 0, "behind_by": 2},
    }

    def fetch(url):
        if url not in data:
            raise MODULE.StatusError(f"{url}: HTTP 404")
        return data[url]

    with tempfile.TemporaryDirectory() as folder:
        output, table = Path(folder) / "output", io.StringIO()
        output.write_text("before=1\n", encoding="utf-8")
        with redirect_stdout(table), redirect_stderr(io.StringIO()):
            code = MODULE.main(["--commit", MAIN, "--github-output", str(output), *argv], fetch=fetch)
        lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "before=1", "the file of the runner is appended to"
    return code, table.getvalue(), dict(line.split("=", 1) for line in lines[1:])


def evaluate(expression, context):
    """Evaluate the part of the workflow language that this file uses; a missing value is empty."""
    def value(node):
        if isinstance(node, ast.BoolOp):
            result = None
            for part in node.values:  # as in the workflow language, a value comes back
                result = value(part)
                if bool(result) is isinstance(node.op, ast.Or):
                    break
            return result
        if isinstance(node, ast.Compare):
            same = value(node.left) == value(node.comparators[0])
            return same if isinstance(node.ops[0], ast.Eq) else not same
        return node.value if isinstance(node, ast.Constant) else context.get(dotted(node), "")

    def dotted(node):
        return node.id if isinstance(node, ast.Name) else f"{dotted(node.value)}.{node.attr}"

    python = " ".join(expression.replace("&&", " and ").replace("||", " or ").split())
    return value(ast.parse(python, mode="eval").body)


def job(name):
    return re.split(r"\n  \w+:\n", WORKFLOW.split(f"\n  {name}:\n", 1)[1], maxsplit=1)[0]


def condition(name):
    text = job(name).split("    if: ", 1)[1]
    return re.split(r"\n    \w", text, maxsplit=1)[0].replace(">-", "", 1)


def click(action="status", box=True, event="workflow_dispatch", ref="refs/heads/main", auto="true", **state):
    """The jobs that run, in order, and the table of the first one."""
    context = {"github.repository": MODULE.UPSTREAM, "github.ref": ref, "github.event_name": event,
               "vars.DOCS_STACK_AUTO_PROPOSE": auto}
    if event == "workflow_dispatch":
        context.update({"inputs.action": action, "inputs.update_space": box})
    if not evaluate(condition("status"), context):
        return [], ""
    flags = [evaluate(re.search(rf"          {name}: \$\{{\{{ (.+) \}}\}}", job("status")).group(1), context)
             for name in ("GATE", "UPDATE")]
    code, table, outputs = tool([flag for flag in flags if flag], **state)
    jobs = ["status"]
    if code == 0:
        context.update({f"needs.status.outputs.{name}": text for name, text in outputs.items()})
        jobs += [name for name in ("propose", "deploy") if evaluate(condition(name), context)]
    return jobs, table


class OneClickTests(unittest.TestCase):
    """What you click, how things stand, and what runs."""

    def runs(self, *jobs, **how):
        got, table = click(**how)
        self.assertEqual(got, ["status", *jobs], how)
        return table

    def test_status_updates_a_space_that_is_behind(self):
        table = self.runs("deploy", space=OLD)
        self.assertIn("1. The Space is behind: this run updates it now.\n", table)

    def test_propose_goes_on_to_the_space_when_both_sites_are_current(self):
        """The click of 2026-12-25 that asked both sites for nothing."""
        self.runs("deploy", action="propose", space=OLD)

    def test_nothing_runs_when_everything_is_current(self):
        for action in ("status", "propose"):
            self.assertNotIn("Next", self.runs(action=action))

    def test_without_the_tick_it_only_looks(self):
        for action in ("status", "propose"):
            table = self.runs(action=action, box=False, space=OLD)
            self.assertIn("1. Run `deploy` here to update the Space.\n", table)

    def test_only_the_site_that_is_not_current_is_asked(self):
        for state, sites in (({}, ""), ({"learn": OLD}, "learn"), ({"template": OLD}, "template"),
                             ({"learn": None, "template": OLD}, "learn template")):
            self.assertEqual(tool([], **state)[2], {"propose": sites, "update_space": "false"})

    def test_the_space_waits_for_the_sites(self):
        for state in ({"learn": OLD}, {"template": OLD}, {"learn": OLD, "template": OLD}, {"learn": None}, {"template": NEW}):
            self.runs(space=OLD, **state)
            self.runs("propose", action="propose", space=OLD, **state)

    def test_a_space_that_is_not_known_to_be_behind_is_left_alone(self):
        self.assertIn("Could not read: space.", self.runs(space=None))
        table = self.runs(space=NEW)  # for example an old run that is started again
        self.assertIn("1. The Space runs a commit that is not older than this one (ahead by 2). Only `deploy` replaces it.", table)

    def test_deploy_needs_the_sites_and_nothing_else(self):
        for space in (MAIN, OLD, NEW, None):
            for box in (True, False):
                self.runs("deploy", action="deploy", box=box, space=space)
        self.runs(action="deploy", space=OLD, learn=OLD)

    def test_a_run_without_a_click_never_deploys(self):
        for event in ("schedule", "push"):
            self.assertIn("Run `deploy` here", self.runs(event=event, space=OLD))
        self.runs("propose", event="push", learn=OLD, space=OLD)
        self.runs(event="push", auto="", learn=OLD, space=OLD)
        self.runs(event="schedule", learn=OLD, space=OLD)

    def test_another_branch_runs_nothing(self):
        for action in ("status", "propose", "deploy"):
            self.assertEqual(click(action, ref="refs/heads/x", space=OLD), ([], ""))


class WorkflowTextTests(unittest.TestCase):
    def test_the_box_is_on_by_default(self):
        box = WORKFLOW.split("      update_space:\n", 1)[1].split("\n  schedule:", 1)[0]
        self.assertIn("        type: boolean\n        default: true", box)

    def test_the_answers_reach_the_other_jobs(self):
        for name in tool([])[2]:
            self.assertIn(f"      {name}: ${{{{ steps.compare.outputs.{name} }}}}\n", job("status"))
        self.assertIn("        id: compare\n", job("status"))
        self.assertIn('--github-output "${GITHUB_OUTPUT}"', job("status"))
        self.assertIn("${GATE} ${UPDATE}\n", job("status"))


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class AskTests(unittest.TestCase):
    """The step that starts the workflows of the sites, with a ``gh`` that only writes down."""

    def ask(self, sites):
        step = job("propose").split("Start their one-click workflows at this commit", 1)[1]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1])
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            gh = folder / "gh"
            gh.write_text('#!/bin/sh\necho "$*" >> "$CALLS"\necho https://run.test\n', encoding="utf-8")
            gh.chmod(0o755)
            calls, summary = folder / "calls", folder / "summary.md"
            calls.touch()
            done = subprocess.run(
                ["bash", "-c", script], capture_output=True, text=True, check=False,
                env={"PATH": f"{folder}{os.pathsep}{os.environ['PATH']}", "CALLS": str(calls), "SITES": sites,
                     "GITHUB_SHA": MAIN, "GITHUB_STEP_SUMMARY": str(summary)})
            asked = re.findall(r"--method POST repos/scikit-plots/(\S+)/dispatches (.*)", calls.read_text(encoding="utf-8"))
            return done, asked, summary.read_text(encoding="utf-8") if summary.exists() else ""

    def test_only_the_named_sites_are_asked(self):
        learn = "learn/actions/workflows/vendor-update.yml"
        template = "sphinx-ai-learn-template/actions/workflows/vendor-upstream.yml"
        for sites, expected in (("learn template", [learn, template]), ("learn", [learn]), ("template", [template])):
            with self.subTest(sites=sites):
                done, asked, summary = self.ask(sites)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(asked, [(site, f"-f ref=main -f inputs[ref]={MAIN}") for site in expected])
                self.assertEqual(summary.count("https://run.test"), len(expected))

    def test_an_unknown_site_is_refused(self):
        done, asked, _ = self.ask("learn elsewhere")
        self.assertEqual((done.returncode, asked), (1, []))


if __name__ == "__main__":
    unittest.main()
