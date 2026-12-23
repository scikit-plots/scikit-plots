# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for tools/maint_tools/docs_stack_status.py.

Every network read is replaced by recorded answers, so the tests need no
network, no token and no build.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "docs_stack_status.py"
SPEC = importlib.util.spec_from_file_location("docs_stack_status", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

MAIN = "a" * 40
OLD = "b" * 40
COMPARE = MODULE.GITHUB_API + "/repos/scikit-plots/scikit-plots/compare/"


def pushed(commit, branch="main"):
    """One commit of the published documentation."""
    return {"commit": {
        "message": f"Pushing the docs to dev/ for branch: {branch}, commit {commit}",
        "committer": {"date": "2026-12-22T15:53:34Z"},
    }}


def answers(learn=MAIN, template=MAIN, space=MAIN, docs=MAIN, space_extra=0, compare=None):
    """Recorded answers for one stack state."""
    data = {
        MODULE.GITHUB_API + "/repos/scikit-plots/scikit-plots/commits/main": {"sha": MAIN},
        MODULE.LEARN_LOCK: {"commit_hash": learn, "tree_hash": "1" * 64},
        MODULE.TEMPLATE_LOCK: {"source": {"commit": template, "ref": "main"}},
        MODULE.SPACE_COMMITS: (
            [{"id": "f" * 40, "title": "Update README.md", "message": ""}] * space_extra
            + [
                {
                    "id": "e" * 40,
                    "title": f"Deploy scikit-plots@{space[:12]}",
                    "message": f"scikit-plots commit {space}\nsite profiles sha256:x",
                }
            ]
        ),
        MODULE.SPACE_RUNTIME: {"stage": "RUNNING"},
        MODULE.DOCS_COMMITS: [pushed(docs)],
    }
    data.update(compare or {})
    return data


def missing(by, files=("README.md",)):
    """Compare answer: the reference has *by* commits the target lacks."""
    return {
        COMPARE + f"{OLD}...{MAIN}": {
            "status": "ahead", "ahead_by": by, "behind_by": 0,
            "files": [{"filename": f} for f in files],
        }
    }


EXT = "scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_static/x.js"
PROXY = "scikitplot/_externals/_sphinx_ext/_sphinx_ai_assistant/_hf_spaces_proxy/_space/_server.py"


def fetcher(data):
    def fetch(url):
        if url not in data:
            raise MODULE.StatusError(f"{url}: HTTP 404")
        value = data[url]
        if isinstance(value, Exception):
            raise value
        return value

    return fetch


def run(argv, data):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = MODULE.main(argv, fetch=fetcher(data))
    return code, out.getvalue(), err.getvalue()


class ReadersTests(unittest.TestCase):
    def test_all_aligned(self):
        rep = MODULE.report(fetcher(answers()), MAIN)
        self.assertEqual([r["name"] for r in rep["targets"]], ["learn", "template", "space", "docs"])
        self.assertTrue(all(r["aligned"] for r in rep["targets"]))
        self.assertEqual(rep["targets"][2]["detail"], "stage RUNNING")

    def test_behind_with_a_change_in_the_copied_folder_is_stale(self):
        data = answers(learn=OLD, compare=missing(3, files=("README.md", EXT)))
        learn = MODULE.report(fetcher(data), MAIN)["targets"][0]
        self.assertEqual((learn["relation"], learn["aligned"]), ("behind by 3", False))

    def test_behind_with_no_change_in_the_copied_folder_is_current(self):
        # The case that blocked deploys: main moved for an unrelated reason,
        # re-vendoring gives the same tree, the lock keeps the older commit.
        data = answers(learn=OLD, template=OLD, compare=missing(1, files=(".github/workflows/x.yml",)))
        rows = MODULE.report(fetcher(data), MAIN)["targets"]
        for row in rows[:2]:
            self.assertTrue(row["aligned"], row)
            self.assertEqual(
                row["relation"], "up to date (nothing it copies changed in the 1 commit(s) since)"
            )

    def test_each_target_watches_its_own_folder(self):
        # An extension change stales learn and the template, not the Space;
        # a proxy change stales the Space too.
        data = answers(learn=OLD, template=OLD, space=OLD, compare=missing(1, files=(EXT,)))
        aligned = {r["name"]: r["aligned"] for r in MODULE.report(fetcher(data), MAIN)["targets"]}
        self.assertEqual(aligned, {"learn": False, "template": False, "space": True, "docs": True})
        data = answers(learn=OLD, template=OLD, space=OLD, compare=missing(1, files=(PROXY,)))
        aligned = {r["name"]: r["aligned"] for r in MODULE.report(fetcher(data), MAIN)["targets"]}
        self.assertEqual(aligned, {"learn": False, "template": False, "space": False, "docs": True})

    def test_a_full_file_page_is_never_proof_of_no_change(self):
        files = [f"docs/f{i}.md" for i in range(MODULE.COMPARE_FILE_LIMIT)]
        data = answers(learn=OLD, compare=missing(400, files=files))
        learn = MODULE.report(fetcher(data), MAIN)["targets"][0]
        self.assertEqual((learn["relation"], learn["aligned"]), ("behind by 400", False))

    def test_a_compare_without_files_is_unknown(self):
        data = answers(learn=OLD, compare={
            COMPARE + f"{OLD}...{MAIN}": {"status": "ahead", "ahead_by": 1, "behind_by": 0},
        })
        self.assertEqual(MODULE.report(fetcher(data), MAIN)["targets"][0]["relation"], "unknown")

    def test_ahead_and_diverged_are_never_current(self):
        for status, expected in (
            ({"status": "behind", "ahead_by": 0, "behind_by": 2}, "ahead by 2"),
            ({"status": "diverged", "ahead_by": 5, "behind_by": 2}, "diverged (behind 5, ahead 2)"),
        ):
            data = answers(template=OLD, compare={COMPARE + f"{OLD}...{MAIN}": status})
            row = MODULE.report(fetcher(data), MAIN)["targets"][1]
            self.assertEqual((row["relation"], row["aligned"]), (expected, False))

    def test_space_reads_the_newest_deploy_and_counts_manual_commits_on_top(self):
        rep = MODULE.report(fetcher(answers(space_extra=2)), MAIN)
        space = rep["targets"][2]
        self.assertEqual(space["commit"], MAIN)
        self.assertIn("2 later commit(s) not from the deploy workflow", space["detail"])

    def test_space_deployed_by_hand_is_unknown(self):
        data = answers()
        data[MODULE.SPACE_COMMITS] = [{"id": "e" * 40, "title": "Upload folder", "message": ""}]
        space = MODULE.report(fetcher(data), MAIN)["targets"][2]
        self.assertEqual((space["commit"], space["relation"]), (None, "unknown"))
        self.assertIn("deployed by hand", space["detail"])

    def test_space_runtime_failure_does_not_hide_the_commit(self):
        data = answers()
        data[MODULE.SPACE_RUNTIME] = MODULE.StatusError("HTTP 401")
        space = MODULE.report(fetcher(data), MAIN)["targets"][2]
        self.assertTrue(space["aligned"])
        self.assertEqual(space["detail"], "stage unknown")

    def test_malformed_records_are_unknown_never_trusted(self):
        for target, url, value in (
            ("learn", MODULE.LEARN_LOCK, {"commit_hash": "main"}),
            ("learn", MODULE.LEARN_LOCK, {"commit_hash": "A" * 40}),
            ("learn", MODULE.LEARN_LOCK, ["not", "an", "object"]),
            ("template", MODULE.TEMPLATE_LOCK, {"source": {"commit": "../../x"}}),
            ("template", MODULE.TEMPLATE_LOCK, {}),
            ("space", MODULE.SPACE_COMMITS, {"not": "a list"}),
            ("docs", MODULE.DOCS_COMMITS, {"not": "a list"}),
            ("docs", MODULE.DOCS_COMMITS, [{"commit": None}, "x"]),
            ("docs", MODULE.DOCS_COMMITS, [pushed("main")]),
        ):
            data = answers()
            data[url] = value
            row = {r["name"]: r for r in MODULE.report(fetcher(data), MAIN)["targets"]}[target]
            self.assertEqual(row["relation"], "unknown", (target, value))
            self.assertFalse(row["aligned"])

    def test_deploy_commit_without_full_sha_is_unknown(self):
        data = answers()
        data[MODULE.SPACE_COMMITS] = [{"id": "e" * 40, "title": f"Deploy scikit-plots@{MAIN[:12]}", "message": ""}]
        self.assertEqual(MODULE.report(fetcher(data), MAIN)["targets"][2]["relation"], "unknown")

    def test_unreadable_target_is_unknown(self):
        data = answers()
        del data[MODULE.LEARN_LOCK]
        learn = MODULE.report(fetcher(data), MAIN)["targets"][0]
        self.assertEqual((learn["commit"], learn["relation"]), (None, "unknown"))
        self.assertIn("HTTP 404", learn["detail"])


class MainDocumentationTests(unittest.TestCase):
    """The one target that nothing rebuilds by itself."""

    def row(self, data):
        return MODULE.report(fetcher(data), MAIN)["targets"][3]

    def test_an_old_build_is_stale_and_says_since_when(self):
        for changed in (EXT, "docs/source/conf.py"):
            row = self.row(answers(docs=OLD, compare=missing(62, files=(changed,))))
            self.assertEqual((row["relation"], row["aligned"]), ("behind by 62", False))
            self.assertEqual(row["detail"], "published 2026-12-22")

    def test_a_change_elsewhere_does_not_matter(self):
        self.assertTrue(self.row(answers(docs=OLD, compare=missing(2, files=("docs/source/index.rst",))))["aligned"])

    def test_builds_of_other_branches_are_passed_over(self):
        data = answers()
        data[MODULE.DOCS_COMMITS] = [pushed(OLD, "0.4.X"), pushed(MAIN)]
        self.assertEqual(self.row(data)["commit"], MAIN)

    def test_no_build_of_main_is_unknown(self):
        data = answers()
        data[MODULE.DOCS_COMMITS] = [{"commit": {"message": "Update CNAME"}}]
        row = self.row(data)
        self.assertEqual((row["commit"], row["relation"]), (None, "unknown"))
        self.assertIn("no build of main", row["detail"])

    def test_it_never_blocks_a_deploy_of_the_space(self):
        data = answers(docs=OLD, compare=missing(1, files=(EXT,)))
        self.assertEqual(run(["--require-aligned", "--targets", "learn,template,space"], data)[0], 0)

    def test_the_table_says_how_to_rebuild_it(self):
        (step,) = MODULE.next_steps(
            MODULE.report(fetcher(answers(docs=OLD, compare=missing(1, files=(EXT,)))), MAIN))
        self.assertIn("run_docs_build", step)
        self.assertIn(MODULE.DOCS_PIPELINE, step)


class ReferenceTests(unittest.TestCase):
    def test_full_sha_is_used_as_is_without_a_request(self):
        self.assertEqual(MODULE.resolve_reference(fetcher({}), MAIN), MAIN)

    def test_branch_is_resolved(self):
        self.assertEqual(MODULE.resolve_reference(fetcher(answers()), "main"), MAIN)

    def test_bad_names_are_refused_before_any_request(self):
        for bad in ("../x", "a..b", "$(id)", "", "-x"):
            with self.assertRaises(MODULE.StatusError):
                MODULE.resolve_reference(fetcher({}), bad)


class HeaderTests(unittest.TestCase):
    def test_token_goes_to_the_github_api_only(self):
        self.assertIn("Authorization", MODULE._headers(MODULE.GITHUB_API + "/x", "t"))
        for url in (MODULE.SPACE_COMMITS, MODULE.LEARN_LOCK, "https://api.github.com.evil.test/x"):
            self.assertNotIn("Authorization", MODULE._headers(url, "t"), url)

    def test_non_https_is_refused(self):
        with self.assertRaises(MODULE.StatusError):
            MODULE.fetch_json("http://api.github.com/x")


class CliTests(unittest.TestCase):
    def test_table_and_json(self):
        code, out, _ = run([], answers())
        self.assertEqual(code, 0)
        self.assertIn(f"scikit-plots `{MAIN[:12]}`", out)
        self.assertEqual(out.count("OK identical"), 4)
        code, out, _ = run(["--json"], answers())
        self.assertEqual(json.loads(out)["reference"], MAIN)

    def test_require_aligned_gate(self):
        data = answers(template=OLD, compare=missing(1, files=(EXT,)))
        code, _, err = run(["--require-aligned"], data)
        self.assertEqual(code, 1)
        self.assertIn("template (behind by 1)", err)
        # The Space is not required by default: a stale Space does not block.
        data = answers(space=OLD, compare=missing(1, files=(PROXY,)))
        self.assertEqual(run(["--require-aligned"], data)[0], 0)
        self.assertEqual(run(["--require-aligned", "--targets", "learn,template,space"], data)[0], 1)

    def test_require_aligned_fails_closed_on_unknown(self):
        data = answers()
        del data[MODULE.TEMPLATE_LOCK]
        self.assertEqual(run(["--require-aligned"], data)[0], 1)

    def test_unknown_target_name_is_a_usage_error(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            MODULE.main(["--targets", "learn,website"], fetch=fetcher(answers()))
        self.assertEqual(ctx.exception.code, 2)

    def test_unresolvable_reference_exits_1(self):
        code, _, err = run(["--commit", "no-such-branch"], answers())
        self.assertEqual(code, 1)
        self.assertIn("HTTP 404", err)

    def test_summary_is_appended(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            path.write_text("before\n", encoding="utf-8")
            run(["--summary", str(path)], answers())
            text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("before\n"))
        self.assertIn("| target | scikit-plots commit | relation | detail |", text)

    def test_output_is_ascii(self):
        _, out, _ = run([], answers(learn=OLD, compare=missing(1, files=(EXT,))))
        out.encode("ascii")



class DeployCallPassesTheSpaceToken(unittest.TestCase):
    """The docs stack's deploy job must hand the Space token to the deploy workflow.

    A called workflow sees only the secrets it declares under
    ``on.workflow_call.secrets``; an undeclared one is empty even when the job
    has the environment that holds it (this broke run 50896211391).
    """

    WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"

    def test_the_deploy_workflow_declares_the_token_for_callers(self):
        text = (self.WORKFLOWS / "ci_hf_space_deploy.yml").read_text(encoding="utf-8")
        call = text.split("  workflow_call:", 1)[1].split("  workflow_dispatch:", 1)[0]
        self.assertRegex(call, r"\n    secrets:\n(?:\s*#.*\n)*      HF_SPACE_TOKEN:\n")
        self.assertIn("environment: hf-space", text)
        self.assertIn("${{ secrets.HF_SPACE_TOKEN }}", text)

    def test_the_docs_stack_passes_it_by_name(self):
        text = (self.WORKFLOWS / "ci_docs_stack.yml").read_text(encoding="utf-8")
        call = text.split("uses: $/.github/workflows/ci_hf_space_deploy.yml", 1)[1]
        call = call.split("\n  verify:", 1)[0]
        self.assertIn("    secrets:\n      HF_SPACE_TOKEN: ${{ secrets.HF_SPACE_TOKEN }}", call)
        self.assertNotIn("secrets: inherit", text)


class DeploySaysWhatItDid(unittest.TestCase):
    """A deploy of the same files makes no commit, and the run must say so.

    Two green runs said "Deployed" on 2026-12-23 while the Space kept its commit
    of the day before, which looked like a failed update.
    """

    WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "ci_hf_space_deploy.yml"
    HUB = textwrap.dedent("""
        import enum, io, os, urllib.request
        from types import SimpleNamespace as N
        SpaceStage = enum.Enum("SpaceStage", "BUILD_ERROR RUNTIME_ERROR CONFIG_ERROR NO_APP_FILE STOPPED PAUSED RUNNING")
        urllib.request.urlopen = lambda *a, **k: type("R", (io.BytesIO,), {"status": 200})(b"{}")
        class HfApi:
            def __init__(self, token): pass
            def space_info(self, space): return N(sha="b" * 40, host="https://space.test")
            def upload_folder(self, **k): return N(oid=os.environ["AFTER"], commit_url="https://hub.test/c")
            def get_space_runtime(self, space): return N(stage=SpaceStage.RUNNING, raw={"sha": os.environ["AFTER"]})
    """)

    def deploy(self, after):
        text = self.WORKFLOW.read_text(encoding="utf-8")
        script = textwrap.dedent(text.split("python - <<'PY'\n", 1)[1].split("\n          PY", 1)[0])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "huggingface_hub.py").write_text(self.HUB, encoding="utf-8")
            summary = Path(folder) / "summary.md"
            done = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, check=False, cwd=folder,
                env={**os.environ, "PYTHONPATH": folder, "AFTER": after, "HF_TOKEN": "x", "SPACE": "a/b", "COMMIT": MAIN,
                     "FINGERPRINT": "sha256:x", "RUNNER_TEMP": folder, "GITHUB_STEP_SUMMARY": str(summary)},
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout, summary.read_text(encoding="utf-8")

    def test_new_files_are_a_deploy(self):
        log, summary = self.deploy("c" * 40)
        self.assertIn("uploaded: https://hub.test/c", log)
        self.assertNotIn("::notice", log)
        self.assertTrue(summary.startswith("### Deployed\n\n- Space commit: https://hub.test/c\n"), summary)

    def test_the_same_files_are_not_called_a_deploy(self):
        log, summary = self.deploy("b" * 40)
        self.assertIn("::notice title=Nothing to upload::", log)
        self.assertNotIn("uploaded:", log)
        self.assertTrue(summary.startswith("### Already up to date, nothing was uploaded\n"), summary)
        self.assertIn("\n\n- Space commit: https://hub.test/c\n", summary)


class NextStepsTests(unittest.TestCase):
    """The table tells the reader what to do, in the order it must happen."""

    def steps(self, **state):
        return MODULE.next_steps(MODULE.report(fetcher(answers(**state)), MAIN))

    def test_a_current_stack_needs_nothing(self):
        self.assertEqual(self.steps(), [])
        self.assertNotIn("Next", MODULE.markdown(MODULE.report(fetcher(answers()), MAIN)))

    def test_downstream_first_then_the_space(self):
        steps = self.steps(
            learn=OLD, template=OLD, space=OLD, compare=missing(2, files=(EXT, PROXY))
        )
        self.assertEqual(len(steps), 2)
        self.assertIn("learn/actions/workflows/vendor-update.yml", steps[0])
        self.assertIn("sphinx-ai-learn-template/actions/workflows/vendor-upstream.yml", steps[0])
        self.assertIn(MAIN, steps[0])
        self.assertTrue(steps[1].startswith("After those merges, run `deploy`"))

    def test_only_the_stale_repository_is_named(self):
        (step,) = self.steps(template=OLD, compare=missing(1, files=(EXT,)))
        self.assertNotIn("vendor-update.yml", step)
        self.assertIn("vendor-upstream.yml", step)

    def test_a_stale_space_alone_only_needs_a_deploy(self):
        self.assertEqual(
            self.steps(space=OLD, compare=missing(1, files=(PROXY,))),
            ["Run `deploy` here to update the Space."],
        )

    def test_an_unreadable_target_is_not_called_stale(self):
        data = answers()
        del data[MODULE.LEARN_LOCK]
        steps = MODULE.next_steps(MODULE.report(fetcher(data), MAIN))
        self.assertEqual(steps, ["Could not read: learn. Run `status` again."])


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class ProposeSetupCheckTests(unittest.TestCase):
    """`propose` without its GitHub App says what is missing and what to do instead."""

    WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "ci_docs_stack.yml"

    def run_step(self, client_id, has_key):
        text = self.WORKFLOW.read_text(encoding="utf-8")
        step = text.split('- name: "\U0001f9fe The GitHub App is configured"', 1)[1]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n\n      - name:", 1)[0])
        with tempfile.TemporaryDirectory() as folder:
            summary = Path(folder) / "summary.md"
            summary.touch()
            done = subprocess.run(
                ["bash", "-c", script], capture_output=True, text=True, check=False,
                env={"PATH": os.environ["PATH"], "CLIENT_ID": client_id, "HAS_KEY": has_key,
                     "GITHUB_SHA": MAIN, "GITHUB_STEP_SUMMARY": str(summary)},
            )
            return done.returncode, done.stdout + done.stderr, summary.read_text(encoding="utf-8")

    def test_configured_is_silent(self):
        self.assertEqual(self.run_step("Iv1.x", "true"), (0, "", ""))

    def test_each_missing_value_is_named_and_the_manual_way_is_linked(self):
        for client_id, has_key, named, not_named in (
            ("", "true", "DOCS_STACK_APP_CLIENT_ID", "DOCS_STACK_APP_PRIVATE_KEY"),
            ("Iv1.x", "false", "DOCS_STACK_APP_PRIVATE_KEY", "DOCS_STACK_APP_CLIENT_ID"),
        ):
            with self.subTest(missing=named):
                code, log, summary = self.run_step(client_id, has_key)
                self.assertEqual(code, 1)
                self.assertIn("::error title=propose is not set up::", log)
                for text in (log, summary):
                    self.assertIn(named, text)
                    self.assertNotIn(not_named, text)
                for link in MODULE._UPDATE.values():
                    self.assertIn(link, summary)
                self.assertIn(MAIN, summary)

    def test_the_check_runs_before_the_token_and_never_holds_the_key(self):
        job = self.WORKFLOW.read_text(encoding="utf-8").split("\n  propose:", 1)[1].split("\n  deploy:", 1)[0]
        self.assertLess(job.index("The GitHub App is configured"), job.index("create-github-app-token"))
        self.assertEqual(job.count("secrets.DOCS_STACK_APP_PRIVATE_KEY }}"), 1)
        self.assertIn("HAS_KEY: ${{ secrets.DOCS_STACK_APP_PRIVATE_KEY != '' }}", job)


if __name__ == "__main__":
    unittest.main()
