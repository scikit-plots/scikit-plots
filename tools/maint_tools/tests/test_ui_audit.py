# SPDX-License-Identifier: BSD-3-Clause
"""Tests for tools/maint_tools/ui_audit.py; no network and no browser."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("ui_audit", ROOT / "tools" / "maint_tools" / "ui_audit.py")
assert SPEC is not None and SPEC.loader is not None
UA = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = UA
SPEC.loader.exec_module(UA)

OLD, NEW = "a" * 40, "b" * 40
RECORD = f"""# UI audit: demo

- Commit: `{OLD}`
- Sites and windows: main / desktop, phone
- Controls: 3 in the code, 2 used

| Control | Result |
|---|---|
| Send | ok |
| Save | `_sphinx_demo/save-is-lost.md` |
| Record | not tested: needs a microphone |
"""


def area(name):
    return {"id": name, "about": "x", "owner": "_sphinx_demo", "sources": ["_sphinx_demo"]}


class Repository(unittest.TestCase):
    """What is committed is valid."""

    def test_areas_records_and_prompt(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(UA.main(["check"]), 0)

    def test_a_prompt_without_a_new_area_is_out_of_date(self):
        areas = [*UA.load_areas(), area("new-area")]
        err = io.StringIO()
        with mock.patch.object(UA, "load_areas", lambda: areas), contextlib.redirect_stderr(err):
            self.assertEqual(UA.main(["check"]), 1)
        self.assertIn("out of date", err.getvalue())

    def test_every_extension_that_readers_can_press_has_an_area(self):
        sites = json.loads((ROOT / "tools/maint_tools/docs_stack_ui_data/sites.json").read_text(encoding="utf-8"))
        pressed = {name for name, row in sites["extensions"].items() if row["surface"]}
        self.assertLessEqual(pressed, {row["owner"] for row in UA.load_areas()})


class Records(unittest.TestCase):
    """A record says what was tested and how it went."""

    def test_a_complete_one(self):
        found = UA.read_record(RECORD, "demo")
        self.assertEqual((found["commit"], len(found["results"])), (OLD, 3))

    def test_mistakes_are_named(self):
        for old, new, words in (
            ("audit: demo", "audit: other", "first line"),
            (OLD, OLD[:12], "full commit"),
            ("- Sites and windows: main / desktop, phone\n", "", "Sites and windows"),
            ("3 in the code, 2 used", "3 in the code, 3 used", "the table has 3, 2 used"),
            ("3 in the code, 2 used", "many", "Controls"),
            ("| Send | ok |", "| Send | looks fine |", "Send: result 'looks fine'"),
            ("not tested: needs a microphone", "not tested", "not tested: <reason>"),
        ):
            with self.subTest(new=new), self.assertRaises(UA.AuditError) as caught:
                UA.read_record(RECORD.replace(old, new), "demo")
            self.assertIn(words, str(caught.exception))

    def test_suggestions_have_a_source_and_are_few(self):
        good = RECORD + "\n## Suggestions\n\n- One menu, not three: 58 buttons.\n  Source: UI_DESIGN.md, rule 3\n"
        self.assertEqual(len(UA.read_record(good, "demo")["suggestions"]), 1)
        self.assertEqual(UA.read_record(RECORD, "demo")["suggestions"], [])
        for text, words in (("- Nicer colors\n", "without 'Source: ...': Nicer colors"),
                            ("- A. Source: B\n" * (UA.MOST_IDEAS + 1), "keep the best")):
            with self.subTest(words=words), self.assertRaises(UA.AuditError) as caught:
                UA.read_record(f"{RECORD}\n## Suggestions\n\n{text}", "demo")
            self.assertIn(words, str(caught.exception))

    def test_an_empty_table_is_no_audit(self):
        text = "\n".join(line for line in RECORD.splitlines() if "ok" not in line and "`_s" not in line
                         and "not tested" not in line).replace("3 in the code, 2", "0 in the code, 0")
        with self.assertRaisesRegex(UA.AuditError, "has no row"):
            UA.read_record(text, "demo")

    def test_a_record_of_an_unknown_area_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / UA.RECORDS).mkdir(parents=True)
            (root / UA.RECORDS / "README.md").write_text("text", encoding="utf-8")
            self.assertEqual(UA.records([area("demo")], root), {})
            (root / UA.RECORDS / "demo.md").write_text(RECORD, encoding="utf-8")
            self.assertEqual(set(UA.records([area("demo")], root)), {"demo"})
            with self.assertRaisesRegex(UA.AuditError, "no such area"):
                UA.records([area("else")], root)


class Plan(unittest.TestCase):
    """Everybody gets the same order, and nobody the same area."""

    def slots(self, names, done=(), claimed=(), changed=None):
        rows = UA.plan([area(n) for n in names], {n: {"commit": OLD, "results": []} for n in done},
                       dict(claimed), lambda row, _commit: (changed or {})[row["id"]])
        return [row["id"] for row in rows if row["slot"]], {row["id"]: row for row in rows}

    def test_never_audited_first_then_what_changed_most(self):
        free, rows = self.slots("abcdef", done="bcde", changed={"b": 2, "c": 9, "d": 0, "e": None})
        self.assertEqual(free, ["a", "f", "e", "c", "b"])
        self.assertEqual([rows[n]["slot"] for n in "afecb"], [1, 2, 3, 4, 5])
        self.assertEqual((rows["d"]["state"], rows["d"]["slot"]), ("current", None))

    def test_a_claimed_area_is_not_offered(self):
        free, rows = self.slots("abc", claimed={"a": 7}.items())
        self.assertEqual((free, rows["a"]["claimed_by"]), (["b", "c"], 7))

    def test_the_first_claim_counts_and_other_titles_claim_nothing(self):
        self.assertEqual(UA.claims([
            {"number": 9, "title": "UI audit: demo"}, {"number": 7, "title": " UI audit: demo "},
            {"number": 3, "title": "fix: UI audit: demo"}, {"number": 4, "title": "UI audit: Demo!"},
        ]), {"demo": 7})

    def test_only_a_member_holds_an_area(self):
        mine = {"number": 5, "title": "UI audit: demo", "member": True}
        for said, held in (({"member": True}, True), ({}, True), ({"member": False}, False), ({"member": None}, False)):
            with self.subTest(said=said):
                pull = {"number": 3, "title": "UI audit: demo", **said}
                self.assertEqual(UA.claims([pull]), {"demo": 3} if held else {})
                self.assertEqual(UA.claims([pull, mine]), {"demo": 3 if held else 5})

    def test_github_is_asked_who_opened_a_pull_request(self):
        rows = [{"number": number, "title": "UI audit: demo", "author_association": word, "user": {"type": "User"},
                 "head": {"repo": {"full_name": branch}}}
                for number, word, branch in ((3, "NONE", "x/r"), (4, "CONTRIBUTOR", "o/r"), (5, "MEMBER", "x/r"))]
        said = "".join(json.dumps(row) + "\n" for row in rows)
        with mock.patch.object(UA.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=said)) as run:
            pulls = UA.open_pulls("o/r")
        self.assertEqual([pull["member"] for pull in pulls], [False, True, True])
        self.assertEqual(UA.claims(pulls), {"demo": 4})
        for word in ("author_association", "user", "head"):
            self.assertIn(word, run.call_args[0][0][-1])

    def test_only_the_end_of_a_line_ends_an_entry_of_github(self):
        ends = "\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"  # what else str.splitlines() takes for the end of a line
        rows = [{"number": 3, "title": f"a{ends}b", "author_association": "MEMBER", "user": None, "head": None},
                {"number": 4, "title": "UI audit: demo", "author_association": "MEMBER", "user": None, "head": None}]
        said = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        with mock.patch.object(UA.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=said)):
            pulls = UA.open_pulls("o/r")
        self.assertEqual([pull["title"] for pull in pulls], [row["title"] for row in rows])
        self.assertEqual(UA.claims(pulls), {"demo": 4})

    def test_changes_are_counted_in_the_area_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def git(*words):
                return subprocess.run(["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@example.org",
                                       "-c", "commit.gpgsign=false", *words],
                                      check=True, capture_output=True, text=True).stdout.strip()

            git("init", "-q")
            for name in ("_sphinx_demo/a.js", "_sphinx_else/b.js", "_sphinx_demo/c.js"):
                path = root / UA.EXTENSIONS / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x", encoding="utf-8")
                git("add", "-A")
                git("commit", "-q", "-m", name)
                if name.endswith("a.js"):
                    first = git("rev-parse", "HEAD")
            self.assertEqual(UA.changes_since(first, ["_sphinx_demo"], root), 1)
            self.assertEqual(UA.changes_since(git("rev-parse", "HEAD"), ["_sphinx_demo"], root), 0)
            self.assertIsNone(UA.changes_since(NEW, ["_sphinx_demo"], root))


class CommandLine(unittest.TestCase):
    """What the taker of an area reads."""

    def run_it(self, *words, pulls=()):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prs.json"
            path.write_text(json.dumps(list(pulls)), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                status = UA.main(["next", "--open-prs", str(path), *words])
        return status, out.getvalue() + err.getvalue()

    def test_two_slots_never_get_the_same_area(self):
        first, second = (self.run_it("--slot", slot)[1].splitlines()[0] for slot in "12")
        self.assertNotEqual(first.split(" -- ")[0].split(": ")[1], second.split(" -- ")[0].split(": ")[1])

    def test_when_nothing_is_free_it_says_so(self):
        pulls = [{"number": n, "title": f"UI audit: {row['id']}"} for n, row in enumerate(UA.load_areas(), 1)]
        status, said = self.run_it(pulls=pulls)
        self.assertEqual(status, 1)
        self.assertIn("0 area(s) free", said)

    def test_a_wrong_slot_is_a_wrong_call(self):
        self.assertEqual(self.run_it("--slot", "0")[0], 2)


if __name__ == "__main__":
    unittest.main()
