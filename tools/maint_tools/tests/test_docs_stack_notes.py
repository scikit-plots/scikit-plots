# SPDX-License-Identifier: BSD-3-Clause
"""The notes of the docs stack name only what exists, and the design page stays short.

A page of rules is of use as long as it is true. These tests fail when a rule names a
test, a case or a file that is gone, so the page is changed with the code.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NOTES = ROOT / "maintenances" / "_externals" / "_sphinx_ext" / "_notes"
STACK = ROOT / "scikitplot" / "_externals" / "_sphinx_ext"
LEDGER = ROOT / "upcoming_changes" / "scikitplot" / "_externals" / "_sphinx_ext"
DESIGN = (NOTES / "DESIGN.md").read_text(encoding="utf-8")
CREATING = (NOTES / "CREATING.md").read_text(encoding="utf-8")
#: Pages with rules and plans. The guides of single parts may name what they like.
PAGES = ("README.md", "DESIGN.md", "CREATING.md", "UI_DESIGN.md", "UI_TESTING.md", "STORAGE.md", "OPEN_WORK.md")
#: Five minutes of reading.
LONGEST = 160


def cases():
    """Return the names of all UI cases."""
    found = set()
    for path in (ROOT / "tools" / "maint_tools" / "docs_stack_ui_data" / "cases").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        found.update(case["id"] for case in (data["cases"] if isinstance(data, dict) else data))
    return found


class TestNotes(unittest.TestCase):
    def test_every_note_is_in_the_list(self):
        listed = (NOTES / "README.md").read_text(encoding="utf-8")
        for path in NOTES.glob("*.md"):
            if path.name != "README.md":
                with self.subTest(note=path.name):
                    self.assertIn(f"]({path.name})", listed)

    def test_every_link_to_a_file_leads_to_one(self):
        for name in PAGES:
            text = (NOTES / name).read_text(encoding="utf-8")
            for target in re.findall(r"\]\((?!https?:|#|mailto:)([^)#\s]+)", text):
                with self.subTest(page=name, target=target):
                    self.assertTrue((NOTES / target).exists())

    def test_what_holds_a_rule_exists(self):
        """A test file, a UI case or a ledger note that the design page names."""
        tests = {path.name for path in STACK.rglob("test_*.py")} | {path.name for path in Path(__file__).parent.glob("test_*.py")}
        notes, known = {path.name for path in LEDGER.rglob("*.md")}, cases()
        named = re.findall(r"`([^`\s]+)`", DESIGN)
        checked = 0
        for word in named:
            if re.fullmatch(r"test_\w+\.py", word):
                place = tests
            elif re.fullmatch(r"[a-z]+(-[a-z]+){2,}\.md", word):
                place = notes
            elif re.fullmatch(r"(learn|assistant|gallery|feedback)[a-z-]*\.[a-z-]+", word):
                place = known
            else:
                continue
            checked += 1
            with self.subTest(named=word):
                self.assertIn(word, place)
        self.assertGreater(checked, 10)

    def test_every_rule_has_a_reason_and_something_that_holds_it(self):
        rules = DESIGN.split("## What stays true", 1)[1].split("\n## ", 1)[0]
        rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in rules.splitlines() if re.match(r"\| \d+ \|", row)]
        self.assertEqual([row[0] for row in rows], [str(number) for number in range(1, len(rows) + 1)])
        for row in rows:
            with self.subTest(rule=row[0]):
                self.assertEqual(len(row), 4)
                self.assertTrue(all(row))

    def test_a_rule_of_creating_is_held_or_planned(self):
        """Nobody can take a plan for the truth: a rule names what holds it, or an open note."""
        tests, notes, known = {path.name for path in STACK.rglob("test_*.py")}, {path.name for path in LEDGER.rglob("*.md")}, cases()
        rules = CREATING.split("## Rules", 1)[1].split("\n## ", 1)[0]
        rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in rules.splitlines() if re.match(r"\| \d+ \|", row)]
        self.assertEqual([row[0] for row in rows], [str(number) for number in range(1, len(rows) + 1)])
        for number, rule, why, state in rows:
            with self.subTest(rule=number):
                self.assertTrue(rule and why)
                if state == "review":
                    continue
                kind, name = re.fullmatch(r"(Held by|Planned:) `([^`]+)`", state).groups()
                self.assertIn(name, notes if kind == "Planned:" else tests | known)

    def test_every_decision_has_a_date_and_a_place(self):
        decided = DESIGN.split("## Decided", 1)[1].split("\n## ", 1)[0]
        rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in decided.splitlines() if row.startswith("|")][2:]
        self.assertTrue(rows)
        for row in rows:
            with self.subTest(decision=row[1]):
                self.assertRegex(row[0], r"^20\d\d-\d\d-\d\d$")
                self.assertTrue(row[1] and row[2])

    def test_the_design_page_can_be_read_in_five_minutes(self):
        self.assertLessEqual(len(DESIGN.splitlines()), LONGEST)

    def test_the_page_about_creating_can_be_read_in_five_minutes(self):
        self.assertLessEqual(len(CREATING.splitlines()), LONGEST)

    def test_a_session_about_ai_learn_is_led_to_both(self):
        skill = (ROOT / "plugins" / "scikitplot-dev" / "skills" / "scikitplot-sphinx-ai-learn-dev" / "SKILL.md").read_text(encoding="utf-8")
        for page in ("DESIGN.md", "CREATING.md"):
            self.assertIn(f"_sphinx_ext/_notes/{page}", skill)

    def test_a_new_session_is_led_to_it(self):
        self.assertIn("_sphinx_ext/_notes/DESIGN.md", (ROOT / ".claude" / "init").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
