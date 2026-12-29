# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for tools/maint_tools/docs_stack_ui.py.

They need no browser, no build and no network: the records, the guide, the
report and the safety rules of the tool. The cases themselves are performed
by ``docs_stack_ui.py run`` (workflow ``ci_docs_stack_ui.yml``).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "maint_tools" / "docs_stack_ui.py"
SPEC = importlib.util.spec_from_file_location("docs_stack_ui", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
UI = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = UI
SPEC.loader.exec_module(UI)

CASE = {"id": "demo.case", "title": "T", "kind": "normal", "steps": ["open | guide", "see | button: A"]}


class Records(unittest.TestCase):
    """The records of the repository, and what is refused."""

    def setUp(self):
        self.data = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.data)
        shutil.copytree(UI.DATA, self.data / "d")
        self.data /= "d"

    def problems(self, **change):
        """Problems after one more feedback case with *change*."""
        path = self.data / "cases" / "feedback.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["cases"].append({**CASE, **change})
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(UI.UIError) as caught:
            UI.load(self.data)
        return str(caught.exception)

    def test_the_repository_is_valid_and_the_guide_is_current(self):
        self.assertEqual(UI.outdated(UI.guide_files(*UI.load())), [], "run: docs_stack_ui.py guide")

    def test_every_extension_with_a_surface_has_cases_of_every_worry(self):
        sites, cases = UI.load()
        for name in ("_sphinx_ai_assistant", "_sphinx_ai_learn", "_sphinx_feedback"):
            kinds = {case["kind"] for case in cases if case["extension"] == name}
            self.assertEqual(kinds, set(UI.KINDS), name)

    def test_mistakes_are_named(self):
        for change, words in (
            ({"steps": ["opne | guide"]}, "unknown verb 'opne'"),
            ({"steps": ["open | guide", "click"]}, "'click' takes 1 argument"),
            ({"steps": ["open | guide", "click | Save"]}, "unknown target 'Save'"),
            ({"steps": ["open | guide", "sent | mail | 1"]}, "unknown service 'mail'"),
            ({"steps": ["open | guide", "sent-as-kept | mail | a letter"]}, "unknown service 'mail'"),
            ({"steps": ["open | guide", "answer | chat | 200"]}, "4xx/5xx"),
            ({"steps": ["open | guide", "connection | slow"]}, "connection is 'on' or 'off'"),
            ({"steps": ["open | guide", "microphone | loud"]}, "unknown microphone 'loud'"),
            ({"steps": ["open | guide", "attach | song"]}, "unknown file 'song'"),
            ({"steps": ["open | guide", "click | button: A"]}, "cannot fail"),
            ({"steps": ["click | button: A"]}, "the first step opens a page"),
            ({"steps": ["open | nowhere"]}, "has no page 'nowhere'"),
            ({"kind": "odd"}, "kind is one of"),
            ({"effect": "odd"}, "effect is one of"),
            ({"windows": ["watch"]}, "unknown window 'watch'"),
            ({"sites": ["template"]}, "does not run _sphinx_feedback"),
            ({"id": "Bad id"}, "id is lower-case"),
            ({"id": "feedback.helpful"}, "is also in feedback.json"),
            ({"known": "gone.md"}, "no ledger note"),
            ({"hosts": ["huggingface.co"]}, "'huggingface.co' is not localhost or a name under example.com"),
            ({"hosts": ["a.example.com.evil.test"]}, "is not localhost or a name under example.com"),
            ({"hosts": ["localhost.evil.test"]}, "is not localhost or a name under example.com"),
            ({"title": ""}, "title is missing"),
        ):
            with self.subTest(words):
                shutil.rmtree(self.data)
                shutil.copytree(UI.DATA, self.data)
                self.assertIn(words, self.problems(**change))

    def test_a_new_extension_must_be_described(self):
        path = self.data / "sites.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["extensions"]["_new"] = doc["extensions"].pop("_ansi_sanitizer")
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(UI.UIError) as caught:
            UI.load(self.data)
        self.assertIn("_ansi_sanitizer is not described", str(caught.exception))
        self.assertIn("_new does not exist", str(caught.exception))


class Guide(unittest.TestCase):
    """What people read."""

    def test_every_step_is_a_sentence(self):
        _sites, cases = UI.load()
        for case in cases:
            for step in case["steps"]:
                text = UI.sentence(step)
                self.assertNotIn(" | ", text)
                self.assertNotRegex(text, r"\{\d\}")

    def test_a_guide_without_markers_is_not_overwritten(self):
        with self.assertRaises(UI.UIError):
            UI.guide_text("# My text", UI.load()[0])

    def test_only_the_generated_part_changes(self):
        text = f"before {UI._START} OUTDATED {UI._END} after"
        new = UI.guide_text(text, UI.load()[0])
        self.assertTrue(new.startswith("before ") and new.endswith(" after"))
        self.assertFalse("OUTDATED" in new)

    def test_a_site_of_this_computer_is_named_but_has_no_column(self):
        text = UI.tables(UI.load()[0])
        heads = [line for line in text.splitlines() if line.startswith(("| Extension", "| Page"))]
        self.assertEqual([head.count(" | ") for head in heads], [4, 3])  # three public sites in both
        self.assertRegex(text, r"\nOnly on this computer: `many`, .+; `empty`, .+\.\n")

    def test_two_areas_never_share_a_written_file(self):
        """Every audit changed one file, so each second pull request had a conflict (2026-12-22)."""
        sites, cases = UI.load()
        before = UI.guide_files(sites, cases)
        new = {**cases[0], "id": f"{cases[0]['id']}-2"}
        after = UI.guide_files(sites, [*cases, new])
        changed = [path.stem for path in after if after[path] != before[path]]
        self.assertEqual(changed, [Path(new["file"]).stem])

    def test_missing_changed_and_left_over_pages_are_found(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            pages = root / UI.CASE_GUIDES
            pages.mkdir(parents=True)
            shutil.copy(ROOT / UI.GUIDE, root / UI.GUIDE)
            sites, cases = UI.load()
            files = UI.guide_files(sites, cases, root)
            self.assertEqual(len(UI.outdated(files)), len({case["file"] for case in cases}))
            for path, text in files.items():
                path.write_text(text, encoding="utf-8")
            (pages / "gone.md").write_text("cases that nobody has", encoding="utf-8")
            (pages / "feedback.md").write_text("by hand", encoding="utf-8")
            found = UI.outdated(UI.guide_files(sites, cases, root))
            self.assertEqual(sorted(path.name for path in found), ["feedback.md", "gone.md"])


class Settings(unittest.TestCase):
    """The settings the small main site takes from the real one."""

    CONF = (
        "import os\n"
        "base = os.environ.get('X', 'https://a')\n"
        "unused = open('/etc/passwd')\n"
        "ai_url = base + '/v1'\n"
        "project = 'P'\n"
        "feedback_on: bool = True\n"
    )

    def test_only_what_is_needed_is_taken_in_order(self):
        text = UI.settings_of(self.CONF, ("ai_", "feedback_"))
        names = [node.targets[0].id if isinstance(node, ast.Assign) else node.target.id
                 for node in ast.parse(text).body]
        self.assertEqual(names, ["base", "ai_url", "feedback_on"])

    def test_the_real_settings_can_be_taken(self):
        conf = (ROOT / "docs/source/conf.py").read_text(encoding="utf-8")
        text = UI.settings_of(conf, ("ai_assistant_", "feedback_"))
        compile(text, "conf", "exec")
        self.assertIn("ai_assistant_panel_api_models", text)


class Safety(unittest.TestCase):
    """A test must never pay, publish or hold a secret."""

    def test_the_proxy_refuses_to_start_with_a_way_out(self):
        text = (UI.DATA / "stack" / "proxy.py").read_text(encoding="utf-8")
        self.assertIn('startswith("http://127.0.0.1:")', text)
        self.assertLess(text.index("sys.exit("), text.index("from _space import"))

    def test_keys_are_not_written_out(self):
        for path in [SCRIPT, *UI.DATA.rglob("*.*")]:
            text = path.read_text(encoding="utf-8", errors="replace")  # a clip is among them
            self.assertNotRegex(text, r"ghp_[A-Za-z0-9]{20}|sk-proj-[A-Za-z0-9]{8}|BEGIN [A-Z ]*PRIVATE\sKEY")
        planted = UI._plant("@PRIVATE_KEY@ @PROJECT_KEY@ @HIDDEN@")
        self.assertNotIn("@", planted)
        self.assertRegex(planted, r"BEGIN PRIVATE\sKEY[\s\S]+sk-proj-")

    def test_a_port_in_use_is_refused(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            with self.assertRaises(UI.UIError):
                UI.free(other.getsockname()[1])

    def test_a_case_that_publishes_says_so(self):
        """A live run skips cases by their effect, so it must be right."""
        _sites, cases = UI.load()
        for case in cases:
            steps = " ".join(case["steps"])
            if "Send feedback" in steps or "Open pull request" in steps or "Helpful (+1)" in steps:
                writes = case["effect"] == "publish"
                self.assertTrue(writes or "answer | feedback" in steps, case["id"])


class Grown(unittest.TestCase):
    """The template with many records, and without any."""

    def setUp(self):
        path = UI.DATA / "stack" / "records.py"
        spec = importlib.util.spec_from_file_location("docs_stack_records", path)
        assert spec is not None and spec.loader is not None
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_the_later_pages_hold_what_goes_wrong_there(self):
        records = self.module.records()
        self.assertEqual(len({row["id"] for row in records}), len(records))
        topics = {row["id"]: row for row in records if row["kind"] == "topic"}
        order = sorted([*topics, "topic-bayesian-regression", "topic-gaussian-processes"])
        self.assertEqual(len(order), 42)
        first, later = ([topics[name] for name in part if name in topics] for part in (order[:12], order[12:]))
        self.assertGreater(max(row["created_at"] for row in later), max(row["created_at"] for row in first))
        tags = [{tag for row in part for tag in row["domains"]} for part in (first, later)]
        self.assertEqual(tags[1] - tags[0], {"poisonous"})
        self.assertTrue(any("\u0600" <= row["title"][0] <= "\u06ff" for row in later))

    def test_empty_keeps_the_pages(self):
        with tempfile.TemporaryDirectory() as scratch:
            learn = Path(scratch) / "docs" / "learn-ai"
            for name in ("topics/20260919T121000Z-3034d9c9e8aa7e29", "topics", "skills/skill-a"):
                (learn / name).mkdir(parents=True, exist_ok=True)
                (learn / name / "index.json").write_text("{}", encoding="utf-8")
            self.module.clear(Path(scratch))
            left = sorted(path.relative_to(learn).as_posix() for path in learn.rglob("index.json"))
            self.assertEqual(left, ["skills/skill-a/index.json", "topics/index.json"])


class Asked(unittest.TestCase):
    """What a page fetched."""

    def test_the_addresses_are_counted(self):
        reader = UI.Reader.__new__(UI.Reader)
        reader.page = type("Page", (), {"wait_for_timeout": lambda self, _time: None})()
        reader.asked = ["http://a/topic.js?v=1", "http://b/embed/1", "http://b/embed/1"]
        reader.do_fetched("/embed/", "2")
        with self.assertRaisesRegex(UI.Failed, r"2 address.*not 0\n +http://b/embed/1\n +http://b/embed/1$"):
            reader.do_fetched("/embed/", "0")

    def test_only_what_the_site_asks_for_is_counted(self):
        """The player page of YouTube asks for an address with /embed/ by itself, once for each player."""
        def frame(url, parent=None):
            return SimpleNamespace(url=url, parent_frame=parent)

        def asked(where, opens):
            return SimpleNamespace(frame=where, is_navigation_request=lambda: opens)

        reader = UI.Reader.__new__(UI.Reader)
        reader.host = "127.0.0.1"
        page = frame("http://127.0.0.1:8900/videos.html")
        player, empty = frame("https://player.example/embed/1", page), frame("about:blank", page)
        for name, request, counts in (
            ("the page itself", asked(frame("about:blank"), True), True),
            ("a script of the page", asked(page, False), True),
            ("the player", asked(player, True), True),
            ("the player for the first time", asked(empty, True), True),
            ("a script in an empty frame", asked(empty, False), True),
            ("what the player asks for", asked(player, False), False),
            ("a frame in the player", asked(frame("about:blank", player), True), False),
            ("a script in an empty frame of the player", asked(frame("about:blank", player), False), False),
            ("a host that only begins alike", asked(frame("http://127.0.0.1.example/", page), False), False),
            ("a worker, which has no frame", object(), True),
        ):
            with self.subTest(name):
                self.assertIs(reader._asked_by_the_site(request), counts)

    def test_every_request_goes_on_and_only_those_of_the_site_are_kept(self):
        reader = UI.Reader.__new__(UI.Reader)
        reader.host, reader.asked, reader.answers, reader.live = "127.0.0.1", [], {}, False
        page = SimpleNamespace(url="http://127.0.0.1:8900/", parent_frame=None)
        player, went_on = SimpleNamespace(url="https://player.example/embed/1", parent_frame=page), []
        for url, frame, opens in (
            ("https://player.example/embed/1", player, True), ("https://player.example/embed/own", player, False),
        ):
            request = SimpleNamespace(url=url, method="GET", frame=frame, is_navigation_request=lambda opens=opens: opens)
            reader._route(SimpleNamespace(request=request, continue_=lambda url=url: went_on.append(url)))
        self.assertEqual(reader.asked, ["https://player.example/embed/1"])
        self.assertEqual(went_on, ["https://player.example/embed/1", "https://player.example/embed/own"])


class Stops(unittest.TestCase):
    """Where the keyboard stops."""

    @staticmethod
    def reader(*names):
        """Return a reader whose keyboard stops at *names*: hidden ones by name, the others empty."""
        told = iter([*names, None])
        reader = UI.Reader.__new__(UI.Reader)
        reader.page = type("Page", (), {
            "keyboard": type("Keys", (), {"press": staticmethod(lambda _key: None)})(),
            "evaluate": lambda self, script: next(told) if script == UI._STOP else None,
        })()
        return reader

    def test_each_must_be_seen(self):
        self.reader("", "", "").do_stops_seen("Tab", "3")
        with self.assertRaisesRegex(UI.Failed, "1 of 3 stops cannot be seen: Search"):
            self.reader("", "Search", "").do_stops_seen("Tab", "3")

    def test_a_page_with_no_stops_proves_nothing(self):
        with self.assertRaisesRegex(UI.Failed, "only 2 stops"):
            self.reader("", "").do_stops_seen("Tab", "3")


class Kept(unittest.TestCase):
    """What a form sends is compared letter by letter with what is kept."""

    SENT = {"model": "a", "text": "Dear AI,\nwrite.", "set": [1, True, None], "once": "9f" * 16, "site": "tree-0123456789abcdef", "year": "2026"}

    def setUp(self):
        self.data = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.data)
        self.case = {"id": "demo.a", "file": "demo.json", "steps": ["open | form", "copied-as-kept | a form", "sent-as-kept | chat | a form"]}

    def reader(self, text, keep=False, **requests):
        """Return a reader who copied *text*, and sent it."""
        out = UI.Reader.__new__(UI.Reader)
        out.kept, out.keep, out.requests = requests, keep, [("chat", "address", "old"), ("chat", "address", text)] if text else []
        out.page = SimpleNamespace(evaluate=lambda _script: text, wait_for_timeout=lambda _time: None)
        out._until = lambda test, message: test() or self.fail(message())
        return out

    def test_a_person_can_read_what_is_kept(self):
        self.assertEqual(UI.kept(json.dumps(self.SENT)), {
            "model": "a", "text": {"lines": ["Dear AI,", "write."]}, "set": [1, True, None], "once": "<32 digits>",
            "site": "tree-<16 digits>", "year": "2026"})

    def test_the_first_difference_is_named(self):
        old = UI.kept(json.dumps(self.SENT))
        for change, words in (
            ({"model": "b"}, 'the request > model is "b", and "a" is kept'),
            ({"text": "Dear AI,\nplease write."}, 'the request > text > lines > 2 is "please write.", and "write." is kept'),
            ({"text": "Dear AI,\nwrite.\nThanks."}, 'the request > text > lines > 3 is "Thanks.", and nothing is kept'),
            ({"set": [1, 1, None]}, "the request > set > 2 is 1, and true is kept"),
            ({"set": [1, True]}, "the request > set > 3 is nothing, and null is kept"),
            ({"new": None}, "the request > new is null, and nothing is kept"),
        ):
            with self.subTest(words):
                self.assertEqual(UI.difference(old, UI.kept(json.dumps({**self.SENT, **change}))), words)
        self.assertEqual(UI.difference(old, UI.kept(json.dumps(dict(reversed(list(self.SENT.items())))))), "", "the order of names says nothing")

    def test_what_is_sent_last_and_what_is_copied_are_compared(self):
        text, kept = json.dumps(self.SENT), UI.kept(json.dumps(self.SENT))
        reader = self.reader(text, form=kept)
        reader.do_sent_as_kept("chat", "form")
        reader.do_copied_as_kept("form")
        with self.assertRaisesRegex(AssertionError, 'model is "a", and "z" is kept'):
            self.reader(text, form={**kept, "model": "z"}).do_sent_as_kept("chat", "form")
        for empty in ("", "Hello"):
            with self.assertRaisesRegex(AssertionError, "no request, but"):
                self.reader(empty, form=kept).do_copied_as_kept("form")

    def test_only_a_run_that_keeps_adds_a_request(self):
        with self.assertRaisesRegex(UI.Failed, "no request is kept as 'form'"):
            self.reader(json.dumps(self.SENT)).do_copied_as_kept("form")
        with self.assertRaisesRegex(UI.Failed, "there is no request to keep"):
            self.reader("Hello", keep=True).do_copied_as_kept("form")
        reader = self.reader(json.dumps(self.SENT), keep=True)
        reader.do_copied_as_kept("form")
        self.assertEqual(reader.kept, {"form": UI.kept(json.dumps(self.SENT))})

    def test_a_missing_and_a_left_over_request_are_found(self):
        self.assertEqual(UI.unkept([self.case], self.data),
                         ["requests/demo.json: 'a form' is missing; write it with 'run --html OUT --case demo.a --keep'"])
        self.assertEqual(UI.keep({"demo.json": {"a form": {"model": "a"}}}, [self.case], self.data), [self.data / "requests" / "demo.json"])
        self.assertEqual(UI.unkept([self.case], self.data), [])
        gone = {**self.case, "steps": ["open | form", "copied-as-kept | another"]}
        self.assertEqual([line.partition(": ")[2] for line in UI.unkept([gone], self.data)], [
            "'another' is missing; write it with 'run --html OUT --case demo.a --keep'", "no case of cases/demo.json asks for 'a form'"])

    def test_a_run_of_some_cases_changes_only_theirs(self):
        other = {"id": "demo.b", "file": "demo.json", "steps": ["open | form", "copied-as-kept | b"]}
        path = self.data / "requests" / "demo.json"
        UI.keep({"demo.json": {"a form": 1, "b": 2}}, [self.case, other], self.data)
        self.assertEqual(UI.keep({"demo.json": {"b": 2}}, [self.case, other], self.data), [], "nothing is new")
        UI.keep({"demo.json": {"b": 3}}, [self.case, other], self.data)
        self.assertEqual(UI.kept_requests(path), {"a form": 1, "b": 3})
        UI.keep({}, [other], self.data)
        self.assertEqual(UI.kept_requests(path), {"b": 3}, "what no case asks for goes")


class Elsewhere(unittest.TestCase):
    """A change in another tab: a browser tells every tab of a site but the one that made it."""

    def test_the_change_is_made_in_a_tab_of_its_own(self):
        done = []

        class Tab:
            url = "http://a/topic/"

            def __init__(self, name):
                self.name = name

            def goto(self, url, **_options):
                done.append((self.name, "goto", url))

            def evaluate(self, _script, values):
                done.append((self.name, "put", *values))

            def close(self):
                done.append((self.name, "close"))

        reader = UI.Reader.__new__(UI.Reader)
        reader.page = Tab("reader")
        reader.context = type("Context", (), {"new_page": lambda self: Tab("other")})()
        reader.do_elsewhere("mark", "false")
        self.assertEqual(
            done, [("other", "goto", "http://a/topic/"), ("other", "put", "mark", "false"), ("other", "close")])


class NoRoom(unittest.TestCase):
    """A browser that is full."""

    def test_only_the_named_entries_are_refused(self):
        written = []
        reader = UI.Reader.__new__(UI.Reader)
        reader.context = type("Context", (), {"add_init_script": staticmethod(written.append)})()
        reader.do_no_room("learn-'")
        script = """
          class Storage { constructor() { this.kept = {}; } setItem(name, text) { this.kept[name] = text; } }
          globalThis.Storage = Storage;
        """ + written[0] + """
          const box = new Storage(); let refused = "";
          box.setItem("mode", "dark");
          try { box.setItem("learn-'a", "1"); } catch (error) { refused = error.name; }
          console.log(JSON.stringify([box.kept, refused]));
        """
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), [{"mode": "dark"}, "QuotaExceededError"])


class Copying(unittest.TestCase):
    """A browser that does not copy, or copies the old way."""

    def test_an_unknown_way_is_refused(self):
        with self.assertRaisesRegex(UI.UIError, "unknown way 'loudly'"):
            UI.split_step("copying | loudly")
        for how in UI.COPYING:
            self.assertEqual(UI.split_step(f"copying | {how}"), ("copying", [how]))

    def test_the_page_cannot_write_and_the_reader_can_still_look(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        for how, write, old in (("refused", "NotAllowedError", False), ("without HTTPS", "none", True)):
            done = []
            reader = UI.Reader.__new__(UI.Reader)
            reader.page = type("Page", (), {"evaluate": staticmethod(done.append)})()
            reader.do_copying(how)
            script = """
              Object.defineProperty(globalThis, "navigator", {configurable: true, value: {
                clipboard: {readText: async () => "kept", writeText: async () => {}}}});
              globalThis.document = {execCommand: () => true};
              (""" + done[0] + """)();
              (async () => {
                const board = navigator.clipboard; let wrote = "none";
                if (board.writeText) wrote = await board.writeText("x").then(() => "wrote", (error) => error.name);
                console.log(JSON.stringify([await board.readText(), wrote, document.execCommand("copy")]));
              })();
            """
            with self.subTest(how):
                out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
                self.assertEqual(json.loads(out), ["kept", write, old])


class Parts(unittest.TestCase):
    """The work of one computer among several, and the reports of all."""

    @staticmethod
    def planned(number, count, **change):
        """What one part does: site, case and window."""
        sites, cases = UI.load()
        args = argparse.Namespace(**{"case": [], "kind": [], "live": "", "allow": [], "part": (number, count), **change})
        return [(site, case["id"], window) for site, case, window in UI.plan(sites, cases, list(sites["sites"]), args)]

    def test_the_parts_together_are_everything_once(self):
        everything = self.planned(1, 1)
        self.assertEqual(len(set(everything)), len(everything))
        for count in (2, 6):
            parts = [self.planned(number, count) for number in range(1, count + 1)]
            self.assertEqual(sorted(sum(parts, [])), sorted(everything))
            self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)

    def test_a_public_site_gets_no_case_that_costs_money_or_publishes(self):
        effects = {case["id"]: case["effect"] for case in UI.load()[1]}
        planned = self.planned(1, 1, live="main")
        self.assertTrue(planned)
        self.assertLessEqual({effects[name] for _site, name, _window in planned}, {"none", "browser"})
        allowed = self.planned(1, 1, live="main", allow=["model"])
        self.assertIn("model", {effects[name] for _site, name, _window in allowed})
        self.assertNotIn("publish", {effects[name] for _site, name, _window in allowed})

    def test_a_part_that_is_none_is_refused(self):
        self.assertEqual(UI.part("2/6"), (2, 6))
        for text in ("0/6", "7/6", "2", "2/", "a/b", "-1/6", "2/6/7"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=text):
                UI.part(text)

    def test_reports_are_joined_and_a_missing_part_is_named(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)

        def report(name, number, count, *cases):
            rows = [{"site": "main", "window": "phone", "id": case, "result": result, "problem": "P", "known": "k.md",
                     "controls": ["button x"], "used": []} for case, result in cases]
            (folder / name).write_text(json.dumps({"contract": UI.REPORT, "part": [number, count], "rows": rows}),
                                       encoding="utf-8")
            return folder / name

        def told(*files):
            with redirect_stdout(io.StringIO()) as said:
                code = UI.main(["report", *map(str, files)])
            return code, said.getvalue()

        two, one = report("2.json", 2, 2, ("a.c", "failed"), ("a.d", "known")), report("1.json", 1, 2, ("a.b", "passed"))
        self.assertEqual([row["id"] for row in UI.joined([two, one])[0]], ["a.b", "a.c", "a.d"])
        code, said = told(two, one)
        self.assertEqual(code, 1)
        self.assertEqual(said.splitlines()[:4], ["FAIL  main     phone   a.c", "        P", "known main     phone   a.d",
                                                 "1 passed, 1 failed, 1 known, 0 fixed"])
        self.assertEqual(told(report("whole.json", 1, 1, ("a.b", "passed")))[0], 0)
        # What is known is shown, and what is missing is named.
        (folder / "stopped.json").write_text("", encoding="utf-8")
        (folder / "other.json").write_text(json.dumps({"contract": "x", "part": [2, 2], "rows": []}), encoding="utf-8")
        for files, words in (([two], "part 1 is missing"),
                             ([two, folder / "stopped.json"], "stopped.json is no complete report\n  part 1 is missing"),
                             ([one, folder / "none.json"], "none.json is no complete report"),
                             ([one, folder / "other.json"], "other.json is no complete report"),
                             ([one, two, report("again.json", 2, 2)], "again.json is part 2 again"),
                             ([one, report("3.json", 3, 3)], "parts of different runs: of 2 and of 3")):
            with self.subTest(words):
                code, said = told(*files)
                self.assertEqual(code, 2)
                self.assertIn(words, said)
                self.assertRegex(said, r"\d+ passed, \d+ failed")


class Report(unittest.TestCase):
    """The controls that no case uses."""

    def test_gaps(self):
        rows = [
            {"id": "a.b", "controls": ["button x", "button y"], "used": ["button x"]},
            {"id": "a.c", "controls": ["button y", "button z"], "used": ["button z"]},
        ]
        self.assertEqual(UI.gaps(rows), [("button y", "a.b")])


class CommandLine(unittest.TestCase):
    """Exit codes."""

    def test_check_passes(self):
        self.assertEqual(UI.main(["check"]), 0)

    def test_a_missing_request_stops_the_check_but_not_the_guide(self):
        with mock.patch.object(UI, "unkept", return_value=["requests/demo.json: 'a form' is missing"]):
            self.assertEqual(UI.main(["check"]), 1)
            self.assertEqual(UI.main(["guide"]), 0, "a new case is written down before it is performed")

    def test_wrong_calls_are_2(self):
        self.assertEqual(UI.main(["run", "--live", "nowhere"]), 2)
        self.assertEqual(UI.main(["run", "--live", "many"]), 2, "it has no public address")
        self.assertEqual(UI.main(["run", "--live", "main", "--keep"]), 2, "its content changes")
        self.assertEqual(UI.main(["build", tempfile.gettempdir(), "--template", "/nowhere"]), 2)


if __name__ == "__main__":
    unittest.main()
