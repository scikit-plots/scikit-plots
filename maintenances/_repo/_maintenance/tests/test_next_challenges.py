"""Tests for ``next_challenges.py``: disjoint, deterministic slots around open work."""

from __future__ import annotations

import json
import re
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
ROOT = Path(__file__).resolve().parents[4]
nc = runpy.run_path(str(TOOLS / "next_challenges.py"))
plan, read_notes, main, overlaps = nc["plan"], nc["read_notes"], nc["main"], nc["overlaps"]


def _note(root, rel, *, status="open", kind="bug", area="scikitplot/a", paths=(), extra=""):
    path = root / "upcoming_changes" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    section = "".join(f"- `{p}`\n" for p in paths)
    path.write_text(
        f'---\ntitle: "{rel}"\nstatus: {status}\nkind: "{kind}"\narea: "{area}"\n{extra}---\n\n'
        f"# t\n\n## Affected paths and ownership\n\n{section}\n## Constraints\n\nnone\n",
        encoding="utf-8",
    )


@pytest.fixture
def tree(tmp_path):
    _note(tmp_path, "a/one.md", paths=["scikitplot/a/x.py"])
    _note(tmp_path, "a/two.md", paths=["scikitplot/a/x.py", "scikitplot/a/y.py"])  # clashes with one
    _note(tmp_path, "a/three.md", kind="security", paths=["scikitplot/a/z.py"])
    _note(tmp_path, "b/four.md", area="scikitplot/b")  # no paths: whole area
    _note(tmp_path, "b/five.md", area="scikitplot/b", status="in-progress")
    _note(tmp_path, "c/six.md", kind="other", area="scikitplot/c",
          paths=["scikitplot/c/q.py", "docs/source/apis_reference.py", "`maintenances/c`"])
    return tmp_path


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [("a/b", "a/b/c.py", True), ("a/b/", "a/b", True), ("a/b", "a/bc", False), ("a", "b", False)],
)
def test_overlap_is_by_path_segment(a, b, expected):
    assert overlaps(a, b) is expected and overlaps(b, a) is expected


def test_slots_are_disjoint_ranked_and_skip_unstartable(tree):
    report = plan(read_notes(tree), [], count=10)
    got = [s["path"] for s in report["slots"]]
    # security first; two waits on one (same file); in-progress never offered
    assert got == [
        "upcoming_changes/a/three.md",
        "upcoming_changes/a/one.md",
        "upcoming_changes/b/four.md",
        "upcoming_changes/c/six.md",
    ]
    assert report["waiting"] == {"upcoming_changes/a/two.md": "upcoming_changes/a/one.md"}
    assert [s["slot"] for s in report["slots"]] == [1, 2, 3, 4]
    six = report["slots"][3]
    assert six["footprint"] == ["scikitplot/c/q.py"]  # shared and owner paths left out
    assert six["branch"] == "chal/c/six"
    for i, s in enumerate(report["slots"]):
        for t in report["slots"][i + 1 :]:
            assert not any(overlaps(a, b) for a in s["footprint"] for b in t["footprint"])


def test_open_pull_requests_claim_and_busy(tree):
    prs = [
        {"number": 7, "title": "fix", "body": "Closes upcoming_changes/a/three.md", "files": []},
        {"number": 8, "title": "x", "body": "", "files": ["scikitplot/b/m.py"]},
        {"number": 9, "title": "y", "body": "", "files": ["docs/source/apis_reference.py"]},
    ]
    report = plan(read_notes(tree), prs, count=10)
    assert report["claimed"] == {"upcoming_changes/a/three.md": [7]}
    assert report["busy"] == {"upcoming_changes/b/four.md": [8]}  # shared file busies nothing
    assert [s["path"] for s in report["slots"]] == [
        "upcoming_changes/a/one.md",
        "upcoming_changes/c/six.md",
    ]


def test_a_shared_stem_claims_nothing(tmp_path):
    _note(tmp_path, "a/same.md", area="scikitplot/a")
    _note(tmp_path, "b/same.md", area="scikitplot/b")
    _note(tmp_path, "c/unique.md", area="scikitplot/c")
    prs = [{"number": 1, "title": "same and unique", "body": "", "files": []}]
    report = plan(read_notes(tmp_path), prs)
    assert report["claimed"] == {"upcoming_changes/c/unique.md": [1]}


def test_same_inputs_same_answer_and_count_bounds(tree):
    first = plan(read_notes(tree), [], count=2)
    assert first == plan(read_notes(tree), [], count=2)
    assert len(first["slots"]) == 2
    assert first["waiting"]["upcoming_changes/b/four.md"] == "(no slot left)"
    assert plan(read_notes(tree), [], count=3)["fingerprint"] != first["fingerprint"]
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="count"):
            plan([], [], count=bad)


def test_area_and_deferred_filter(tree):
    report = plan(read_notes(tree), [], area="scikitplot/a", deferred=["upcoming_changes/a/three.md"])
    assert [s["path"] for s in report["slots"]] == ["upcoming_changes/a/one.md"]


def test_cli_json_slot_and_errors(tree, capsys):
    prs = tree / "prs.json"
    prs.write_text(json.dumps([]), encoding="utf-8")
    assert main(["--root", str(tree), "--open-prs", str(prs), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["slots"][0]["path"] == "upcoming_changes/a/three.md"
    assert main(["--root", str(tree), "--slot", "2"]) == 0
    out = capsys.readouterr().out
    assert "## Slot 2:" in out and "## Slot 1:" not in out and "No open pull requests" in out
    assert main(["--root", str(tree), "--slot", "99"]) == 1
    capsys.readouterr()
    assert main(["--root", str(tree), "--open-prs", str(prs), "--slot", "2"]) == 0
    out = capsys.readouterr().out
    assert "## Slot 2:" in out and "considered: none." in out and "No open pull requests given" not in out
    capsys.readouterr()
    assert main(["--root", str(tree), "--open-prs", str(prs), "--slot", "2"]) == 0
    out = capsys.readouterr().out
    assert "## Slot 2:" in out and "considered: none." in out and "not given" not in out.lower()
    capsys.readouterr()
    assert main(["--root", str(tree), "--count", "0"]) == 2
    assert main(["--root", str(tree), "--open-prs", str(tree / "missing.json")]) == 2


def test_a_claims_block_claims_only_what_it_lists(tree):
    """Follow-ups and references outside ``Claims:`` take nothing."""
    body = (
        "Fixes the thing.\n\n"
        "Claims: upcoming_changes/a/three.md\n\n"
        "## Notes\n\nFollow-up recorded in upcoming_changes/a/one.md; see also six.\n"
    )
    prs = [{"number": 7, "title": "fix", "body": body, "files": []}]
    report = plan(read_notes(tree), prs, count=10)
    assert report["claimed"] == {"upcoming_changes/a/three.md": [7]}
    assert "upcoming_changes/a/one.md" in [s["path"] for s in report["slots"]]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("no block here, upcoming_changes/a/x.md", None),
        ("Claims: upcoming_changes/a/x.md, upcoming_changes/b/y.md", {"upcoming_changes/a/x.md", "upcoming_changes/b/y.md"}),
        ("**Claims:**\n- `upcoming_changes/a/x.md`\n* upcoming_changes/b/y.md\n\nlater upcoming_changes/c/z.md", {"upcoming_changes/a/x.md", "upcoming_changes/b/y.md"}),
        ("claims: none", set()),
        ("Closes note: upcoming_changes/a/x.md\n- Narrows note: `upcoming_changes/b/y.md`\nsee upcoming_changes/c/z.md", {"upcoming_changes/a/x.md", "upcoming_changes/b/y.md"}),
        ("Claims: upcoming_changes/a/x.md\ntext\nClaims: upcoming_changes/b/y.md", {"upcoming_changes/a/x.md", "upcoming_changes/b/y.md"}),
    ],
)
def test_declared_claims_parsing(body, expected):
    got = nc["declared_claims"](body)
    assert got == (None if expected is None else frozenset(expected))


def test_a_claims_block_still_yields_to_a_changed_note_file(tree):
    """A pull request that edits or deletes a note's file claims it whatever its body says."""
    prs = [{"number": 5, "title": "t", "body": "Claims: none", "files": ["upcoming_changes/a/one.md"]}]
    assert plan(read_notes(tree), prs, count=10)["claimed"] == {"upcoming_changes/a/one.md": [5]}


#: Each way in which a pull request takes a note: its text, its title, its files.
WAYS = [
    {"body": "Claims:\n- upcoming_changes/a/one.md\n- upcoming_changes/b/four.md"},
    {"body": "Closes note: upcoming_changes/a/one.md"},
    {"body": "see upcoming_changes/a/one.md"},
    {"title": "one: the first"},
    {"body": "Claims: none", "files": ["upcoming_changes/a/one.md"]},
    {"body": "Claims: none", "files": ["scikitplot/a/x.py", "scikitplot/b/m.py"]},
]


def _pull(number=7, **more):
    return {"number": number, "title": "", "body": "", "files": [], **more}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("member", [False, None])
def test_only_a_member_holds_a_note(tree, member, way):
    """The plan is the one without that pull request, which is named apart."""
    mine = _pull(3, member=True, body="Claims: upcoming_changes/c/six.md")
    alone = plan(read_notes(tree), [mine])
    both = plan(read_notes(tree), [mine, _pull(member=member, **way)])
    assert both == {**alone, "not_by_members": [7]}
    assert (alone["open_prs"], alone["not_by_members"]) == ([3], [])
    assert alone["claimed"] == {"upcoming_changes/c/six.md": [3]}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("said", [{"member": True}, {}])
def test_a_member_holds_a_note_in_each_way(tree, said, way):
    """A list that does not say who opened a pull request was made on purpose: it counts."""
    report = plan(read_notes(tree), [_pull(**said, **way)])
    assert "upcoming_changes/a/one.md" in {**report["claimed"], **report["busy"]}
    assert (report["open_prs"], report["not_by_members"]) == ([7], [])


def _raw(number=7, word="NONE", branch="somebody/r", kind="User", **more):
    """One entry of the list that GitHub gives."""
    head = {"repo": branch and {"full_name": branch}}
    return {"number": number, "title": "t", "body": "", "author_association": word, "user": {"type": kind}, "head": head, **more}


@pytest.mark.parametrize(
    ("pull", "expected"),
    [
        *[(_raw(word=word), True) for word in ("OWNER", "MEMBER", "COLLABORATOR")],
        *[(_raw(word=word), False) for word in ("NONE", "CONTRIBUTOR", "FIRST_TIMER", "FIRST_TIME_CONTRIBUTOR", "MANNEQUIN", "", "member", None)],
        # GitHub hides the membership from the one who asks; the branch is here.
        *[(_raw(word=word, branch=here), True) for word in ("CONTRIBUTOR", "NONE") for here in ("o/r", "O/R")],
        *[(_raw(branch=other), False) for other in ("o/r2", "x/r", "", None)],
        # A robot has its branches here, and is no member.
        *[(_raw(word=word, branch="o/r", kind="Bot"), False) for word in ("CONTRIBUTOR", "NONE", "MEMBER")],
        # The account, or the fork, is gone; or GitHub leaves something out.
        (_raw(user=None), False), (_raw(user=None, branch="o/r"), True), (_raw(head=None), False), ({}, False),
    ],
)
def test_who_is_a_member(pull, expected):
    assert nc["opened_by_member"](pull, "o/r") is expected


def _github(monkeypatch, pulls, files=("scikitplot/a/x.py",)):
    """Let ``gh`` give *pulls* on two pages; return the addresses it is asked for."""
    asked = []

    def run(words, **_how):
        asked.append(words[-1])
        pages = [[{"filename": one} for one in files]] if "/files" in words[-1] else [pulls[:2], pulls[2:]]
        return SimpleNamespace(returncode=0, stdout=json.dumps(pages), stderr="")

    monkeypatch.setitem(nc["fetch_open_prs"].__globals__, "shutil", SimpleNamespace(which=lambda _name: "gh"))
    monkeypatch.setitem(nc["fetch_open_prs"].__globals__, "subprocess", SimpleNamespace(run=run))
    return asked


def test_everybody_gets_the_same_plan(tree, monkeypatch):
    """GitHub says MEMBER to one and CONTRIBUTOR to another about the same person."""
    plans = []
    for word in ("MEMBER", "CONTRIBUTOR"):
        _github(monkeypatch, [_raw(7, word, "o/r", body=WAYS[0]["body"]), _raw(8, word, "o/r")])
        plans.append(plan(read_notes(tree), nc["fetch_open_prs"]("o/r")))
    assert plans[0] == plans[1]
    assert plans[0]["claimed"] == {"upcoming_changes/a/one.md": [7], "upcoming_changes/b/four.md": [7]}
    assert plans[0]["open_prs"] == [7, 8]


def test_only_the_files_of_those_that_hold_notes_are_read(tree, monkeypatch):
    """The answer about the files of the others changes nothing, so it is not waited for."""
    body = WAYS[0]["body"]
    asked = _github(monkeypatch, [_raw(1, body=body), _raw(2, "COLLABORATOR", body=body), _raw(3, "CONTRIBUTOR", body=body)])
    pulls = nc["fetch_open_prs"]("o/r")
    assert [one.split("?")[0] for one in asked] == ["repos/o/r/pulls", "repos/o/r/pulls/2/files"]
    assert [(one["number"], one["member"], one["files"]) for one in pulls] == [(1, False, []), (2, True, ["scikitplot/a/x.py"]), (3, False, [])]
    report = plan(read_notes(tree), pulls)
    assert (report["open_prs"], report["not_by_members"]) == ([2], [1, 3])
    assert report["claimed"] == {"upcoming_changes/a/one.md": [2], "upcoming_changes/b/four.md": [2]}


def test_a_pull_request_that_holds_nothing_is_shown(tree, capsys):
    path = tree / "prs.json"
    line = "Not opened by a member, so they hold no note: #8, #10. ("
    for mine, considered in (([_pull(9, member=True)], "#9"), ([], "none")):
        path.write_text(json.dumps([_pull(8, member=False, **WAYS[0]), *mine, _pull(10, member=False)]), encoding="utf-8")
        for more in ([], ["--slot", "1"]):
            assert main(["--root", str(tree), "--open-prs", str(path), *more]) == 0
            out = capsys.readouterr().out
            assert f"considered: {considered}.\n" in out and line in out
            assert "No open pull requests given" not in out, "the list was given, also when nobody on it counts"
    path.write_text(json.dumps([_pull(9, member=True)]), encoding="utf-8")
    assert main(["--root", str(tree), "--open-prs", str(path)]) == 0
    assert "Not opened by a member" not in capsys.readouterr().out


#: How a reader sees that a member opened a pull request: the rule of ``opened_by_member``, both halves of it.
WHO = ("Owner, Member or Collaborator stands beside the name, or its branch is in this repository", "robot is no member")
#: And why the word alone is not enough for somebody who has no program.
NO_LOGIN = "(without a login GitHub says only Contributor). A robot"
#: What a chat reads about a task that somebody has: the text, and words that it must have.
TEXTS = {
    ".claude/new-chat-template.md": (
        "each note an open pull request of a member claims or touches",
        "no open pull request of a member names or touches",
        "It holds the note when a member opened it: Owner, Member",
        *WHO, NO_LOGIN,
        "paths disjoint from other open pull requests of members. When you need a file that one of them changes",
    ),
    ".claude/many-chats.md": ("A member's draft pull request with `Claims: <note path>` holds a task",),
    "maintenances/MAINTAINING.md": (
        "None of them is named by an open pull request of a member",
        "When a member opened it, that draft is the lock",
        "whose branch is in this repository. A robot is no member.",
        "ask a member in your draft before you begin: the draft alone does not hold the note",
    ),
    "plugins/scikitplot-dev/skills/scikitplot-coordinating-chats/references/texts.md": (
        "does no open pull request of a member claim it?", *WHO, NO_LOGIN,
    ),
    ".claude/ui-audit-prompt.md": (
        "It leaves out what an open pull request of a member has claimed.",
        "look at the open pull requests of members yourself",
        "If two open ones of members have the same title, the lower number stays",
        *WHO, NO_LOGIN,
    ),
    "plugins/_shared/skills/scikitplot-engineering-rules/rules/delivery.md": (
        "it holds the note when a member opened it (Owner, Member",
        *WHO,
        "paths disjoint from other open pull requests of members; a needed file in one of them",
    ),
}


@pytest.mark.parametrize("text", TEXTS)
def test_the_texts_have_the_same_rule(text):
    said = " ".join((ROOT / text).read_text(encoding="utf-8").split())
    assert [words for words in TEXTS[text] if words not in said] == []


def test_who_takes_a_slot_is_told_when_the_draft_holds_it(tree):
    """Somebody from outside must not work for nothing: the line that asks for a draft says who holds the note."""
    said = nc["render"](plan(read_notes(tree), []))
    asked = [line for line in said.splitlines() if line.startswith("- claim: ")]
    assert asked, "the plan of this tree has a slot"
    for line in asked:
        assert "It holds the note when a member opened it. You are none? Ask a member there before you begin." in line


def test_member_is_the_same_word_in_many_chats():
    skill = ROOT / "plugins/scikitplot-dev/skills/scikitplot-coordinating-chats/scripts/many_chats.py"
    assert nc["MEMBERS"] == runpy.run_path(str(skill))["MEMBERS"]


def test_a_missing_list_differs_from_an_empty_one(tree):
    """``None`` marks the open pull requests unknown; ``[]`` means there are none."""
    unknown, empty = plan(read_notes(tree), None), plan(read_notes(tree), [])
    assert (unknown["open_prs_given"], empty["open_prs_given"]) == (False, True)
    assert unknown["open_prs"] == empty["open_prs"] == []
    assert unknown["slots"] == empty["slots"]
    assert unknown["fingerprint"] == empty["fingerprint"]
    assert "No open pull requests given" in nc["render"](unknown)
    assert "No open pull requests given" not in nc["render"](empty)


def _files(root, *paths):
    for rel in paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x\n", encoding="utf-8")


def _footprint(root, *names, area="scikitplot/a"):
    _note(root, "n.md", area=area, paths=names)
    return read_notes(root)[0]["footprint"]


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["_static/p.js"], ["scikitplot/a/_static/p.js"]),  # a file of the area
        (["_static/"], ["scikitplot/a/_static"]),  # a folder of the area
        (["_static"], ["scikitplot/a/_static"]),  # it exists, so it needs no slash
        (["README.md"], ["scikitplot/a/README.md"]),  # the area comes before the top
        (["pyproject.toml"], ["pyproject.toml"]),  # above the area: the top
        (["b/m.py"], ["scikitplot/b/m.py"]),  # above the area: the folder between
        (["../b/m.py"], ["scikitplot/b/m.py"]),
        (["./_static/p.js"], ["scikitplot/a/_static/p.js"]),
        (["new.py"], ["scikitplot/a"]),  # nowhere: the whole area
        (["gone/"], ["scikitplot/a"]),
        (["_static/*.js"], ["scikitplot/a"]),  # a pattern is no file
        (["../../../outside.txt"], ["scikitplot/a"]),  # never out of the repository
        (["/"], ["scikitplot/a"]),
    ],
)
def test_a_short_name_is_never_dropped(tmp_path, names, expected):
    """A top-level name beside it does not hide a short one."""
    root = tmp_path / "repo"
    _files(root, "scikitplot/a/_static/p.js", "scikitplot/a/README.md", "scikitplot/b/m.py",
           "README.md", "pyproject.toml", "../outside.txt")
    assert _footprint(root, *names) == expected
    if names != ["/"]:
        assert _footprint(root, "tools/t.py", *names) == sorted([*expected, "tools/t.py"])


def test_an_absolute_name_is_not_looked_up_outside_the_repository(tmp_path):
    root = tmp_path / "repo"
    _files(root, "../outside.txt")
    name = (tmp_path / "outside.txt").as_posix()
    assert _footprint(root, "tools/t.py", name) == ["scikitplot/a", "tools/t.py"]


def test_code_words_and_owner_records_stay_out(tmp_path):
    """A word without a slash or a file ending is a name only when it exists."""
    _files(tmp_path, "maintenances/a/x.md")
    words = ["_showThanks", "CLUSTERS", ".panel-hint", "pillow>=6.2.0", "corpus.LevenshteinRanker",
             "maintenances/a/", "maintenances/a/x.md", "maintenances/a/gone.md"]
    assert _footprint(tmp_path, "tools/t.py", *words) == ["tools/t.py"]


def test_the_whole_area_and_a_folder_count_with_a_shared_file_inside(tmp_path):
    """Only what lies in a shared place is shared, not the folder around it."""
    _files(tmp_path, "docs/source/apis_reference.py", "docs/source/whats_new/upcoming_changes/x.rst")
    assert _footprint(tmp_path, "tools/t.py", "new.rst", area="docs/source") == ["docs/source", "tools/t.py"]
    assert _footprint(tmp_path, "whats_new/", area="docs/source") == ["docs/source/whats_new"]
    shared = ["apis_reference.py", "whats_new/upcoming_changes/", "whats_new/upcoming_changes/x.rst"]
    assert _footprint(tmp_path, "tools/t.py", *shared, area="docs/source") == ["tools/t.py"]


def test_a_short_name_can_begin_like_a_top_folder(tmp_path):
    """The top comes first, then the area; a new file keeps the name it has."""
    _files(tmp_path, "scikitplot/a/tools/mine.py", "scikitplot/a/tools/both.py", "tools/both.py")
    assert _footprint(tmp_path, "tools/mine.py") == ["scikitplot/a/tools/mine.py"]
    assert _footprint(tmp_path, "tools/both.py") == ["tools/both.py"]
    assert _footprint(tmp_path, "tools/new.py") == ["tools/new.py"]


def test_a_module_can_be_named_without_its_ending(tmp_path):
    _files(tmp_path, "scikitplot/version.py")
    assert _footprint(tmp_path, "scikitplot/version", "scikitplot/new") == ["scikitplot/new", "scikitplot/version.py"]


def test_a_note_without_an_area_keeps_its_names(tmp_path):
    _files(tmp_path, "pyproject.toml")
    assert _footprint(tmp_path, "pyproject.toml", "gone.py", area="") == ["pyproject.toml"]


def test_an_open_pull_request_on_a_short_name_makes_the_note_busy(tmp_path):
    """The case that was seen: the note says ``_static/p.js``, the pull request the full path."""
    _files(tmp_path, "scikitplot/a/_static/p.js", "pyproject.toml")
    _note(tmp_path, "a/one.md", paths=["_static/p.js", "tools/t.py"])
    _note(tmp_path, "b/two.md", area="build/two", paths=["pyproject.toml", "tools/two.py"])
    _note(tmp_path, "c/three.md", area="build/three", paths=["pyproject.toml", "tools/three.py"])
    prs = [{"number": 1, "title": "t", "body": "Claims: none", "files": ["scikitplot/a/_static/p.js"]}]
    report = plan(read_notes(tmp_path), prs)
    assert report["busy"] == {"upcoming_changes/a/one.md": [1]}
    assert [s["path"] for s in report["slots"]] == ["upcoming_changes/b/two.md"]
    assert report["waiting"] == {"upcoming_changes/c/three.md": "upcoming_changes/b/two.md"}


def _order(root, **options):
    return [Path(s["path"]).stem for s in plan(read_notes(root), [], **options)["slots"]]


def test_what_repairs_comes_before_what_adds(tmp_path):
    _note(tmp_path, "a/adds.md", area="scikitplot/a", status="planned", extra='towncrier_type: "feature"\n')
    _note(tmp_path, "b/adds-much.md", area="scikitplot/b", extra='towncrier_type: "major-feature"\n')
    _note(tmp_path, "c/repairs.md", area="scikitplot/c", extra='towncrier_type: "fix"\n')
    _note(tmp_path, "z/hurts.md", area="scikitplot/z", kind="security", extra='towncrier_type: "feature"\n')
    assert _order(tmp_path) == ["hurts", "repairs", "adds", "adds-much"]


def test_a_planned_note_comes_first_among_its_equals(tmp_path):
    _note(tmp_path, "a/open.md", area="scikitplot/a")
    _note(tmp_path, "b/planned.md", area="scikitplot/b", status="planned")
    assert _order(tmp_path) == ["planned", "open"]


def test_a_small_note_comes_before_a_wide_one(tmp_path):
    _files(tmp_path, "scikitplot/a/x.py", "scikitplot/b/x.py", "scikitplot/c/x.py", "scikitplot/c/y.py")
    _note(tmp_path, "a/whole-folder.md", area="scikitplot/a")
    _note(tmp_path, "b/two-files.md", area="scikitplot/c", paths=["scikitplot/c/x.py", "scikitplot/c/y.py"])
    _note(tmp_path, "c/one-file.md", area="scikitplot/b", paths=["scikitplot/b/x.py"])
    assert _order(tmp_path) == ["one-file", "two-files", "whole-folder"]


@pytest.mark.parametrize("kind", ["maintenance", "enhancement"])
def test_a_kind_of_the_template_has_its_place(tmp_path, kind):
    _note(tmp_path, "a/rest.md", kind="other", area="scikitplot/a")
    _note(tmp_path, "b/known.md", kind=kind, area="scikitplot/b")
    assert _order(tmp_path) == ["known", "rest"]


def test_every_kind_of_the_template_is_ranked():
    choices = nc["template_choices"](Path(__file__).resolve().parents[4])
    assert set(choices["kind"]) == set(nc["KIND_ORDER"])
    assert set(nc["ADDING_TYPES"]) < set(choices["towncrier_type"])


def test_an_area_offers_only_its_own_notes(tmp_path):
    _files(tmp_path, "scikitplot/a/x.py", "scikitplot/b/x.py")
    _note(tmp_path, "scikitplot/a/in-the-folder.md", area="scikitplot")
    _note(tmp_path, "scikitplot/all/same-area.md", area="scikitplot/a")
    _note(tmp_path, "scikitplot/all/its-path.md", area="scikitplot", paths=["scikitplot/a/x.py", "scikitplot/b/x.py"])
    _note(tmp_path, "scikitplot/all/everything.md", area="scikitplot")
    _note(tmp_path, "scikitplot/ab/a-longer-name.md", area="scikitplot/ab")
    notes = {Path(n["path"]).stem: n for n in read_notes(tmp_path)}
    got = {stem for stem, note in notes.items() if nc["belongs"](note, "scikitplot/a/")}
    assert got == {"in-the-folder", "same-area", "its-path"}
    assert all(nc["belongs"](note, "scikitplot") for note in notes.values())
    report = plan(list(notes.values()), [], area="scikitplot/a")
    offered = {Path(p).stem for p in [s["path"] for s in report["slots"]] + list(report["waiting"])}
    assert offered == got


def test_a_note_that_waits_for_a_decision_is_listed_and_not_offered(tmp_path, capsys):
    asked = 'decision: "Which of the two names stays?"\n'
    _note(tmp_path, "a/names.md", area="scikitplot/a", extra=asked)
    _note(tmp_path, "b/free.md", area="scikitplot/b", extra='decision: ""\n')
    _note(tmp_path, "c/taken.md", area="scikitplot/c", extra=asked)
    prs = [{"number": 4, "title": "", "body": "Claims: upcoming_changes/c/taken.md", "files": []}]
    report = plan(read_notes(tmp_path), prs)
    assert [s["path"] for s in report["slots"]] == ["upcoming_changes/b/free.md"]
    assert report["decisions"] == {"upcoming_changes/a/names.md": "Which of the two names stays?"}
    assert report["claimed"] == {"upcoming_changes/c/taken.md": [4]}
    before = plan(read_notes(tmp_path), [])["fingerprint"]
    _note(tmp_path, "a/names.md", area="scikitplot/a")
    assert plan(read_notes(tmp_path), [])["fingerprint"] != before
    _note(tmp_path, "a/names.md", area="scikitplot/a", extra=asked)
    assert main(["--root", str(tmp_path)]) == 0
    assert "- `upcoming_changes/a/names.md`: Which of the two names stays?\n" in capsys.readouterr().out


HEAD = (
    'title: "<short title>"\nstatus: open\nkind: "<bug|other>"\narea: "<path or subsystem>"\n'
    'decision: ""\nrelease_note: "<required|optional|none>"\ntowncrier_type: "<fix|other>"\n'
)
GOOD = 'title: "t"\nstatus: open\nkind: "bug"\narea: "x"\nrelease_note: "none"\ntowncrier_type: "fix"\n'


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        (GOOD, []),
        (GOOD + 'decision: "Yes or no?"\n', []),
        (GOOD.replace('"bug"', '"bugs"'), ["4: kind 'bugs' is none of bug, other"]),
        (GOOD.replace("open", "done"), ["3: status 'done' is none of open, planned, in-progress, blocked, promoted"]),
        (GOOD.replace('title: "t"', 'title: ""'), ["2: 'title' is missing or empty"]),
        (GOOD.replace('area: "x"\n', ""), ["1: 'area' is missing or empty"]),
        (GOOD + "kind = bug\n", ["8: not a line 'name: \"value\"': 'kind = bug'"]),
        (GOOD + 'kind: "other"\n', ["8: a second 'kind'"]),
        (GOOD + 'decision: "Decide this."\n', ["8: a decision is one question of up to 160 characters"]),
        (GOOD + f'decision: "{"x" * 160}?"\n', ["8: a decision is one question of up to 160 characters"]),
    ],
)
def test_a_broken_head_is_named_with_its_line(tmp_path, capsys, head, expected):
    folder = tmp_path / "upcoming_changes/a"
    folder.mkdir(parents=True)
    (folder.parent / "TEMPLATE.md").write_text(f"---\n{HEAD}---\n", encoding="utf-8")
    (folder / "n.md").write_text(f"---\n{head}---\n\n# t\n", encoding="utf-8")
    want = [f"upcoming_changes/a/n.md:{line}" for line in expected]
    assert nc["note_problems"](tmp_path) == want
    assert main(["--root", str(tmp_path), "--check", "--json"]) == (1 if want else 0)
    assert json.loads(capsys.readouterr().out) == want


def test_a_note_without_a_head_is_named(tmp_path):
    folder = tmp_path / "upcoming_changes"
    folder.mkdir()
    (folder / "TEMPLATE.md").write_text(f"---\n{HEAD}---\n", encoding="utf-8")
    (folder / "n.md").write_text("# no head\n", encoding="utf-8")
    assert nc["note_problems"](tmp_path) == ["upcoming_changes/n.md:1: no front matter between two lines '---'"]
    assert main(["--root", str(tmp_path / "missing"), "--check"]) == 2


def test_a_byte_that_is_no_text_is_named_and_stops_nothing(tmp_path):
    """One such byte in any note stopped every command, without the name of the file."""
    folder = tmp_path / "upcoming_changes"
    folder.mkdir()
    (folder / "TEMPLATE.md").write_text(f"---\n{HEAD}---\n", encoding="utf-8")
    (folder / "n.md").write_bytes(f"---\n{GOOD}---\n\ntext\n".encode() + b"caf\xe9\n")
    assert nc["note_problems"](tmp_path) == ["upcoming_changes/n.md:11: byte 0xe9 is not UTF-8 text"]
    assert [note["path"] for note in read_notes(tmp_path)] == ["upcoming_changes/n.md"]


def test_no_two_tests_share_a_name():
    """The second of two equal names replaces the first, which then never runs."""
    names = re.findall(r"^def (test_\w+)", Path(__file__).read_text(encoding="utf-8"), re.MULTILINE)
    assert sorted(names) == sorted(set(names))
