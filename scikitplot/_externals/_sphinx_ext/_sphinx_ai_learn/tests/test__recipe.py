"""How a text was made: the recipe from the draft of a studio to the page of a reader."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from _sphinx_ext._sphinx_ai_learn._materialize import canonical_record_json_files, load_content_tree
from _sphinx_ext._sphinx_ai_learn._publication_request_cli import plan_publication_request
from _sphinx_ext._sphinx_ai_learn._recipe import recipe_of, record_digest, shown_recipe, written_for
from _sphinx_ext._sphinx_ai_learn._schema import CATALOG_CONTRACT, LearnValidationError, checked_recipe, validate_catalog

STATIC = Path(__file__).resolve().parents[1] / "_static"
OWL = {"id": "topic-owl", "kind": "topic", "title": "Owls", "summary": "Birds of the night.", "domains": [], "related": [], "created_at": "2026-12-01T10:00:00Z",
       "sections": [{"id": "summary", "title": "Summary", "body": "They hunt at night.", "citations": [], "links": []}]}
BOOK = {"id": "source-book", "kind": "source", "title": "A Book of Owls", "summary": "On paper.", "url": "https://example.com/owls", "domains": [], "related": [],
        "created_at": "2026-12-01T09:00:00Z", "sections": []}
CHOICES = {"audiences": ["general", "beginner"], "purposes": ["understand"], "skills": ["explain"], "roles": ["explainer"]}
WISH = "Say it for my son Ada."


@pytest.fixture
def tree(tmp_path):
    for subject in validate_catalog({"contract": CATALOG_CONTRACT, "revision": "r", "subjects": [OWL, BOOK]})["subjects"]:
        for relative, raw in canonical_record_json_files(subject, ()).items():
            (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / relative).write_bytes(raw)
    return tmp_path


def revision(tree):
    return load_content_tree(tree).catalog["revision"]


def publish(tree, draft, *, base=None, **more):
    """Publish a draft as the workflow does, and return the plan."""
    base = base or revision(tree)
    request = {"contract": "learn.publication-request.v1", "action": "publish", "base_revision": base, "contributor": {"display_name": "Bo"}, "draft": draft, **more}
    plan = plan_publication_request(tree, request)
    for relative, raw in plan["files"].items():
        (tree / relative).parent.mkdir(parents=True, exist_ok=True)
        (tree / relative).write_bytes(raw)
    return plan


def part_draft(tree, *, minute=0, **facts):
    made = {"authorship": "ai-generated", "model": "lab/Small-1", "generated_at": f"2026-12-25T08:{minute:02}:00.000Z", "base_revision": revision(tree), "depth": "balanced",
            "context_ids": ["topic-owl", "source-book"], **CHOICES, **facts}
    return {"contract": "learn.section-draft.v2", "title": "Summary", "body": f"Text {minute}.", "instructions": WISH, "provenance": made}


def part_of(tree, name="summary"):
    (owl,) = (row for row in load_content_tree(tree).catalog["subjects"] if row["id"] == "topic-owl")
    return next(row for row in owl["sections"] if row["id"] == name)


HERE = {"subject_id": "topic-owl", "section_id": "summary", "section_title": "Summary"}


def test_a_version_of_a_text_keeps_what_it_was_made_from(tree):
    book = record_digest(BOOK)
    publish(tree, part_draft(tree), **HERE)
    old, new = part_of(tree)["generations"]
    assert new["recipe"] == {"from": [{"id": "topic-owl", "generation": old["id"]}, {"id": "source-book", "digest": book}], **CHOICES, "depth": "balanced"}
    assert "recipe" not in old
    # The next version has its own recipe, and this one keeps its own.
    publish(tree, part_draft(tree, minute=5, audiences=["expert"]), **HERE)
    rows = part_of(tree)["generations"]
    assert [row.get("recipe", {}).get("audiences") for row in rows] == [None, ["general", "beginner"], ["expert"]]
    assert rows[2]["recipe"]["from"][0]["generation"] == rows[1]["id"]


def test_what_the_author_told_the_model_stays_private_unless_the_author_says_otherwise(tree):
    plan = publish(tree, part_draft(tree), **HERE)
    assert not any(b"my son" in raw for raw in plan["files"].values())
    publish(tree, part_draft(tree, minute=5, public_instruction=f"  {WISH}\n"), **HERE)
    assert part_of(tree)["generations"][-1]["recipe"]["instruction"] == WISH


def test_what_is_not_known_for_sure_is_left_out(tree):
    """After another publication only the draft can tell which text of a record the model was given."""
    late = part_draft(tree, minute=9)
    publish(tree, part_draft(tree), **HERE)
    plan = publish(tree, late, base=late["provenance"]["base_revision"], **HERE)
    assert plan["review"]["stale_base"] is True
    assert part_of(tree)["generations"][-1]["recipe"]["from"] == [{"id": "topic-owl"}, {"id": "source-book"}]
    # A studio notes it, and so no publication of somebody else takes it away.
    first, second = (row["id"] for row in part_of(tree)["generations"][:2])
    noted = part_draft(tree, minute=12, context_marks={"source-book": "0123456789abcdef", "topic-owl": "f" * 16}, read_generation=first)
    publish(tree, part_draft(tree, minute=13), **HERE)
    publish(tree, noted, base=noted["provenance"]["base_revision"], **HERE)
    assert part_of(tree)["generations"][-1]["recipe"]["from"] == [{"id": "topic-owl", "generation": first}, {"id": "source-book", "digest": "0123456789abcdef"}]
    # A version that is not of this text, or no name at all, is not believed.
    for wrong in ("g-of-another-text", ["x"], None):
        late = {**noted, "body": f"Text {wrong}", "provenance": {**noted["provenance"], "read_generation": wrong}}
        publish(tree, late, base=noted["provenance"]["base_revision"], **HERE)
        assert part_of(tree)["generations"][-1]["recipe"]["from"][0] == {"id": "topic-owl"}
    # While nothing else was published, the records themselves count, and not what a draft claims.
    publish(tree, part_draft(tree, minute=14, context_marks={"source-book": "0" * 16}, read_generation=second), **HERE)
    assert part_of(tree)["generations"][-1]["recipe"]["from"][1] == {"id": "source-book", "digest": record_digest(BOOK)}
    # A part that nobody had written, and a draft of a studio that did not yet note its records.
    publish(tree, part_draft(tree), **{**HERE, "section_id": "pitfalls"})
    assert part_of(tree, "pitfalls")["generations"][0]["recipe"]["from"][0] == {"id": "topic-owl"}
    old = part_draft(tree, minute=11)
    del old["provenance"]["context_ids"]
    publish(tree, old, **HERE)
    assert part_of(tree)["generations"][-1]["recipe"] == {**CHOICES, "depth": "balanced"}


def test_the_same_draft_sent_twice_is_one_version_with_its_first_recipe(tree):
    draft = part_draft(tree)
    publish(tree, draft, **HERE)
    draft["provenance"]["public_instruction"] = WISH
    publish(tree, draft, base=draft["provenance"]["base_revision"], **HERE)
    rows = part_of(tree)["generations"]
    assert len(rows) == 2
    assert "instruction" not in rows[1]["recipe"]


def test_an_overview_and_a_new_record_keep_theirs(tree):
    overview = {"contract": "learn.page-overview-draft.v1", "body": "In short.", "model": "Small-1", "generated_at": "2026-12-25T08:00:00.000Z", "base_revision": revision(tree),
                "profile": CHOICES, "depth": "deep", "contexts": ["summary"], "source_ids": ["source-book"], "guidance": WISH, "context_ids": ["topic-owl", "source-book"]}
    publish(tree, overview, **HERE)
    recipe = part_of(tree)["generations"][-1]["recipe"]
    assert (recipe["depth"], recipe["audiences"], [sorted(row) for row in recipe["from"]]) == ("deep", CHOICES["audiences"], [["id"], ["digest", "id"]])
    assert "instruction" not in recipe
    with pytest.raises(LearnValidationError, match="context_ids: context record 'source-gone' no longer exists"):
        publish(tree, {**overview, "base_revision": revision(tree), "context_ids": ["source-gone"]}, **HERE)

    facts = {"authorship": "ai-generated", "model": "Small-1", "generated_at": "2026-12-25T09:00:00.000Z", "base_revision": revision(tree), "profile": {**CHOICES, "depth": "concise"},
             "context_ids": ["source-book"], "instructions": WISH}
    draft = {"contract": "learn.record-creation-draft.v1", "kind": "topic", "title": "Eagle Owls", "summary": "Big ones.", "domains": [], "provenance": facts,
             "sections": [{"id": "size", "title": "Size", "body": "Large."}]}
    plan = publish(tree, draft, created_at="2026-12-25T09:00:00Z")
    (new,) = (row for row in load_content_tree(tree).catalog["subjects"] if row["title"] == "Eagle Owls")
    assert new["recipe"] == {"from": [{"id": "source-book", "digest": record_digest(BOOK)}], **CHOICES, "depth": "concise"}
    # It was written in one go, so its recipe stands once.
    texts = [row for row in new["sections"] if row["body"]]
    assert [row["generations"][0].get("recipe") for row in texts] == [None, None]
    assert not any(b"my son" in raw for raw in plan["files"].values())
    # The same title again: a new version of each part, and each has the recipe.
    again = {**draft, "provenance": {**facts, "generated_at": "2026-12-25T10:00:00.000Z", "base_revision": revision(tree), "public_instruction": WISH}}
    assert publish(tree, again, created_at="2026-12-25T10:00:00Z")["review"]["identity"] == "new-generation"
    (new,) = (row for row in load_content_tree(tree).catalog["subjects"] if row["title"] == "Eagle Owls")
    assert [row["generations"][-1]["recipe"]["instruction"] for row in new["sections"] if row["body"]] == [WISH, WISH]


@pytest.mark.parametrize(("contract", "kind", "rows"), [("learn.topic-prompt-draft.v1", "topic-prompt", "prompts"), ("learn.skill-draft.v1", "skill", "skills")])
def test_a_prompt_and_a_skill_keep_theirs(tree, contract, kind, rows):
    draft = {"contract": contract, "kind": kind, "title": "Name owls", "description": "Which owl?", "instruction": "Name it.",
             "provenance": {"authorship": "ai-generated", "model": "Small-1", "base_revision": revision(tree), "context_ids": ["source-book"], "profile": CHOICES, "instructions": WISH}}
    publish(tree, draft)
    (made,) = getattr(load_content_tree(tree), rows)
    assert made["recipe"]["audiences"] == CHOICES["audiences"]
    assert [row["id"] for row in made["recipe"]["from"]] == ["source-book"]
    assert "instruction" not in made["recipe"]
    # What a person wrote has none.
    draft = {**draft, "title": "Call owls", "provenance": {"authorship": "human", "profile": CHOICES}}
    publish(tree, draft)
    assert "recipe" not in getattr(load_content_tree(tree), rows)[-1]


def test_the_mark_of_a_record_changes_with_what_a_model_reads_of_it():
    mark = record_digest(OWL)
    assert re.fullmatch("[0-9a-f]{16}", mark)
    part = OWL["sections"][0]
    for same in ({"domains": ["birds"]}, {"related": ["source-book"]}, {"metrics": {"citations": 3}}, {"sections": [{**part, "contributors": ["Bo"]}, {"id": "pitfalls", "title": "Pitfalls", "body": ""}]}):
        assert record_digest({**OWL, **same}) == mark, same
    for other in ({"title": "Owl"}, {"summary": ""}, {"url": "https://example.com"}, {"instruction": "x"}, {"sections": []}, {"sections": [{**part, "body": "They sleep."}]}):
        assert record_digest({**OWL, **other}) != mark, other


def test_a_draft_that_says_nothing_has_no_recipe():
    for draft in ({}, {"provenance": {"model": "Small-1"}}, {"provenance": None, "guidance": WISH}):
        assert recipe_of(draft, {}, unchanged=True) == {}


@pytest.mark.parametrize("bad", [
    "x", {"by": "me"}, {"from": {}}, {"from": [{"digest": "0" * 16}]}, {"from": [{"id": "Owl"}]}, {"from": [{"id": "a", "digest": "z" * 16}]}, {"from": [{"id": "a", "digest": 3}]},
    {"from": [{"id": "a", "generation": "<b>"}]}, {"from": [{"id": "a", "title": "A"}]}, {"from": [{"id": "a"}, {"id": "a"}]}, {"from": [{"id": f"a{n}"} for n in range(65)]},
    {"audiences": ["General readers"]}, {"skills": [f"s{n}" for n in range(13)]}, {"depth": "<deep>"}, {"depth": ""}, {"instruction": ""}, {"instruction": "x" * 6001}, {"instruction": "a\x00b"}])
def test_only_what_a_studio_writes_is_a_recipe(bad):
    with pytest.raises(LearnValidationError, match="^here"):
        checked_recipe(bad, "here")


READERS = [
    ({"audiences": ["general"], "purposes": ["understand"], "depth": "balanced"}, "General readers, to understand · balanced"),
    ({"audiences": ["general", "young-learner", "decision-maker"], "purposes": ["compare", "apply"]}, "General readers, young learners and decision makers, to compare and apply"),
    ({"audiences": ["expert", "student"]}, "Experts and students"),
    ({"purposes": ["teach"], "depth": "deep"}, "To teach · deep"),
    ({"depth": "deep"}, "deep"),
    ({}, ""),
]


@pytest.mark.parametrize(("recipe", "words"), READERS)
def test_a_reader_is_told_for_whom_it_was_written(recipe, words):
    assert written_for(recipe) == words


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_the_author_reads_the_same_words_before_it_is_public():
    code = "const window = {}; " + (STATIC / "publication-box.js").read_text(encoding="utf-8") + f"process.stdout.write(JSON.stringify({json.dumps([row for row, _ in READERS])}.map(window.AI_LEARN_PUBLICATION_BOX.writtenFor)))"
    done = subprocess.run([shutil.which("node"), "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    assert json.loads(done.stdout) == [words for _, words in READERS]


def test_a_page_names_each_record_also_one_that_is_gone():
    own = {**OWL, "sections": [{"id": "summary", "generations": [{"id": "g1", "created_at": "2026-12-01T10:00:00Z"}]}]}
    recipe = {"from": [{"id": "topic-owl", "generation": "g1"}, {"id": "source-book", "digest": "0" * 16}, {"id": "source-gone"}], **CHOICES, "skills": ["evidence-audit", "gaps"]}
    shown = shown_recipe(recipe, {"topic-owl": own, "source-book": BOOK}, own=own)
    assert shown == {
        "records": [{"id": "topic-owl", "title": "Owls", "kind": "topic", "own": True, "date": "2026-12-01"},
                    {"id": "source-book", "title": "A Book of Owls", "kind": "source", "own": False, "date": ""},
                    {"id": "source-gone", "title": "source-gone", "kind": "", "own": False, "date": ""}],
        "written_for": "General readers and beginners, to understand", "lenses": "evidence audit and gaps · explainer", "instruction": ""}
    assert shown_recipe(None, {}) == shown_recipe({}, {}) == {}
