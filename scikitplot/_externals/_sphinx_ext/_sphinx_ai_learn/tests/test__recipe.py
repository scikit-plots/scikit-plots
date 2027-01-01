"""How a text was made: the recipe from the draft of a studio to the page of a reader."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

from _sphinx_ext._sphinx_ai_learn._form import KINDS, form_kind, section_form
from _sphinx_ext._sphinx_ai_learn._materialize import canonical_record_json_files, load_content_tree
from _sphinx_ext._sphinx_ai_learn._publication_request_cli import plan_publication_request
from _sphinx_ext._sphinx_ai_learn._recipe import recipe_of, record_digest, shown_recipe, written_for
from _sphinx_ext._sphinx_ai_learn._schema import CATALOG_CONTRACT, RECIPE_CHOICES, RECIPE_DEPTHS, LearnValidationError, checked_recipe, validate_catalog

STATIC = Path(__file__).resolve().parents[1] / "_static"
TEMPLATES = STATIC.parent / "_templates" / "learn"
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
    plan = publish(tree, part_draft(tree, request_id="call-1", own_notes=True), **HERE)
    whole = b"".join(plan["files"].values())
    # That there were notes is said, and not what they say. The number of the call belongs to who paid.
    assert (b"my son" in whole, b"call-1" in whole, part_of(tree)["generations"][-1]["recipe"]["notes"]) == (False, False, True)
    publish(tree, part_draft(tree, minute=5, public_instruction=f"  {WISH}\n"), **HERE)
    assert part_of(tree)["generations"][-1]["recipe"]["instruction"] == WISH
    # An instruction that was changed afterwards is not the one that the model got, and is told as such.
    publish(tree, part_draft(tree, minute=6, public_instruction=WISH, instruction_edited=True), **HERE)
    publish(tree, part_draft(tree, minute=7, instruction_edited=True), **HERE)
    told = [row["recipe"] for row in part_of(tree)["generations"][-3:]]
    assert [("instruction" in row, row.get("instruction_edited")) for row in told] == [(True, None), (True, True), (False, None)]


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
    # The model was also given the text of the part. The next version says which one it was.
    read = part_of(tree)["generations"][-1]["id"]
    publish(tree, {**overview, "body": "Shorter.", "generated_at": "2026-12-25T08:30:00.000Z", "base_revision": revision(tree), "contexts": ["summary", "sections"]}, **HERE)
    assert part_of(tree)["generations"][-1]["recipe"]["from"][0] == {"id": "topic-owl", "generation": read}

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


def part(name, body, **facts):
    """A part that was asked for alone, below the draft of a new record."""
    made = {"authorship": "ai-generated", "model": "lab/Other-2", "generated_at": "2026-12-26T08:00:00.000Z", "instructions": WISH, **facts}
    return {"id": name, "title": name.title(), "body": body, "provenance": made}


def draft_with(tree, *parts, title="Barn Owls", **more):
    """The overview was written by one model, and each of ``parts`` by its own."""
    made = {"authorship": "ai-generated", "model": "lab/Small-1", "generated_at": "2026-12-25T09:00:00.000Z", "base_revision": revision(tree), "profile": {**CHOICES, "depth": "deep"}, "instructions": WISH}
    return {"contract": "learn.record-creation-draft.v1", "kind": "topic", "title": title, "summary": "They hear a mouse.", "domains": [], "provenance": made,
            "sections": [{"id": "summary", "title": "Overview", "body": "They hear a mouse in the dark."}, *parts], **more}


PARTS = (part("eli14", "Think of a dish.", authorship="ai-assisted", profile={"audiences": ["beginner"]}, context_ids=["source-book"]),
         part("glossary", "Prey: what is hunted.", model="lab/Third-3", generated_at="2026-12-27T09:30:00Z"))


def shown(tree, title):
    """The model, the kind of author, the time and the readers of each text that a page shows."""
    (record,) = (row for row in load_content_tree(tree).catalog["subjects"] if row["title"] == title)
    found = {}
    for row in record["sections"]:
        if row["body"]:
            (now,) = (version for version in row["generations"] if version["id"] == row["active_generation_id"])
            assert now["body"] == row["body"]
            found[row["id"]] = (now["provenance"].get("model"), now["provenance"].get("authorship"), now["created_at"], now.get("recipe", {}).get("audiences"))
    return record, found


@pytest.mark.parametrize("title", ["Barn Owls", "Owls"])
def test_a_part_that_was_written_alone_names_its_own_writer(tree, title):
    """In a new record, and in one that the site has already."""
    draft = draft_with(tree, *PARTS, title=title)
    before = json.dumps(draft)
    plan = publish(tree, draft, created_at="2026-12-25T09:00:00Z")
    assert json.dumps(draft) == before
    is_new = title == "Barn Owls"
    assert (plan["review"]["identity"], plan["review"]["context_ids"]) == ("new-record" if is_new else "new-generation", ["source-book"])
    record, found = shown(tree, title)
    assert found["eli14"] == ("lab/Other-2", "ai-assisted", "2026-12-26T08:00:00Z", ["beginner"])
    assert found["glossary"] == ("lab/Third-3", "ai-generated", "2026-12-27T09:30:00Z", None)
    # A new record has the recipe of its overview once, for itself.
    assert found["summary"] == ("lab/Small-1", "ai-generated", "2026-12-25T09:00:00Z", None if is_new else CHOICES["audiences"])
    if is_new:
        assert (record["provenance"]["model"], record["recipe"]["audiences"]) == ("lab/Small-1", CHOICES["audiences"])
    (eli14,) = (row for row in record["sections"] if row["id"] == "eli14")
    assert eli14["generations"][-1]["recipe"]["from"] == [{"id": "source-book", "digest": record_digest(BOOK)}]
    assert eli14["contributors"] == ["Bo"]
    assert not any(b"my son" in raw for raw in plan["files"].values())


def test_a_draft_with_parts_that_is_sent_twice_adds_nothing(tree):
    draft = draft_with(tree, *PARTS)
    base = draft["provenance"]["base_revision"]
    publish(tree, draft, base=base, created_at="2026-12-25T09:00:00Z")
    first = shown(tree, "Barn Owls")
    publish(tree, draft, base=base, created_at="2026-12-25T09:00:00Z")
    assert shown(tree, "Barn Owls") == first
    assert [len(row["generations"]) for row in first[0]["sections"] if row["body"]] == [1, 1, 1]


@pytest.mark.parametrize("title", ["Barn Owls", "Owls"])
@pytest.mark.parametrize("is_older", [True, False])
def test_a_part_names_the_state_of_the_site_that_it_was_written_from(tree, title, is_older):
    """The site changed between the overview and the part. Each says which text its model has read."""
    before, old, now = revision(tree), record_digest(BOOK), {**BOOK, "summary": "On better paper."}
    for relative, raw in canonical_record_json_files(validate_catalog({"contract": CATALOG_CONTRACT, "revision": "r", "subjects": [OWL, now]})["subjects"][1], ()).items():
        (tree / relative).write_bytes(raw)
    after, new = revision(tree), record_digest(now)
    assert (before != after, old != new) == (True, True)
    base, mark = (before, old) if is_older else (after, new)
    draft = draft_with(tree, part("eli14", "Think of a dish.", context_ids=["source-book"], context_marks={"source-book": mark}, base_revision=base), title=title)
    draft["provenance"].update(base_revision=after if is_older else before, context_ids=["source-book"], context_marks={"source-book": new if is_older else old})
    plan = publish(tree, draft, base=draft["provenance"]["base_revision"], created_at="2026-12-25T09:00:00Z")
    assert plan["review"]["stale_base"] is not is_older
    record, _ = shown(tree, title)
    (eli14,) = (row for row in record["sections"] if row["id"] == "eli14")
    assert eli14["generations"][-1]["recipe"]["from"] == [{"id": "source-book", "digest": mark}]
    overview = record["recipe"] if title == "Barn Owls" else next(row for row in record["sections"] if row["id"] == "summary")["generations"][-1]["recipe"]
    assert overview["from"] == [{"id": "source-book", "digest": new if is_older else old}]


def test_a_part_without_a_usable_name_does_not_land_in_another_one(tree):
    draft = draft_with(tree)
    draft["sections"] = [part("日本", "Of Japan."), {"id": "中国", "title": "China", "body": "Of China."}, draft["sections"][0]]
    publish(tree, draft, created_at="2026-12-25T09:00:00Z")
    record, found = shown(tree, "Barn Owls")
    assert {row["id"]: (row["title"], row["body"], len(row["generations"])) for row in record["sections"] if row["body"]} == {
        "section-1": ("日本", "Of Japan.", 1), "section-2": ("China", "Of China.", 1), "summary": ("Overview", "They hear a mouse in the dark.", 1)}
    assert (found["section-1"][0], found["section-2"][0]) == ("lab/Other-2", "lab/Small-1")


@pytest.mark.parametrize(("kind", "name", "field"), [("topic", "knowledge-gaps", "evidence_gaps"), ("topic", "continue-learning", "related_questions"),
                                                     ("problem", "evidence-needed", "evidence_needed"), ("source", "metadata-review", "metadata_questions")])
def test_a_part_takes_the_place_of_a_list(tree, kind, name, field):
    draft = draft_with(tree, part(name, "By its own model."), kind=kind, **{field: ["From the list."]}, **({"url": "https://example.com/barn", "requires_metadata_review": True} if kind == "source" else {}))
    draft["sections"][0]["id"] = {"topic": "summary", "problem": "statement", "source": "overview"}[kind]
    publish(tree, draft, created_at="2026-12-25T09:00:00Z", metadata_reviewed=kind == "source")
    record, _ = shown(tree, "Barn Owls")
    (row,) = (row for row in record["sections"] if row["id"] == name)
    assert [version["body"] for version in row["generations"]] == ["By its own model."]


def test_a_source_with_parts_still_needs_its_review(tree):
    more = {"kind": "source", "url": "https://example.com/barn", "requires_metadata_review": True}
    draft = draft_with(tree, part("key-points", "It hears well."), **more)
    draft["sections"][0]["id"] = "overview"
    with pytest.raises(LearnValidationError, match="explicit Source metadata review"):
        publish(tree, draft, created_at="2026-12-25T09:00:00Z")
    publish(tree, draft, created_at="2026-12-25T09:00:00Z", metadata_reviewed=True)
    assert shown(tree, "Barn Owls")[1]["key-points"][0] == "lab/Other-2"


@pytest.mark.parametrize("title", ["Barn Owls", "Owls"])
@pytest.mark.parametrize(("parts", "says"), [
    ([part("summary", "Another one.")], "the overview has the one of the draft"),
    ([part("eli14", " ")], "text is required"),
    ([part("eli14", "One."), part("ELI14", "Two.")], "duplicate section identifier"),
    ([part("eli14", "One."), {"id": "eli14", "title": "Two", "body": "Two."}], "duplicate section identifier"),
    ([{**part("eli14", "One."), "provenance": "me"}], "expected object"),
    ([{**part("eli14", "One."), "html": "<b>"}], "unexpected or missing fields"),
    ([part("eli14", "One.", model="m" * 201)], "exceeds limit"),
    ([part("eli14", "One.", profile={"audiences": ["everybody"]})], "no choice of a studio"),
    ([part("eli14", "One.", context_ids=["topic-gone"])], "no longer exists"),
    ([part(f"part-{number}", "One.") for number in range(32)], "invalid list"),
    ([part("eli14", "One.", base_revision="yesterday")], "invalid base_revision"),
    ([part("eli14", "One.", base_revision=3)], "invalid base_revision"),
    (["text"], "expected object"),
])
def test_a_part_that_cannot_be_published_stops_the_whole_draft(tree, title, parts, says):
    before = {path: path.read_bytes() for path in tree.rglob("*.json")}
    with pytest.raises(LearnValidationError, match=says):
        publish(tree, draft_with(tree, *parts, title=title), created_at="2026-12-25T09:00:00Z")
    assert {path: path.read_bytes() for path in tree.rglob("*.json")} == before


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


ASKED = {"provenance": {"authorship": "ai-generated", "model": "Small-1", "context_ids": ["source-book"], "profile": CHOICES}}


@pytest.mark.parametrize(("contract", "kind", "rows", "name"), [
    ("learn.topic-prompt-draft.v1", "topic-prompt", "prompts", "name-owls"), ("learn.skill-draft.v1", "skill", "skills", "skill-name-owls")])
def test_a_file_that_is_applied_twice_makes_one_prompt_or_skill(tree, contract, kind, rows, name):
    first = revision(tree)
    draft = {"contract": contract, "kind": kind, "title": "Name owls", "description": "Which owl?", "instruction": "Name it.", **ASKED}
    assert publish(tree, draft, base=first)["review"]["identity"] == "new-record"
    # It says the same, whoever wrote it and with whatever settings.
    again = {**draft, "title": " Name owls", "provenance": {"authorship": "human"}}
    review = publish(tree, again, base=first)["review"]
    assert (review["identity"], review["subject_id"]) == ("same-definition", name)
    made = getattr(load_content_tree(tree), rows)
    assert [(row["id"], "recipe" in row) for row in made] == [(name, True)]
    # One word more makes another one.
    publish(tree, {**draft, "instruction": "Name it well."}, base=first)
    assert len(getattr(load_content_tree(tree), rows)) == 2


def test_a_published_text_holds_what_a_screen_shows_and_the_review_says_so(tree):
    """A request can reach the planner without the page, and a reviewer judges what a screen shows."""
    request = {"contract": "learn.publication-request.v1", "action": "publish", "base_revision": revision(tree), "contributor": {"display_name": "B\u00ado"},
               "draft": part_draft(tree), **HERE}
    clean = plan_publication_request(tree, {**request, "contributor": {"display_name": "Bo"}})
    request["draft"]["body"] = "Te\u200bxt 0.\U000e0061\U000e0062"
    before = json.dumps(request)
    plan = plan_publication_request(tree, request)
    assert plan["files"] == clean["files"]
    assert plan["review"] == {**clean["review"], "unseen_characters_removed": 4}
    assert "unseen_characters_removed" not in clean["review"]
    assert json.dumps(request) == before


@pytest.mark.parametrize("sign", ["\u200b", "\ufe0f", "\u115f", "\u200e"], ids=ascii)
@pytest.mark.parametrize("words", ["Use {} here.", "\u0645 {} \u0645"], ids=["latin", "arabic"])
def test_the_look_for_a_key_has_letters_alone(tree, sign, words):
    key = "ghp" + "_aB3dE5gH7jK9mN1pQ2rS4tU6vW8xY0zA1234"
    draft = {**part_draft(tree), "body": words.format(re.sub("([0-9_])", rf"\1{sign}", key))}
    with pytest.raises(LearnValidationError, match="a GitHub token"):
        publish(tree, draft, **HERE)


def test_an_old_draft_that_comes_again_does_not_take_back_a_newer_text(tree):
    first = revision(tree)
    ada, bo = part_draft(tree, minute=1), part_draft(tree, minute=2)
    publish(tree, ada, base=first, section_title="Old title", **{key: HERE[key] for key in ("subject_id", "section_id")})
    publish(tree, bo, base=first, **HERE)
    # Something was attached to the first one since.
    (path,) = (path for path in tree.rglob("*.json") if "Text 1." in path.read_text(encoding="utf-8"))
    record = json.loads(path.read_text(encoding="utf-8"))
    record["section"]["generations"][1]["links"] = [{"title": "Owls", "url": "https://example.com/owls"}]
    path.write_text(json.dumps(record), encoding="utf-8")
    assert (part_of(tree)["body"], part_of(tree)["title"], len(part_of(tree)["generations"][1]["links"])) == ("Text 2.", "Summary", 1)
    plan = publish(tree, ada, base=first, section_title="Old title", contributor={"display_name": "Cy"}, **{key: HERE[key] for key in ("subject_id", "section_id")})
    part = part_of(tree)
    assert (part["body"], part["title"], len(part["generations"])) == ("Text 2.", "Summary", 3)
    # Who sent it again has a part in it.
    assert part["generations"][1]["contributors"] == ["Bo", "Cy"]
    assert plan["files"]


def test_a_text_is_published_when_a_record_beside_it_was_removed(tree):
    draft = part_draft(tree, context_marks={"source-book": "0" * 16})
    shutil.rmtree(tree / "sources")
    publish(tree, draft, base=draft["provenance"]["base_revision"], **HERE)
    part = part_of(tree)
    assert part["body"] == "Text 0."
    assert [row["id"] for row in part["generations"][-1]["recipe"]["from"]] == ["topic-owl", "source-book"]
    overview = {"contract": "learn.page-overview-draft.v1", "body": "In short.", "generated_at": "2026-12-25T08:00:00.000Z"}
    for bad in (["x"] * 65, "topic-owl", [""], [7]):
        for draft in (part_draft(tree, minute=3, context_ids=bad), {**overview, "context_ids": bad}):
            with pytest.raises(LearnValidationError, match="provenance.context_ids"):
                publish(tree, draft, **HERE)


def test_a_version_that_is_younger_than_the_draft_was_not_read(tree):
    late = part_draft(tree, minute=1)
    publish(tree, part_draft(tree, minute=30), **HERE)
    old, young = part_of(tree)["generations"]
    for minute, said, read in ((1, young, {}), (2, old, {"generation": old["id"]})):
        draft = {**late, "body": f"Text {minute}.", "provenance": {**late["provenance"], "read_generation": said["id"], "generated_at": f"2026-12-25T08:0{minute}:00.000Z"}}
        publish(tree, draft, base=late["provenance"]["base_revision"], **HERE)
        (made,) = (row for row in part_of(tree)["generations"] if row["body"] == draft["body"])
        assert made["recipe"]["from"][0] == {"id": "topic-owl", **read}


@pytest.mark.parametrize("facts", [{"depth": "checked-by-the-maintainers"}, {"audiences": ["approved-by-the-ministry"]}, {"roles": ["professor"]}, {"skills": ["explain", 3]},
                                   {"purposes": "understand-it"}, {"advanced": {"strategy": "certified"}}])
def test_a_choice_that_no_studio_offers_is_no_fact_about_a_text(tree, facts):
    with pytest.raises(LearnValidationError, match="is no choice of a studio"):
        publish(tree, part_draft(tree, **facts), **HERE)


def test_the_choices_are_those_of_the_forms():
    """What a form offers for a text is what a published record may say about it, and nothing else."""
    env = Environment(loader=FileSystemLoader(str(TEMPLATES.parent)), autoescape=False)  # noqa: S701 - as Sphinx does
    for form in (*(form_kind(kind) for kind, row in KINDS.items() if row["group"] == "entry"), section_form()):
        html = env.from_string('{% import "learn/form-parts.html" as part %}{{ part.whom(form.lenses) }}{{ part.settings(form) }}').render(form=form)
        for name in ("audiences", "purposes", "skills", "roles"):
            offered = tuple(re.findall(rf'data-form-{name[:-1]}="([a-z-]+)"', html))
            assert set(offered) <= set(RECIPE_CHOICES[name]), (form["key"], name)
            assert len(offered) == len(set(offered)) > 1, (form["key"], name)
        assert re.findall('value="([a-z]+)" data-form-setting="depth"', html) == list(RECIPE_DEPTHS)
        assert re.findall('value="([a-z]+)" data-form-setting="strategy"', html) == ([] if form["key"] == "section" else ["balanced", *RECIPE_CHOICES["drafting"][:3]])
    # What was offered until December 2026 stands in published records, so none of it may go.
    assert RECIPE_CHOICES == {
        "audiences": ("general", "young-learner", "beginner", "student", "practitioner", "decision-maker", "educator", "researcher", "expert"),
        "purposes": ("understand", "apply", "teach", "compare", "research"),
        "skills": ("explain", "evidence-audit", "compare", "applications", "gaps", "structure"),
        "roles": ("explainer", "analyst", "skeptic", "practitioner", "educator", "research-scout"),
        "drafting": ("structured", "exploratory", "critical", "evidence-gaps", "review-questions"),
    }


def test_the_mark_of_a_record_changes_with_what_a_model_reads_of_it():
    # Of a topic a studio gives the title and the summary, of a source also its parts.
    assert record_digest({**OWL, "sections": []}) == record_digest(OWL)
    book = {**OWL, "kind": "source"}
    mark = record_digest(book)
    assert re.fullmatch("[0-9a-f]{16}", mark)
    part = OWL["sections"][0]
    for same in ({"domains": ["birds"]}, {"related": ["source-book"]}, {"metrics": {"citations": 3}}, {"sections": [{**part, "contributors": ["Bo"]}, {"id": "pitfalls", "title": "Pitfalls", "body": ""}]}):
        assert record_digest({**book, **same}) == mark, same
    for other in ({"title": "Owl"}, {"summary": ""}, {"url": "https://example.com"}, {"instruction": "x"}, {"sections": []}, {"sections": [{**part, "body": "They sleep."}]}):
        assert record_digest({**book, **other}) != mark, other
        if "sections" not in other:
            assert record_digest({**OWL, **other}) != record_digest(OWL), other


def test_a_draft_that_says_nothing_has_no_recipe():
    for draft in ({}, {"provenance": {"model": "Small-1"}}, {"provenance": None, "guidance": WISH}):
        assert recipe_of(draft, {}, unchanged=True) == {}


@pytest.mark.parametrize("bad", [
    "x", {"by": "me"}, {"from": {}}, {"from": [{"digest": "0" * 16}]}, {"from": [{"id": "Owl"}]}, {"from": [{"id": "a", "digest": "z" * 16}]}, {"from": [{"id": "a", "digest": 3}]},
    {"from": [{"id": "a", "generation": "<b>"}]}, {"from": [{"id": "a", "title": "A"}]}, {"from": [{"id": "a"}, {"id": "a"}]}, {"from": [{"id": f"a{n}"} for n in range(65)]},
    {"audiences": ["General readers"]}, {"skills": [f"s{n}" for n in range(13)]}, {"depth": "<deep>"}, {"depth": ""}, {"instruction": ""}, {"instruction": "x" * 6001}, {"instruction": "a\x00b"}, {"notes": "mine"}, {"notes": False}, {"instruction": "x", "instruction_edited": "no"}, {"drafting": ["Critical"]}])
def test_only_what_a_studio_writes_is_a_recipe(bad):
    with pytest.raises(LearnValidationError, match="^here"):
        checked_recipe(bad, "here")


READERS = [
    ({"audiences": ["general"], "purposes": ["understand"], "depth": "balanced"}, "General readers, to understand · some detail"),
    ({"audiences": ["expert"], "depth": "concise"}, "Experts · little detail"),
    ({"purposes": ["teach"], "depth": "deep"}, "To teach · much detail"),
    ({"audiences": ["general", "young-learner", "decision-maker"], "purposes": ["compare", "apply"]}, "General readers, young learners and decision makers, to compare and apply"),
    ({"audiences": ["expert", "student"]}, "Experts and students"),
    ({"depth": "deep"}, "much detail"),
    # A record that is already published may hold a value that no form offers any more.
    ({"depth": "exhaustive"}, "exhaustive"),
    ({"depth": "constructor"}, "constructor"),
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
    recipe = {"from": [{"id": "topic-owl", "generation": "g1"}, {"id": "source-book", "digest": "0" * 16}, {"id": "source-gone"}], **CHOICES, "skills": ["evidence-audit", "gaps"],
              "drafting": ["critical", "evidence-gaps"], "notes": True}
    shown = shown_recipe(recipe, {"topic-owl": OWL, "source-book": BOOK}, own=OWL, dates={"g1": "2026-12-01"})
    assert shown == {
        "records": [{"id": "topic-owl", "title": "Owls", "kind": "topic", "own": True, "date": "2026-12-01"},
                    {"id": "source-book", "title": "A Book of Owls", "kind": "source", "own": False, "date": ""},
                    {"id": "source-gone", "title": "source-gone", "kind": "", "own": False, "date": ""}],
        "written_for": "General readers and beginners, to understand", "lenses": "evidence audit and gaps · explainer · critical and evidence gaps", "instruction": "", "instruction_edited": False, "notes": True}
    assert shown_recipe(None, {}) == shown_recipe({}, {}) == {}
