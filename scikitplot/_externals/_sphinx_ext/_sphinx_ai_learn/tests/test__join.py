"""Two drafts of one topic, sent at the same time, become one record of a site."""

from __future__ import annotations

import copy
import json

import pytest

from _sphinx_ext._sphinx_ai_learn._generation import section_generation_id
from _sphinx_ext._sphinx_ai_learn._join import join_section, normalized_url, title_key
from _sphinx_ext._sphinx_ai_learn._materialize import canonical_record_json_files, load_content_tree, materialize
from _sphinx_ext._sphinx_ai_learn._publication_request_cli import plan_publication_request
from _sphinx_ext._sphinx_ai_learn._schema import LearnValidationError

#: Three times, the oldest first.
OLD, MIDDLE, NEW = (f"2026-09-{day}T12:10:00Z" for day in (18, 19, 20))


def text(identity="summary", body="", **more):
    return {"id": identity, "title": identity.title(), "body": body, "citations": [], "links": [], **more}


def topic(created_at, *sections, **more):
    return {"id": "topic-owls", "kind": "topic", "title": "Owls", "summary": "", "domains": [], "related": [], "created_at": created_at, "sections": list(sections), **more}


def version(name, created_at, body, **more):
    return {"id": f"generation-{name}", "created_at": created_at, "body": body, "citations": [], "links": [], "contributors": ["Ada"], **more}


def history(*versions, active=-1, identity="summary"):
    shown = versions[active]
    return {**text(identity, shown["body"]), "contributors": shown["contributors"], "citations": shown["citations"], "active_generation_id": shown["id"], "generations": list(versions)}


def write(root, *subjects, files=()):
    """Write each record into its folder, as the pull request of one person does."""
    everything = {path: raw for subject in subjects for path, raw in canonical_record_json_files(subject, ()).items()}
    for path, raw in {**everything, **{path: json.dumps(data).encode() for path, data in dict(files).items()}}.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(raw)
    return root


def record(root):
    (found,) = [row for row in load_content_tree(root).catalog["subjects"] if row["id"] == "topic-owls"]
    return found, {row["id"]: row for row in found["sections"]}


def bodies(section):
    return [row["body"] for row in section.get("generations", [])]


def test_two_drafts_of_one_topic_are_one_record(tmp_path):
    root = write(tmp_path, topic(NEW, text(body="Second."), text("habitat", "Woods."), summary="Birds.", domains=["birds"], related=[]),
                 topic(OLD, text(body="First."), text("food", "Mice."), domains=["animals"]))
    found, parts = record(root)
    # The oldest one gives the record its place and its age, and the other one completes it.
    assert (found["created_at"], found["summary"], found["domains"]) == (OLD, "Birds.", ["animals", "birds"])
    assert (parts["summary"]["body"], bodies(parts["summary"])) == ("Second.", ["First.", "Second."])
    # A part that only one of them has is there with its text.
    assert (parts["food"]["body"], parts["habitat"]["body"]) == ("Mice.", "Woods.")
    tree = load_content_tree(root)
    assert tree.joined == ("topic-owls",)
    assert len(tree.records) == 1
    assert tree.routes["topic-owls"].startswith("topics/20260918T121000Z-")


@pytest.mark.parametrize("turned", [False, True])
def test_the_order_of_the_files_changes_nothing(tmp_path, turned):
    rows = [topic(day, text(body=f"Of {day}.")) for day in (OLD, MIDDLE, NEW)]
    root = write(tmp_path / str(turned), *(rows[::-1] if turned else rows))
    _, parts = record(root)
    assert bodies(parts["summary"]) == [f"Of {day}." for day in (OLD, MIDDLE, NEW)]
    assert parts["summary"]["body"] == f"Of {NEW}."


def test_the_newest_text_that_was_shown_is_shown(tmp_path):
    """A reviewer chose an older version in one of them. This choice stays, and the newer choice of the other one wins."""
    chosen = history(version("a", OLD, "Chosen."), version("b", NEW, "Not chosen."), active=0)
    root = write(tmp_path, topic(OLD, chosen), topic(MIDDLE, history(version("c", MIDDLE, "Of the other."))))
    _, parts = record(root)
    assert parts["summary"]["body"] == "Of the other."
    assert bodies(parts["summary"]) == ["Chosen.", "Of the other.", "Not chosen."]


def test_the_same_text_is_there_once_with_everybody_who_sent_it(tmp_path):
    same = [version("a", OLD, "The same.", contributors=[name], citations=[{"source_id": name.lower(), "locator": "p. 1"}]) for name in ("Ada", "Grace")]
    sources = [{"id": name, "kind": "source", "title": name, "summary": "", "domains": [], "related": [], "created_at": OLD, "url": f"https://example.org/{name}", "sections": []} for name in ("ada", "grace")]
    root = write(tmp_path, *sources, topic(OLD, history(same[0])), topic(NEW, history(same[1])))
    _, parts = record(root)
    (only,) = parts["summary"]["generations"]
    assert only["contributors"] == ["Ada", "Grace"]
    assert [row["source_id"] for row in only["citations"]] == ["ada", "grace"]


def test_a_part_without_a_text_gives_its_references(tmp_path):
    source = {"id": "book", "kind": "source", "title": "Book", "summary": "", "domains": [], "related": [], "created_at": OLD, "url": "https://example.org/book", "sections": []}
    cites = [{"source_id": "book", "locator": "p. 7"}]
    review = {"at": NEW, "by": "Ada", "revision": "r1"}
    other = {"source_id": "book", "locator": "p. 1"}
    root = write(tmp_path, source, topic(OLD, text(citations=cites), text("notes", citations=cites)), topic(NEW, text(body="Here.", citations=[other], review=review), text("notes")))
    _, parts = record(root)
    assert parts["summary"]["citations"] == [other, *cites]
    # Somebody reviewed the first reference, and not the one that came.
    assert "review" not in parts["summary"]
    assert (parts["notes"]["body"], parts["notes"]["citations"], "generations" in parts["notes"]) == ("", cites, False)


@pytest.mark.parametrize(("change", "says"), [
    ({"title": "Barn owls"}, "about “Barn owls” (topic)"),
    ({"kind": "problem"}, "about “Owls” (problem)"),
])
def test_one_identifier_for_two_things_stops_the_build(tmp_path, change, says):
    root = write(tmp_path, topic(OLD), topic(NEW, **change))
    with pytest.raises(LearnValidationError, match="duplicate record id topic-owls") as caught:
        load_content_tree(root)
    assert "about “Owls” (topic)" in str(caught.value)
    assert says in str(caught.value)
    assert "Give one of them another id." in str(caught.value)


@pytest.mark.parametrize(("urls", "one"), [(("https://example.org/A/", "https://EXAMPLE.org/a"), True), (("https://example.org/a", "https://example.org/b"), False)])
def test_a_source_is_known_by_its_address(tmp_path, urls, one):
    rows = [{**topic(day), "kind": "source", "title": title, "url": url} for day, title, url in zip((OLD, NEW), ("Owls", "Owls, 2nd edition" if one else "Owls"), urls)]
    root = write(tmp_path, *rows)
    if one:
        assert len(load_content_tree(root).records) == 1
    else:
        with pytest.raises(LearnValidationError, match="duplicate record id"):
            load_content_tree(root)


def test_a_title_and_an_address_are_compared_without_what_makes_no_difference():
    assert title_key("  The  ＯＷＬＳ: life & food! ") == title_key("the owls life food")
    assert title_key("Eulen") != title_key("Eule")
    assert normalized_url(" https://Example.org/a/ ") == "https://example.org/a"
    assert title_key(None) == normalized_url(None) == ""


def test_a_vote_stays_with_its_text(tmp_path):
    rows = [topic(OLD, text(body="First.")), topic(NEW, text(body="Second."), text("habitat", "Woods."))]
    alone = [load_content_tree(write(tmp_path / name, row)) for name, row in zip("ab", rows)]
    votes = {}
    for tree in alone:
        (made,) = [row for row in tree.catalog["subjects"] if row["id"] == "topic-owls"]
        for section in (row for row in made["sections"] if row["body"]):
            request = {"contract": "learn.publication-request.v1", "action": "feedback", "base_revision": tree.catalog["revision"], "subject_id": "topic-owls", "section_id": section["id"],
                       "generation_id": section_generation_id(made, section), "feedback_id": f"feedback-{len(votes):048x}", "rating": 1, "feedback_mode": "quick"}
            for path, raw in plan_publication_request(tree.root, request)["files"].items():
                votes[path] = json.loads(raw)
    assert len(votes) == 3
    root = write(tmp_path / "both", *rows, files=votes)
    tree = load_content_tree(root)
    _, parts = record(root)
    assert sorted(tree.generation_feedback) == sorted(("topic-owls", name, row["id"]) for name in ("summary", "habitat") for row in parts[name]["generations"])
    # Sphinx watches the files that are there, and a page is not written again for a vote.
    assert all((tree.root / path).is_file() for path in tree.dependencies)
    (watched,) = tree.feedback_dependencies.values()
    assert sorted(watched) == sorted(str(root / path) for path in votes)
    assert not set(watched) & set(tree.dependencies)
    # The same vote twice is an error, as in one record.
    twice = {path.replace("20260920", "20260918") if "20260920" in path else path.replace("20260918", "20260920"): data for path, data in votes.items()}
    with pytest.raises(LearnValidationError, match="duplicate feedback identifier"):
        load_content_tree(write(root, files=twice))


def test_the_next_publication_writes_one_folder(tmp_path):
    root = write(tmp_path, topic(OLD, text(body="First."), text("food", "Mice.")), topic(NEW, text(body="Second.")))
    before = {path: path.read_bytes() for path in root.rglob("*.json")}
    tree, _ = materialize(root)
    # Building the site changes no file of the authors, and writes one page.
    assert {path: path.read_bytes() for path in root.rglob("*.json")} == before
    assert len(list(root.glob("topics/*/index.rst"))) == 1
    request = {"contract": "learn.publication-request.v1", "action": "publish", "base_revision": tree.catalog["revision"], "subject_id": "topic-owls", "section_id": "food", "section_title": "Food",
               "contributor": {"display_name": "Lin"}, "created_at": "2026-09-21T12:10:00Z", "draft": {"contract": "learn.section-draft.v2", "title": "Food", "body": "Voles."}}
    plan = plan_publication_request(root, request)
    assert all(name.startswith("topics/20260920T") for name in plan["deleted"])
    assert len(plan["deleted"]) == len([path for path in before if "20260920T" in str(path)])
    for name in plan["deleted"]:
        (root / name).unlink()
    for name, raw in plan["files"].items():
        (root / name).write_bytes(raw)
    healed = load_content_tree(root)
    assert (healed.joined, healed.catalog["revision"]) == ((), plan["revision"])
    _, parts = record(root)
    assert (bodies(parts["summary"]), bodies(parts["food"])) == (["First.", "Second."], ["Mice.", "Voles."])


def test_a_site_without_such_records_is_read_as_before(tmp_path):
    tree = load_content_tree(write(tmp_path, topic(OLD, text(body="First."))))
    assert (tree.joined, tree.moved, tree.files) == ((), {}, frozenset(tree.source_digests))


def test_a_draft_with_a_fault_is_named(tmp_path):
    root = write(tmp_path, topic(OLD, text(body="First.")), topic(NEW, text(body="Second.")))
    (path,) = root.glob("topics/20260920T*/summary.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    path.unlink()
    with pytest.raises(LearnValidationError, match=r"record topic-owls is missing section JSON topics/20260920T.*/summary\.json"):
        load_content_tree(root)
    data["section"]["citations"] = 5
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LearnValidationError, match="section.citations"):
        load_content_tree(root)


def test_what_was_given_is_not_changed():
    parts = [(topic(OLD), text(body="First.")), (topic(NEW), history(version("b", NEW, "Second.")))]
    given = copy.deepcopy(parts)
    join_section(parts)
    assert parts == given
