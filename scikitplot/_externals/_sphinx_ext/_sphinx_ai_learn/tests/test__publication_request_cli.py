"""Publication requests: one subject, many generations; stale bases replan.

These run in a documentation checkout (the canonical ``learn-ai`` tree is
needed) and skip in the library checkout, like the other publication tests.
"""

from __future__ import annotations

import json

import pytest

import _learn_site
from _sphinx_ext._sphinx_ai_learn._materialize import load_content_tree
from _sphinx_ext._sphinx_ai_learn._publication import MAX_OPERATIONS
from _sphinx_ext._sphinx_ai_learn._publication_cli import _write_bundle
from _sphinx_ext._sphinx_ai_learn._publication_request_cli import plan_publication_request
from _sphinx_ext._sphinx_ai_learn._schema import LearnValidationError


def _json_only_copy(tmp_path):
    root = tmp_path / "learn-ai"
    for source in _learn_site.content_root().rglob("*.json"):
        target = root / source.relative_to(_learn_site.content_root())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    return root


def _apply(root, plan):
    for relative in plan["deleted"]:
        (root / relative).unlink(missing_ok=True)
    for relative, raw in plan["files"].items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def _revision(root):
    return load_content_tree(root).catalog["revision"]


def bayes_draft(revision, *, title="Bayesian Regression", summary=None, generated_at=None):
    """The Topic draft made on the template site on 2026-12-21 (bodies shortened)."""
    return {
        "contract": "learn.record-creation-draft.v1",
        "kind": "topic",
        "title": title,
        "summary": summary or (
            "Bayesian regression places probability distributions over model "
            "parameters, so estimation expresses uncertainty instead of one point."
        ),
        "domains": ["statistics", "machine-learning"],
        "sections": [
            {"id": "what-is-bayesian-regression", "title": "What is Bayesian regression?",
             "body": "Parameters are random quantities described by distributions."},
            {"id": "key-concepts", "title": "Key concepts in plain language",
             "body": "Prior, likelihood and posterior."},
        ],
        "evidence_gaps": ["No authoritative sources were supplied."],
        "related_questions": ["How do you choose a prior distribution?"],
        "provenance": {
            "authorship": "ai-generated",
            "model": "MiniMaxAI/MiniMax-M3",
            "generated_at": generated_at or "2026-12-21T14:47:57.505Z",
            "base_revision": revision,
            "context_ids": ["topic-bayesian-regression"],
        },
    }


def request_for(draft, revision, **extra):
    return {
        "contract": "learn.publication-request.v1",
        "action": "publish",
        "draft": draft,
        "base_revision": revision,
        "created_at": "2026-12-21T14:47:57Z",
        "artifact_id": "auto",
        "author": "community",
        "default_enabled": False,
        **extra,
    }


def _section(plan, subject, section_id):
    """The planned file of one section; record folders are not named by ID."""
    assert plan["affected_ids"] == [subject]
    (name,) = [n for n in plan["files"] if n.endswith(f"/{section_id}.json")]
    return json.loads(plan["files"][name])["section"]


@pytest.fixture
def root(tmp_path):
    root = _json_only_copy(tmp_path)
    subjects = {row["id"] for row in load_content_tree(root).catalog["subjects"]}
    if "topic-bayesian-regression" not in subjects:
        pytest.skip("this documentation site has no topic-bayesian-regression")
    return root


# --- one subject, many generations ------------------------------------------


def _existing_generations(root, subject, section_id):
    """Return the generation IDs (or one ``accepted`` text) a section has now."""
    for path in root.rglob(f"{section_id}.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("record_id") != subject:
            continue
        section = data["section"]
        if "generations" in section:
            return [g["id"] for g in section["generations"]]
        return ["accepted"] if section.get("body") else []
    return []



def test_the_bayesian_draft_becomes_generations_of_the_existing_topic(root):
    revision = _revision(root)
    plan = plan_publication_request(root, request_for(bayes_draft(revision), revision))
    review = plan["review"]
    assert (review["identity"], review["subject_id"]) == ("new-generation", "topic-bayesian-regression")
    assert review["stale_base"] is False
    assert review["context_ids"] == ["topic-bayesian-regression"]
    # Only the existing record's files change; no new record appears.
    assert plan["affected_ids"] == ["topic-bayesian-regression"]
    before = _existing_generations(root, "topic-bayesian-regression", "summary")
    summary = _section(plan, "topic-bayesian-regression", "summary")
    # Every accepted text is kept and exactly one is added, whatever the site
    # already published (learn#64 added one to this very topic).
    after = {g["id"]: g for g in summary["generations"]}
    assert set(before) < set(after) and len(after) == len(before) + 1
    (added,) = [after[i] for i in after if i not in before]
    assert added["body"].startswith("Bayesian regression places probability")
    assert added["provenance"]["model"] == "MiniMaxAI/MiniMax-M3"
    new_section = _section(plan, "topic-bayesian-regression", "what-is-bayesian-regression")
    assert new_section["title"] == "What is Bayesian regression?"
    gaps = _section(plan, "topic-bayesian-regression", "knowledge-gaps")
    active_gap = next(g for g in gaps["generations"] if g["id"] == gaps["active_generation_id"])
    assert "No authoritative sources" in active_gap["body"]


@pytest.mark.parametrize("title", ["bayesian regression", "Bayesian  Regression!", "BAYESIAN-REGRESSION"])
def test_title_spelling_does_not_make_a_new_subject(root, title):
    revision = _revision(root)
    plan = plan_publication_request(root, request_for(bayes_draft(revision, title=title), revision))
    assert plan["review"]["subject_id"] == "topic-bayesian-regression"


def test_as_new_record_creates_a_separate_record(root):
    revision = _revision(root)
    plan = plan_publication_request(
        root, request_for(bayes_draft(revision), revision, as_new_record=True)
    )
    assert plan["review"] == {**plan["review"], "identity": "new-record",
                              "subject_id": "topic-bayesian-regression-2"}
    with pytest.raises(LearnValidationError, match="as_new_record: expected true or false"):
        plan_publication_request(root, request_for(bayes_draft(revision), revision, as_new_record="yes"))


def test_explicit_ids_never_overwrite(root):
    revision = _revision(root)
    with pytest.raises(LearnValidationError, match="'topic-bayesian-regression' is taken"):
        plan_publication_request(
            root, request_for(bayes_draft(revision), revision, artifact_id="topic-bayesian-regression")
        )
    plan = plan_publication_request(
        root, request_for(bayes_draft(revision), revision, artifact_id="topic-bayes-intro")
    )
    assert plan["review"]["subject_id"] == "topic-bayes-intro"


def test_a_published_open_problem_and_its_topic_show_each_other(root):
    """The whole way: a draft about a topic, the review, and the catalog that the site is built from."""
    revision = _revision(root)
    draft = {key: value for key, value in bayes_draft(revision, title="Which prior fits few data?").items() if key not in {"evidence_gaps", "related_questions"}}
    plan = plan_publication_request(root, request_for({**draft, "kind": "problem"}, revision))
    assert plan["review"]["identity"] == "new-record"
    _apply(root, plan)
    catalog = {row["id"]: row for row in load_content_tree(root).catalog["subjects"]}
    problem = catalog[plan["review"]["subject_id"]]
    assert (problem["kind"], problem["related"]) == ("problem", ["topic-bayesian-regression"])


def test_a_new_subject_is_still_a_new_record(root):
    revision = _revision(root)
    draft = bayes_draft(revision, title="Hamiltonian Monte Carlo for Beginners")
    plan = plan_publication_request(root, request_for(draft, revision))
    assert plan["review"]["identity"] == "new-record"
    assert plan["review"]["subject_id"] == "topic-hamiltonian-monte-carlo-for-beginners"


# --- many contributors: stale bases replan, real conflicts fail -------------


def test_two_contributors_on_one_subject_both_land(root):
    revision = _revision(root)
    first = plan_publication_request(
        root, request_for(bayes_draft(revision), revision, contributor={"display_name": "Ada"})
    )
    second_request = request_for(
        bayes_draft(revision, summary="A second contributor's summary of Bayesian regression.",
                    generated_at="2026-12-21T15:00:00Z"),
        revision,
        contributor={"display_name": "Lin"},
    )
    _apply(root, first)  # the first merges; the second was made from the old catalog
    second = plan_publication_request(root, second_request)
    assert second["review"]["stale_base"] is True
    assert second["review"]["generated_against"] == revision
    summary = _section(second, "topic-bayesian-regression", "summary")
    credits = [g["contributors"] for g in summary["generations"]]
    assert credits[-2:] == [["Ada"], ["Lin"]]


def test_an_unrelated_merge_does_not_invalidate_a_draft(root):
    revision = _revision(root)
    other = plan_publication_request(
        root, request_for(bayes_draft(revision, title="Variational Inference Basics"), revision)
    )
    _apply(root, other)
    plan = plan_publication_request(
        root, request_for(bayes_draft(revision, title="Gibbs Sampling Basics"), revision)
    )
    assert plan["review"]["stale_base"] is True
    assert plan["review"]["identity"] == "new-record"


def test_a_missing_context_record_is_a_real_conflict(root):
    revision = _revision(root)
    draft = bayes_draft(revision)
    draft["provenance"]["context_ids"] = ["topic-that-was-deleted"]
    with pytest.raises(LearnValidationError, match="'topic-that-was-deleted' no longer exists"):
        plan_publication_request(root, request_for(draft, revision))


@pytest.mark.parametrize("bad", [["x"] * 65, "topic-x", [""], [7]])
def test_context_ids_are_validated(root, bad):
    revision = _revision(root)
    draft = bayes_draft(revision)
    draft["provenance"]["context_ids"] = bad
    with pytest.raises(LearnValidationError, match="context_ids"):
        plan_publication_request(root, request_for(draft, revision))


@pytest.mark.parametrize("bad", ["main", "tree-123", "tree-" + "g" * 16, ""])
def test_base_revision_must_be_a_tree_revision(root, bad):
    draft = bayes_draft(bad)
    with pytest.raises(LearnValidationError, match="base_revision"):
        plan_publication_request(root, request_for(draft, bad))


# --- idempotency --------------------------------------------------------------


def test_the_same_request_plans_the_same_bytes(root):
    revision = _revision(root)
    request = request_for(bayes_draft(revision), revision)
    assert plan_publication_request(root, request)["files"] == plan_publication_request(root, request)["files"]


def test_replaying_a_merged_request_adds_no_generation(root):
    revision = _revision(root)
    request = request_for(bayes_draft(revision), revision, contributor={"display_name": "Ada"})
    _apply(root, plan_publication_request(root, request))
    after_first = _revision(root)
    again = plan_publication_request(root, request)
    # The same generation identity: nothing new is planned for it.
    assert again["revision"] == after_first
    assert not again["files"] or all(
        len(json.loads(raw).get("section", {}).get("generations", [None, None])) == 2
        for name, raw in again["files"].items() if name.endswith("/summary.json")
    )


def test_too_many_sections_for_one_publication(root):
    revision = _revision(root)
    draft = bayes_draft(revision)
    draft["sections"] = [
        {"id": f"part-{i}", "title": f"Part {i}", "body": f"Body {i}."}
        for i in range(MAX_OPERATIONS)
    ]
    with pytest.raises(LearnValidationError, match=f"more than {MAX_OPERATIONS} sections"):
        plan_publication_request(root, request_for(draft, revision))


# --- the review bundle carries the decision -----------------------------------


def test_bundle_manifest_records_the_decision(root, tmp_path):
    revision = _revision(root)
    plan = plan_publication_request(root, request_for(bayes_draft(revision), revision))
    manifest = _write_bundle(plan, tmp_path / "bundle", "docs/source/learn-ai")
    assert manifest["contract"] == "learn.publication-review-bundle.v2"
    assert manifest["review"]["identity"] == "new-generation"
    assert manifest["review"]["subject_id"] == "topic-bayesian-regression"


def test_a_source_is_the_same_subject_by_url_and_keeps_its_review_gate(root):
    revision = _revision(root)
    source = next(
        (row for row in load_content_tree(root).catalog["subjects"]
         if row["kind"] == "source" and row.get("url")), None)
    if source is None:
        pytest.skip("this documentation site has no source with a URL")
    draft = {
        "contract": "learn.record-creation-draft.v1",
        "kind": "source",
        "title": "A different title for the same source",
        "summary": "A newer overview of this source.",
        "domains": [],
        "sections": [],
        "url": source["url"].rstrip("/").upper() if source["url"].startswith("HTTP") else source["url"] + "/",
        "metadata_questions": ["Is the version still current?"],
        "requires_metadata_review": True,
        "provenance": {"generated_at": "2026-12-21T16:00:00Z", "base_revision": revision},
    }
    with pytest.raises(LearnValidationError, match="metadata review is required"):
        plan_publication_request(root, request_for(draft, revision))
    plan = plan_publication_request(root, request_for(draft, revision, metadata_reviewed=True))
    assert (plan["review"]["identity"], plan["review"]["subject_id"]) == ("new-generation", source["id"])
    overview = _section(plan, source["id"], "overview")
    active = next(g for g in overview["generations"] if g["id"] == overview["active_generation_id"])
    assert active["body"] == "A newer overview of this source."


def test_a_hand_chosen_id_is_found_by_its_title(root):
    revision = _revision(root)
    subjects = {row["id"]: row for row in load_content_tree(root).catalog["subjects"]}
    if "topic-lda-qda" not in subjects:
        pytest.skip("this documentation site has no topic-lda-qda")
    draft = bayes_draft(revision, title="linear and quadratic discriminant analysis")
    draft["provenance"]["context_ids"] = []
    plan = plan_publication_request(root, request_for(draft, revision))
    assert plan["review"]["subject_id"] == "topic-lda-qda"


def test_long_titles_sharing_a_prefix_are_different_subjects(root):
    revision = _revision(root)
    first_title = "When should probability calibration be re-checked under covariate shift"
    second_title = "When should probability calibration be re-checked under label shift"
    first = bayes_draft(revision, title=first_title)
    first["provenance"]["context_ids"] = []
    _apply(root, plan_publication_request(root, request_for(first, revision)))
    second = bayes_draft(revision, title=second_title)
    second["provenance"]["context_ids"] = []
    plan = plan_publication_request(root, request_for(second, revision))
    assert plan["review"]["identity"] == "new-record"


@pytest.mark.parametrize(
    ("created", "other", "same"),
    [
        ("Ağaç türleri", "ağaç TÜRLERİ!", True),
        ("Ağaç türleri", "Çiçek türleri", False),
        ("植物の分類", "植物の分類", True),
        ("植物の分類", "動物の分類", False),
        ("Straße", "STRASSE", True),
    ],
)
def test_titles_in_any_script_keep_their_identity(root, created, other, same):
    revision = _revision(root)
    first = bayes_draft(revision, title=created)
    first["provenance"]["context_ids"] = []
    _apply(root, plan_publication_request(root, request_for(first, revision, as_new_record=True)))
    second = bayes_draft(revision, title=other)
    second["provenance"]["context_ids"] = []
    plan = plan_publication_request(root, request_for(second, revision))
    assert (plan["review"]["identity"] == "new-generation") is same
