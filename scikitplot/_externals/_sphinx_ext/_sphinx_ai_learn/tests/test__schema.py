"""Normalized data-contract, graph-integrity, and draft semantics tests."""
from copy import deepcopy

import pytest

from _sphinx_ext._sphinx_ai_learn import _schema as schema


def catalog():
    return {
        "contract": schema.CATALOG_CONTRACT,
        "revision": "test-1",
        "subjects": [
            {
                "id": "topic-a",
                "kind": "topic",
                "title": "A",
                "sections": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "body": "<script>not executed</script>",
                        "citations": [
                            {"source_id": "source-a", "locator": "Section 1"}
                        ],
                    }
                ],
            },
            {
                "id": "source-a",
                "kind": "source",
                "title": "Source",
                "url": "https://example.org/a",
            },
        ],
    }


def draft():
    return {
        "contract": schema.CONTRIBUTION_CONTRACT,
        "draft_id": "draft-a",
        "base_revision": "empty",
        "subject": {
            "id": "topic-custom",
            "kind": "topic",
            "title": "A new title",
            "sections": [],
        },
        "section": {
            "id": "custom-section",
            "title": "My question",
            "body": "My answer",
            "citations": [],
        },
        "authorship": "human",
    }


def test_independent_custom_topic_draft():
    result = schema.validate_contribution(draft())
    assert result["subject"]["id"] == "topic-custom"
    assert result["section"]["id"] == "custom-section"
    assert "trainingStatus" not in result


def test_normalization_does_not_mutate_input():
    value = catalog()
    before = deepcopy(value)
    result = schema.validate_catalog(value)
    result["subjects"][0]["sections"][0]["body"] = "changed"
    assert value == before


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.update(contract="learn.catalog.v999"),
        lambda x: x["subjects"].append(x["subjects"][0]),
        lambda x: x["subjects"][0].update(id="../escape"),
        lambda x: x["subjects"][0].update(related=["missing"]),
        lambda x: x["subjects"][0]["sections"][0]["citations"][0].update(
            source_id="topic-a"
        ),
        lambda x: x["subjects"][0]["sections"].append(
            x["subjects"][0]["sections"][0]
        ),
        lambda x: x["subjects"][0].update(title="A\nB"),
        lambda x: x["subjects"][0].update(trainingStatus="eligible"),
    ],
)
def test_rejects_invalid_catalog_graph(mutate):
    value = catalog()
    mutate(value)
    with pytest.raises(schema.LearnValidationError):
        schema.validate_catalog(value)




def test_unknown_related_error_names_subject_and_targets():
    value = catalog()
    value["subjects"][0]["related"] = ["missing-b", "missing-a"]
    with pytest.raises(
        schema.LearnValidationError,
        match=r"subject\.related: topic-a -> unknown target missing-b[\s\S]*subject\.related: topic-a -> unknown target missing-a",
    ):
        schema.validate_catalog(value)

def test_only_current_normalized_catalog_contract_is_accepted():
    for old in ("learn.catalog.v1", "learn.catalog.v2"):
        value = catalog()
        value["contract"] = old
        with pytest.raises(schema.LearnValidationError, match="unsupported version"):
            schema.validate_catalog(value)


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "http://example.org",
        "https://name:pass@example.org",
        "https://example.org:99999",
        "https://exa mple.org",
        "https://example.org/\nsecret",
    ],
)
def test_rejects_active_or_credentialed_urls(url):
    with pytest.raises(schema.LearnValidationError):
        schema.public_url(url)


@pytest.mark.parametrize(
    "field,value",
    [
        ("trainingStatus", "eligible"),
        ("consentFlag", True),
        ("status", "published"),
        ("repository", "attacker/repo"),
    ],
)
def test_drafts_cannot_grant_training_or_publication(field, value):
    value_draft = draft()
    value_draft[field] = value
    with pytest.raises(schema.LearnValidationError):
        schema.validate_contribution(value_draft)


def test_revision_and_identity_survive_title_change():
    value = draft()
    first = schema.validate_contribution(value)
    value["subject"]["title"] = "A better custom title"
    second = schema.validate_contribution(value)
    assert first["subject"]["id"] == second["subject"]["id"]
    assert first["draft_id"] == second["draft_id"]


def test_optional_authors_are_bounded_plain_text_metadata():
    value = catalog()
    value["subjects"][0]["authors"] = ["Ask Plaat"]
    assert schema.validate_catalog(value)["subjects"][0]["authors"] == ["Ask Plaat"]
    value["subjects"][0]["authors"] = ["Ask Plaat", "Ask Plaat"]
    with pytest.raises(schema.LearnValidationError, match="duplicate display names"):
        schema.validate_catalog(value)
    value["subjects"][0]["authors"] = ["Ask Plaat", "ask plaat"]
    with pytest.raises(schema.LearnValidationError, match="duplicate display names"):
        schema.validate_catalog(value)
    value["subjects"][0]["authors"] = ["x" * 81]
    with pytest.raises(schema.LearnValidationError, match="invalid text length"):
        schema.validate_catalog(value)




def test_section_contributors_are_bounded_plain_text_public_credit():
    value = catalog()
    section = value["subjects"][0]["sections"][0]
    section["contributors"] = ["Ada", "DataFox"]
    normalized = schema.validate_catalog(value)
    assert normalized["subjects"][0]["sections"][0]["contributors"] == [
        "Ada",
        "DataFox",
    ]
    bad = deepcopy(value)
    bad["subjects"][0]["sections"][0]["contributors"] = ["Ada", "ada"]
    with pytest.raises(schema.LearnValidationError, match="duplicate display names"):
        schema.validate_catalog(bad)
    bad = deepcopy(value)
    bad["subjects"][0]["sections"][0]["contributors"] = ["x" * 81]
    with pytest.raises(schema.LearnValidationError):
        schema.validate_catalog(bad)


def test_section_generation_ledger_requires_active_projection_without_embedded_feedback():
    value = catalog()
    section = value["subjects"][0]["sections"][0]
    section["contributors"] = ["Ada"]
    section["active_generation_id"] = "generation-aaaaaaaaaaaaaaaa"
    section["generations"] = [
        {
            "id": "generation-aaaaaaaaaaaaaaaa",
            "created_at": "2026-09-27T03:00:00Z",
            "body": section["body"],
            "citations": deepcopy(section["citations"]),
            "links": [],
            "contributors": ["Ada"],
        }
    ]
    normalized = schema.validate_catalog(value)["subjects"][0]["sections"][0]
    assert normalized["active_generation_id"] == "generation-aaaaaaaaaaaaaaaa"
    assert "feedback" not in normalized["generations"][0]

    bad = deepcopy(value)
    bad["subjects"][0]["sections"][0]["generations"][0]["feedback"] = []
    with pytest.raises(schema.LearnValidationError, match="unexpected"):
        schema.validate_catalog(bad)

    bad = deepcopy(value)
    bad["subjects"][0]["sections"][0]["body"] = "projection drift"
    with pytest.raises(schema.LearnValidationError, match="must match active generation"):
        schema.validate_catalog(bad)


def test_social_links_and_trending_metrics_are_bounded():
    value = catalog()
    value["subjects"][0]["metrics"] = {"hackernews": 210, "github": 0}
    value["subjects"][0]["sections"].append(
        {
            "id": "hackernews",
            "title": "HackerNews",
            "body": "",
            "links": [
                {
                    "title": "Dream-RSI",
                    "url": "https://news.ycombinator.com/item?id=49726955",
                    "meta": "(210 points, 51 comments)",
                }
            ],
        }
    )
    result = schema.validate_catalog(value)["subjects"][0]
    assert result["metrics"]["hackernews"] == 210
    assert result["sections"][-1]["links"][0]["url"].startswith(
        "https://news.ycombinator.com/"
    )
    bad = deepcopy(value)
    bad["subjects"][0]["metrics"]["hackernews"] = -1
    with pytest.raises(schema.LearnValidationError, match="non-negative"):
        schema.validate_catalog(bad)
    bad = deepcopy(value)
    bad["subjects"][0]["sections"][-1]["links"][0]["url"] = "javascript:alert(1)"
    with pytest.raises(schema.LearnValidationError):
        schema.validate_catalog(bad)


SHA = "ab" * 32


def with_media(kind, media, **more):
    """A catalog with one record of *kind* that names *media*."""
    row = {"id": f"{kind}-a", "kind": kind, "title": kind, "created_at": "2026-09-22T00:00:00Z", "media": media, **more}
    return {"contract": schema.CATALOG_CONTRACT, "revision": "r", "subjects": [row]}


@pytest.mark.parametrize(("kind", "media"), [
    ("audio", {"src": "/_static/learn/a.mp3", "duration_seconds": 123}),
    ("audio", {"src": "/_static/a.ogg"}),
    ("audio", {"path": f"audio/ab/{SHA}.mp3", "bytes": 73421, "duration_seconds": 1.5}),
    ("document", {"src": "/_static/a.md"}),
    ("document", {"path": f"document/ab/{SHA}.pdf", "bytes": 1}),
    ("video", {"youtube_id": "abcdefghijk"}),
    ("video", {"youtube_id": "abcdefghijk", "path": f"video/ab/{SHA}.mp4", "bytes": 9, "duration_seconds": 60}),
    ("video", {"src": "/_static/a.webm"}),
    ("whiteboard", {"path": f"image/ab/{SHA}.png", "bytes": 9, "alt": "A", "caption": "Why"}),
    ("whiteboard", {"image": "/_static/a.svg", "alt": "A", "images": [{"path": f"image/ab/{SHA}.webp", "bytes": 9, "alt": "B"}]}),
])
def test_a_file_is_in_the_site_or_in_a_store(kind, media):
    # With a file of its own, a film or a drawing needs no page elsewhere.
    (row,) = schema.validate_catalog(with_media(kind, media))["subjects"]
    assert row["media"] == media
    assert "url" not in row


@pytest.mark.parametrize(("kind", "media", "message"), [
    ("audio", {}, "either src"),
    ("audio", {"src": "/_static/a.mp3", "path": f"audio/ab/{SHA}.mp3", "bytes": 9}, "either src"),
    ("audio", {"src": "/_static/a.mp3", "bytes": 9}, "either src"),
    ("audio", {"src": "https://example.org/a.mp3"}, "a file of this site"),
    ("audio", {"src": "/_static/../secret.mp3"}, "a file of this site"),
    ("audio", {"src": "/_static/a.exe"}, "one of mp3"),
    ("audio", {"path": f"audio/ab/{SHA}.mp3"}, "bytes"),
    ("audio", {"path": f"audio/ab/{SHA}.mp3", "bytes": 0}, "bytes"),
    ("audio", {"path": f"audio/ab/{SHA}.mp3", "bytes": True}, "bytes"),
    ("audio", {"path": f"video/ab/{SHA}.mp4", "bytes": 9}, "expected audio/"),
    ("audio", {"path": f"audio/cd/{SHA}.mp3", "bytes": 9}, "sha256"),
    ("audio", {"path": f"../audio/ab/{SHA}.mp3", "bytes": 9}, "sha256"),
    ("audio", {"path": f"audio/ab/{SHA.upper()}.mp3", "bytes": 9}, "sha256"),
    ("audio", {"path": f"audio/ab/{SHA}.html", "bytes": 9}, "sha256"),
    ("audio", {"path": 7, "bytes": 9}, "sha256"),
    ("audio", {"src": "/_static/a.mp3", "duration_seconds": 0}, "duration"),
    ("audio", {"src": "/_static/a.mp3", "youtube_id": "abcdefghijk"}, "unexpected"),
    ("document", {"src": "/_static/a.html"}, "one of pdf"),
    ("document", {"src": "/_static/a.md", "duration_seconds": 3}, "unexpected"),
    ("video", {"youtube_id": "<script>"}, "11 characters"),
    ("video", {}, "url"),
    ("whiteboard", {"path": f"image/ab/{SHA}.png", "bytes": 9}, "unexpected or missing"),
    ("whiteboard", {"alt": "A"}, "either image"),
    ("whiteboard", {"path": f"image/ab/{SHA}.png", "bytes": 9, "alt": "A",
                    "images": [{"path": f"image/ab/{SHA}.png", "bytes": 9, "alt": "B"}]}, "same picture"),
    ("topic", {"src": "/_static/a.mp3"}, "has no file"),
])
def test_a_file_that_nobody_could_find_or_trust_is_refused(kind, media, message):
    with pytest.raises(schema.LearnValidationError, match=message):
        schema.validate_catalog(with_media(kind, media))


@pytest.mark.parametrize("kind", ["audio", "document"])
def test_a_recording_and_a_document_are_nothing_without_a_file(kind):
    value = with_media(kind, None)
    del value["subjects"][0]["media"]
    with pytest.raises(schema.LearnValidationError, match="needs a file"):
        schema.validate_catalog(value)


def test_a_film_without_a_file_is_a_link():
    value = with_media("video", None, url="https://example.org/film")
    del value["subjects"][0]["media"]
    (row,) = schema.validate_catalog(value)["subjects"]
    assert row["url"] == "https://example.org/film" and "media" not in row


def test_the_line_below_the_title_is_short_and_optional():
    topic = {"id": "topic-a", "kind": "topic", "title": "A"}
    assert "lead" not in schema.validate_subject(topic)
    # An empty one stays, so a publication does not take it out of the file.
    assert [schema.validate_subject({**topic, "lead": text})["lead"] for text in ("", " In short. ")] == ["", "In short."]
    assert len(schema.validate_subject({**topic, "lead": "x" * schema.MAX_LEAD_CHARS})["lead"]) == 500
    for wrong in ("x" * 501, "two\nlines", None, 5):
        with pytest.raises(schema.LearnValidationError, match=r"subject\.lead"):
            schema.validate_subject({**topic, "lead": wrong})
