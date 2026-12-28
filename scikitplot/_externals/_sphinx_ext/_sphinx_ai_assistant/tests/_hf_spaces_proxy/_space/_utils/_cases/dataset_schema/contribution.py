from __future__ import annotations

from ......_paths import RUNTIME_ROOT

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

HERE = Path(__file__).resolve().parent
ROOT = RUNTIME_ROOT
PROXY = ROOT / "_hf_spaces_proxy"

from ......._hf_spaces_proxy._space._utils import _dataset_schema as schema
from ......._hf_spaces_proxy._space import _server as proxy_app


@pytest.fixture(autouse=True)
def _dataset_schema_uses_ledger_review_mode(monkeypatch):
    # These cases validate schema/intake behavior, not provider-native review.
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_MODE", "ledger")


def _v4_conversation_payload(*, consent: str = "2.0.0") -> dict:
    return {
        "schemaVersion": 4,
        "consentFlag": True,
        "consentVersion": consent,
        "page": "https://example.test/docs/page",
        "model": None,
        "records": [
            {
                "recordType": "conversation",
                "message": "Useful multi-turn debugging example",
                "messages": [
                    {"role": "user", "content": "How do I debug this?", "ts": 10},
                    {
                        "role": "assistant",
                        "content": "Start with the failing boundary.",
                        "ts": 20,
                        "model": {"id": "m1", "provider": "p1", "model": "owner/m1", "label": "private", "endpoint": "https://user:pass@internal.example/?token=SECRET", "description": "private"},
                        "feedback": {
                            "ratingValue": 1,
                            "ratingLabel": "helpful",
                            "ratingMode": "quick",
                            "note": "good diagnostic sequence",
                        },
                    },
                    # Error/tool/system material is not part of the conversation record family.
                    {"role": "error", "content": "trace with accidental secret", "ts": 25},
                    {"role": "user", "content": "Then what?", "ts": 30},
                    {
                        "role": "assistant",
                        "content": "Verify the exact packaged bytes.",
                        "ts": 40,
                        "model": {"id": "m2", "provider": "p2", "model": "owner/m2", "info_url": "https://private.example/info"},
                        "feedback": None,
                    },
                ],
                # Unknown client fields must not become stored columns/capabilities.
                "deleteToken": "must-not-persist",
                "editToken": "must-not-persist",
            }
        ],
    }


def _legacy_v3_payload() -> dict:
    return {
        "schemaVersion": 3,
        "consentFlag": True,
        "consentVersion": "1.0.0",
        "page": "https://example.test/docs/page",
        "model": {"id": "legacy", "provider": "test", "model": "legacy/model"},
        "records": [
            {
                "answerIndex": 0,
                "query": "q",
                "answer": "a",
                "ratingValue": 1,
                "ratingLabel": "helpful",
                "ratingMode": "quick",
            }
        ],
    }


def _reset_state() -> None:
    proxy_app._contrib_quarantine.clear()
    proxy_app._contrib_rl.clear()
    proxy_app._contrib_update_rl.clear()


def test_schema_v5_conversation_is_one_ordered_record_with_per_message_evidence():
    payload = _v4_conversation_payload()
    row = schema.normalize_contribution_record(
        payload["records"][0],
        envelope=payload,
        server_ts_ms=100,
        submission_id="receipt",
    )
    assert schema.SCHEMA_VERSION == 5
    assert schema.RESERVED_CONSENT_VERSION == "2.0.0"
    assert row["recordType"] == "conversation"
    assert row["_dedup_key"] == "receipt:conversation"
    assert row["trainingStatus"] == "quarantined"
    assert row["query"] == ""
    assert row["answer"] == ""
    assert row["model"] is None
    assert row["modelEvidence"] == "client_reported_per_message"
    assert row["message"] == "Useful multi-turn debugging example"
    assert [m["role"] for m in row["messages"]] == ["user", "assistant", "user", "assistant"]
    assert row["messages"][1]["model"]["id"] == "m1"
    assert row["messages"][1]["model"]["endpoint"] is None
    assert row["messages"][1]["model"]["label"] is None
    assert row["messages"][3]["model"]["id"] == "m2"
    assert row["messages"][1]["feedback"]["ratingSlug"] == "helpful"
    assert row["messages"][1]["feedback"]["note"] == "good diagnostic sequence"
    assert "deleteToken" not in row and "editToken" not in row


def test_schema_v4_qa_preserves_existing_family_with_explicit_record_type():
    payload = {
        "schemaVersion": 4,
        "consentFlag": True,
        "consentVersion": "2.0.0",
        "page": "https://example.test/docs",
        "model": {"id": "m", "provider": "p", "model": "owner/m", "label": "private", "endpoint": "https://internal.example/?secret=x"},
        "records": [{"recordType": "qa", "answerIndex": 7, "query": "q", "answer": "a"}],
    }
    row = schema.normalize_contribution_record(
        payload["records"][0], envelope=payload, server_ts_ms=1, submission_id="r"
    )
    assert row["recordType"] == "qa"
    assert row["answerIndex"] == 7
    assert row["messages"] is None
    assert row["query"] == "q"
    assert row["answer"] == "a"
    assert row["modelEvidence"] == "client_reported"
    assert row["model"]["id"] == "m"
    assert row["model"]["provider"] == "p"
    assert row["model"]["model"] == "owner/m"
    assert row["model"]["endpoint"] is None
    assert row["model"]["label"] is None


def test_app_rejects_legacy_v3_and_requires_v2_consent_for_v4():
    """
    The route accepts the current contribution contract and nothing older.

    Pre-1.0 there is no dual-read path: a schemaVersion 3 submission is
    refused by name rather than normalized, so no client can keep sending a
    shape the dataset no longer means.
    """
    _reset_state()
    with TestClient(proxy_app.app) as client:
        legacy = client.post("/v1/contribute", json=_legacy_v3_payload())
        assert legacy.status_code == 422, legacy.text
        assert "schemaVersion must be 4" in legacy.text
        assert proxy_app._contrib_quarantine == {}

        wrong = client.post("/v1/contribute", json=_v4_conversation_payload(consent="1.0.0"))
        assert wrong.status_code == 422
        assert "Consent text changed" in wrong.text

        current = client.post("/v1/contribute", json=_v4_conversation_payload())
        assert current.status_code == 200, current.text
        assert current.json()["consentVersion"] == "2.0.0"


def test_app_quarantines_whole_conversation_as_exactly_one_record_and_delete_removes_active_copy():
    _reset_state()
    with TestClient(proxy_app.app) as client:
        created = client.post("/v1/contribute", json=_v4_conversation_payload())
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["rows"] == 1
        entry = proxy_app._contrib_quarantine[body["receiptId"]]
        assert len(entry["records"]) == 1
        row = entry["records"][0]
        assert row["recordType"] == "conversation"
        assert row["trainingStatus"] == "quarantined"
        assert row["_dedup_key"].endswith(":conversation")

        deleted = client.delete(
            f"/v1/contribute/{body['receiptId']}",
            headers={"X-Contribution-Delete-Token": body["deleteToken"]},
        )
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["status"] == "deleted"
        assert proxy_app._contrib_quarantine[body["receiptId"]]["records"] == []


def test_app_minimizes_contribution_model_metadata_and_sanitizes_page():
    _reset_state()
    payload = {
        "schemaVersion": 4,
        "consentFlag": True,
        "consentVersion": "2.0.0",
        "page": "https://user:pass@example.test/docs/page?token=SECRET#frag",
        "model": {
            "id": {"secret": "must-not-stringify"},
            "provider": "p",
            "model": "owner/m",
            "label": "private label",
            "endpoint": "https://user:pass@internal.example/v1?token=SECRET#frag",
            "info_url": "https://private.example/info",
            "description": "private operator note",
            "default": True,
        },
        "records": [
            {
                "recordType": "qa",
                "answerIndex": 0,
                "query": "q",
                "answer": "a",
                "ts": 10,
            }
        ],
    }
    with TestClient(proxy_app.app) as client:
        created = client.post("/v1/contribute", json=payload)
    assert created.status_code == 200, created.text
    entry = proxy_app._contrib_quarantine[created.json()["receiptId"]]
    row = entry["records"][0]
    assert row["page"] == "https://example.test/docs/page"
    assert row["model"]["id"] is None
    assert row["model"]["provider"] == "p"
    assert row["model"]["model"] == "owner/m"
    assert row["model"]["label"] is None
    assert row["model"]["endpoint"] is None
    assert row["model"]["info_url"] is None
    assert row["model"]["description"] is None
    assert row["model"]["default"] is None


def test_app_minimizes_per_message_models_for_whole_conversation():
    _reset_state()
    payload = _v4_conversation_payload()
    payload["page"] = "file:///private/work/docs/index.html?secret=x#frag"
    with TestClient(proxy_app.app) as client:
        created = client.post("/v1/contribute", json=payload)
    assert created.status_code == 200, created.text
    row = proxy_app._contrib_quarantine[created.json()["receiptId"]]["records"][0]
    assert row["page"] == ""
    assistant_models = [
        message["model"]
        for message in row["messages"]
        if message["role"] == "assistant" and message.get("model")
    ]
    assert assistant_models
    assert all(model["endpoint"] is None for model in assistant_models)
    assert all(model["info_url"] is None for model in assistant_models)
    assert all(model["description"] is None for model in assistant_models)
    assert all(model["label"] is None for model in assistant_models)


def test_contribution_update_ignores_noncanonical_model_transport_and_url_noise():
    _reset_state()
    payload = {
        "schemaVersion": 4,
        "consentFlag": True,
        "consentVersion": "2.0.0",
        "page": "https://example.test/docs/page?token=one#first",
        "model": {
            "id": "m",
            "provider": "p",
            "model": "owner/m",
            "endpoint": "https://internal.one/v1?token=SECRET",
        },
        "records": [
            {
                "recordType": "qa",
                "answerIndex": 0,
                "query": "q",
                "answer": "a",
                "ts": 10,
            }
        ],
    }
    with TestClient(proxy_app.app) as client:
        created = client.post("/v1/contribute", json=payload)
        assert created.status_code == 200, created.text
        body = created.json()
        changed_only_in_ignored_metadata = dict(payload)
        changed_only_in_ignored_metadata["page"] = (
            "https://user:pass@example.test/docs/page?token=two#second"
        )
        changed_only_in_ignored_metadata["model"] = {
            "id": "m",
            "provider": "p",
            "model": "owner/m",
            "label": "different private label",
            "endpoint": "https://internal.two/v1?token=OTHER",
            "description": "different private description",
        }
        updated = client.put(
            f"/v1/contribute/{body['receiptId']}",
            json=changed_only_in_ignored_metadata,
            headers={"X-Contribution-Delete-Token": body["deleteToken"]},
        )
    assert updated.status_code == 200, updated.text
    assert updated.json()["idempotentReplay"] is True
    assert updated.json()["reviewUpdate"] == "unchanged"


def test_contribution_rejects_non_string_page_metadata():
    _reset_state()
    payload = _v4_conversation_payload()
    payload["page"] = {"url": "https://example.test/docs"}
    with TestClient(proxy_app.app) as client:
        response = client.post("/v1/contribute", json=payload)
    assert response.status_code == 422
    assert "Contribution page is invalid" in response.text


def test_empty_or_non_training_conversation_messages_fail_closed():
    _reset_state()
    payload = _v4_conversation_payload()
    payload["records"][0]["messages"] = [
        {"role": "error", "content": "error only"},
        {"role": "system", "content": "system only"},
    ]
    with TestClient(proxy_app.app) as client:
        response = client.post("/v1/contribute", json=payload)
    assert response.status_code == 422
    assert "No valid contribution records" in response.text


def test_conversation_withdrawal_tombstone_uses_same_receipt_scoped_dedup_key():
    row = schema.normalize_contribution_withdrawal_record(
        "receipt:conversation", server_ts_ms=500
    )
    assert row["_dedup_key"] == "receipt:conversation"
    assert row["action"] == "withdraw"
    assert row["trainingStatus"] == "withdrawn"
    assert row["answerIndex"] is None
    assert row["messages"] is None


WRITER = {"id": "writer", "provider": "demo", "model": "demo/writer"}
SHORT = {"id": "short", "provider": "demo", "model": "demo/short"}
PRIVATE = {"label": "private", "endpoint": "https://user:pass@internal.example/?token=SECRET"}


def _answers(*models: dict, envelope: object = None) -> dict:
    """One Q&A record for each of *models*, which holds its field ``model`` or nothing."""
    return {
        "schemaVersion": 4,
        "consentFlag": True,
        "consentVersion": "2.0.0",
        "page": "https://example.test/docs",
        "model": envelope,
        "records": [
            {"recordType": "qa", "answerIndex": i, "query": f"q{i}", "answer": f"a{i}", **fields}
            for i, fields in enumerate(models)
        ],
    }


def _stored(payload: dict) -> list[tuple]:
    """Send *payload*, and send it again as a change: the names that the dataset gets."""
    seen = []
    _reset_state()
    with TestClient(proxy_app.app) as client:
        created = client.post("/v1/contribute", json=payload)
        assert created.status_code == 200, created.text
        receipt = created.json()
        entry = proxy_app._contrib_quarantine[receipt["receiptId"]]
        seen.append(entry["records"])
        changed = {**payload, "page": "https://example.test/other"}
        updated = client.put(
            f"/v1/contribute/{receipt['receiptId']}",
            json=changed,
            headers={"X-Contribution-Delete-Token": receipt["deleteToken"]},
        )
        assert updated.status_code == 200, updated.text
        seen.append(proxy_app._contrib_quarantine[receipt["receiptId"]]["records"])
    _reset_state()
    rows = [[(r["model"], r["modelEvidence"]) for r in records] for records in seen]
    assert rows[0] == rows[1]
    return [(m and m["model"], evidence) for m, evidence in rows[0]]


PER_RECORD = "client_reported_per_record"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        # A page of today. The envelope has a name only when it holds for all.
        (_answers({"model": WRITER}, {"model": SHORT}), [("demo/writer", PER_RECORD), ("demo/short", PER_RECORD)]),
        (_answers({"model": WRITER}, {"model": WRITER}, envelope=WRITER), [("demo/writer", PER_RECORD)] * 2),
        # The record comes first, also when it says that nobody knows.
        (_answers({"model": WRITER}, envelope=SHORT), [("demo/writer", PER_RECORD)]),
        (_answers({"model": None}, envelope=SHORT), [(None, None)]),
        # A page from before 2027: one name for all, and the row says so.
        (_answers({}, {}, envelope=SHORT), [("demo/short", "client_reported")] * 2),
        (_answers({}), [(None, None)]),
        # What is no name is not stored and does not stop the contribution.
        (_answers({"model": {**WRITER, "model": "x" * 513}}, envelope=SHORT), [(None, None)]),
        (_answers({"model": {**WRITER, "provider": "x" * 129}}, envelope=SHORT), [(None, None)]),
        (_answers({"model": {**WRITER, "model": ["demo/writer"]}}, envelope=SHORT), [(None, None)]),
        (_answers({"model": {**WRITER, "model": "demo/\nwriter"}}, envelope=SHORT), [(None, None)]),
        (_answers({"model": "demo/writer"}, envelope=SHORT), [(None, None)]),
        (_answers({"model": 7}, envelope=SHORT), [(None, None)]),
    ],
)
def test_a_record_names_the_model_of_its_own_answer(payload, expected):
    assert _stored(payload) == expected


def test_the_model_of_a_record_is_cleaned_as_the_one_of_a_message():
    payload = _answers({"model": {**WRITER, **PRIVATE}}, {}, envelope={**SHORT, **PRIVATE})
    clean = proxy_app._canonicalize_contribution_payload(payload)
    assert clean["records"][0]["model"] == WRITER
    assert clean["model"] == SHORT
    # The text of an older page stays as it is: the same request again is the same.
    assert clean["records"][1] == payload["records"][1]
    row = schema.normalize_contribution_record(payload["records"][0], envelope=payload, server_ts_ms=1)
    assert row["model"]["model"] == "demo/writer"
    assert "SECRET" not in str(clean) + str(row)
    assert "private" not in str(clean) + str(row)


def test_a_key_in_the_name_of_a_model_is_refused():
    key = "hf_" + "a1B2c3D4e5" * 4
    _reset_state()
    with TestClient(proxy_app.app) as client:
        refused = client.post("/v1/contribute", json=_answers({"model": {**WRITER, "model": key}}))
    assert refused.status_code == 422
    assert key not in refused.text
    assert not proxy_app._contrib_quarantine
