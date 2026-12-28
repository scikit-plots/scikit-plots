"""A contribution or a rating that was sent: changing it, and withdrawing it."""
from __future__ import annotations

import asyncio
import dataclasses
import re
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from ....._paths import RUNTIME_ROOT
from ......_hf_spaces_proxy._space import _server as proxy
from ......_hf_spaces_proxy._space._utils import _storage as st
from ......_hf_spaces_proxy._space._utils._contribution_ledger import (
    MemoryContributionLedger,
)


def _contribution(text: str) -> dict:
    return {
        "schemaVersion": 4,
        "consentFlag": True,
        "consentVersion": proxy.RESERVED_CONSENT_VERSION,
        "records": [
            {"recordType": "qa", "query": "What?", "answer": text, "message": ""}
        ],
    }


def _rating(text: str) -> dict:
    return {
        "schemaVersion": 1,
        "consentFlag": True,
        "consentVersion": "2.0.0",
        "trainingConsentFlag": True,
        "trainingConsentVersion": "1.0.0",
        "feedbackId": "feedback-event-1",
        "feedbackChainId": "feedback-event-1",
        "prevFeedbackId": None,
        "prevFeedbackIds": [],
        "editCount": 0,
        "answerIndex": 2,
        "ratingValue": 1,
        "ratingLabel": "helpful",
        "ratingTitle": "Helpful",
        "ratingMode": "quick",
        "ratingScaleMin": -1,
        "ratingScaleMax": 1,
        "message": text,
        "query": "What does this page cover?",
        "answer": "It covers the documented API.",
        "model": {"provider": "huggingface", "model": "Qwen/test"},
        "page": "https://docs.example.test/page",
        "ts": 1_788_138_000_000,
    }


#: What differs between the two: route, text, header, hourly setting, store.
KINDS = {
    "contribution": SimpleNamespace(
        url="/v1/contribute",
        body=_contribution,
        header="X-Contribution-Delete-Token",
        hourly="CONTRIBUTION_UPDATE_RATE_LIMIT_PER_HOUR",
        new="_contrib_rl",
    ),
    "rating": SimpleNamespace(
        url="/v1/feedback/review",
        body=_rating,
        header="X-Feedback-Review-Token",
        hourly="FEEDBACK_REVIEW_UPDATE_RATE_LIMIT_PER_HOUR",
        new="_feedback_review_rl",
    ),
}


class _Storage:
    """Stands in for the repository; keeps every text that was stored."""

    def __init__(self):
        self.primary = SimpleNamespace(provider="huggingface", branch="main")
        self.texts: list[bytes] = []
        self.tries = 0
        self.closed: list[str] = []
        self.answers = True

    def set_client(self, client):
        pass

    async def initialize(self):
        pass

    async def close(self):
        pass

    def manifest(self):
        return {"targets": []}

    def primary_ready(self):
        return True

    def _review(self, receipt_id, content=b""):
        return st.ReviewReceipt(
            provider="huggingface",
            target_id="hf-primary",
            repo="org/dataset",
            base_branch="main",
            review_branch=f"review-{receipt_id}",
            review_key=receipt_id,
            review_id="45",
            review_url="https://huggingface.co/datasets/org/dataset/discussions/45",
            status="closed" if receipt_id in self.closed else "open",
            record_id=st.record_id_for(content),
            path=f"pending/{receipt_id}.jsonl",
        )

    async def _store(self, *, receipt_id, content, **_kwargs):
        self.tries += 1
        # A repository takes its time, so other requests come in between.
        await asyncio.sleep(0.01)
        if not self.answers:
            raise st.StorageWriteError("UNAVAILABLE", transient=True)
        self.texts.append(content)
        return self._review(receipt_id, content)

    async def _get(self, receipt_id, **_kwargs):
        return self._review(receipt_id)

    async def _close(self, receipt_id, **_kwargs):
        self.closed.append(receipt_id)
        return "closed"

    open_contribution_review = update_contribution_review = _store
    open_feedback_review = update_feedback_review = _store
    get_contribution_review = get_feedback_review = _get
    close_contribution_review = close_feedback_review = _close

    def holds(self, text: str) -> bool:
        return text.encode() in self.texts[-1]


@pytest.fixture
def storage(monkeypatch):
    fake = _Storage()
    monkeypatch.setattr(proxy, "_STORAGE", fake)
    monkeypatch.setattr(proxy, "_SHARED_RATE_LIMITER", None)
    for name in ("CONTRIBUTION", "FEEDBACK_REVIEW"):
        ledger = MemoryContributionLedger(
            max_pending_entries=100, max_pending_bytes=5_000_000, max_receipts=200
        )
        monkeypatch.setattr(proxy, f"_{name}_LEDGER", ledger)
        monkeypatch.setattr(proxy, f"_{name}_LEDGER_READY", True)
        monkeypatch.setattr(proxy, f"_{name}_LEDGER_CONFIG_ERROR", "")
    monkeypatch.setattr(proxy, "CONTRIBUTION_REVIEW_MODE", "provider-pr")
    monkeypatch.setattr(proxy, "FEEDBACK_REVIEW_MODE", "provider-pr")
    for name in (
        "_contrib_rl",
        "_contrib_update_rl",
        "_feedback_review_rl",
        "_feedback_review_update_rl",
    ):
        monkeypatch.setattr(proxy, name, {})
    return fake


@pytest.fixture(params=sorted(KINDS))
def kind(request):
    return KINDS[request.param]


@pytest.fixture
def client(storage):
    with TestClient(proxy.app) as test_client:
        yield test_client


def _send(client, kind, text="first"):
    """Send a new one; return its address and the header that manages it."""
    answer = client.post(kind.url, json=kind.body(text))
    assert answer.status_code == 200, answer.text
    receipt = answer.json()
    return (
        f"{kind.url}/{receipt['receiptId']}",
        {kind.header: receipt["deleteToken"]},
    )


def _change(client, kind, sent, text):
    return client.put(sent[0], json=kind.body(text), headers=sent[1])


def test_a_few_corrections_are_all_kept(client, kind, storage):
    sent = _send(client, kind)
    for number in range(2, 8):
        answer = _change(client, kind, sent, f"version {number}")
        assert answer.status_code == 200, answer.text
        assert answer.json()["reviewUpdate"] == "updated"
        assert answer.json()["reviewRevision"] == number
        assert storage.holds(f"version {number}")
    # They take nothing away from what the reader may send anew.
    assert [count for count, _since in getattr(proxy, kind.new).values()] == [1]


def test_changes_have_an_hourly_number(client, kind, storage, monkeypatch):
    monkeypatch.setattr(proxy, kind.hourly, 2)
    sent, other = _send(client, kind), _send(client, kind, "another")
    assert _change(client, kind, sent, "second").status_code == 200
    assert _change(client, kind, other, "second of the other").status_code == 200
    stored = len(storage.texts)

    later = _change(client, kind, sent, "third")
    assert later.status_code == 429
    assert later.headers["retry-after"] == "3600"
    assert len(storage.texts) == stored

    # The same text is no change, and a new one has a number of its own.
    same = _change(client, kind, sent, "second")
    assert same.status_code == 200
    assert same.json()["reviewUpdate"] == "unchanged"
    _send(client, kind, "one more")


def test_the_hour_of_changes_ends(client, kind, monkeypatch):
    monkeypatch.setattr(proxy, kind.hourly, 1)
    sent = _send(client, kind)
    assert _change(client, kind, sent, "second").status_code == 200
    assert _change(client, kind, sent, "third").status_code == 429
    now = proxy._time.time()
    monkeypatch.setattr(proxy._time, "time", lambda: now + 3601)
    assert _change(client, kind, sent, "third").status_code == 200


def test_contributions_and_ratings_are_counted_apart(client, monkeypatch):
    for kind in KINDS.values():
        monkeypatch.setattr(proxy, kind.hourly, 1)
    for kind in KINDS.values():
        sent = _send(client, kind)
        assert _change(client, kind, sent, "second").status_code == 200
        assert _change(client, kind, sent, "third").status_code == 429


def test_one_review_has_a_largest_number_of_revisions(
    client, kind, storage, monkeypatch
):
    monkeypatch.setattr(proxy, "REVIEW_MAX_REVISIONS", 3)
    monkeypatch.setattr(proxy, kind.hourly, 3)
    sent = _send(client, kind)
    for text in ("second", "third"):
        assert _change(client, kind, sent, text).status_code == 200
    stored = len(storage.texts)

    for _again in range(3):
        full = _change(client, kind, sent, "fourth")
        # Not 409: the page takes that for a closed review and drops the receipt,
        # and the reader could not withdraw any more.
        assert full.status_code == 429
        assert "retry-after" not in full.headers
        assert "withdrawn" in full.json()["detail"]
    assert len(storage.texts) == stored
    assert storage.holds("third")
    assert _change(client, kind, sent, "third").json()["reviewUpdate"] == "unchanged"

    # What was not taken did not count, so another review can still be changed.
    other = _send(client, kind, "another")
    assert _change(client, kind, other, "second of the other").status_code == 200


@pytest.mark.parametrize("reached", ["hour", "revisions"])
def test_withdrawing_works_when_nothing_more_can_be_changed(
    client, kind, storage, monkeypatch, reached
):
    monkeypatch.setattr(proxy, kind.hourly, 1 if reached == "hour" else 100)
    monkeypatch.setattr(proxy, "REVIEW_MAX_REVISIONS", 100 if reached == "hour" else 2)
    sent = _send(client, kind)
    assert _change(client, kind, sent, "second").status_code == 200
    assert _change(client, kind, sent, "third").status_code == 429

    state = client.get(sent[0], headers=sent[1])
    assert state.status_code == 200, state.text
    gone = client.delete(sent[0], headers=sent[1])
    assert gone.status_code == 200, gone.text
    assert storage.closed == [sent[0].rsplit("/", 1)[1]]
    assert _change(client, kind, sent, "late").status_code == 409


@pytest.mark.parametrize(
    ("ended", "looks", "withdrawal"),
    [
        ("merged", {"reviewed", "eligible"}, 202),
        ("closed", {"rejected", "quarantined"}, 200),
        ("expired", {"expired"}, 410),
    ],
)
def test_what_can_be_withdrawn_after_a_review_has_ended(
    client, kind, storage, monkeypatch, ended, looks, withdrawal
):
    """The page keeps or forgets a receipt by these answers: ``_reviewEnd`` in ai-assistant.js."""

    async def removed(_paths, **_kwargs):
        return {"hf-primary": "removed-current-view"}

    async def stored(*_args, **_kwargs):
        return SimpleNamespace(record_id="r", primary="hf-primary", mirrors={}, paths={})

    async def branch_removed(_receipt_id):
        return "deleted"

    monkeypatch.setattr(storage, "remove_current_view", removed, raising=False)
    monkeypatch.setattr(storage, "write", stored, raising=False)
    monkeypatch.setattr(
        storage, "remove_contribution_branch", branch_removed, raising=False
    )
    url, token = _send(client, kind)
    if ended == "closed":
        storage.closed.append(url.rsplit("/", 1)[1])
    elif ended == "merged":
        review = storage._review
        monkeypatch.setattr(
            storage,
            "_review",
            lambda *args: dataclasses.replace(review(*args), status="merged"),
        )
    else:
        later = proxy._time.time() + 400 * 86_400
        monkeypatch.setattr(proxy._time, "time", lambda: later)

    look = client.get(url, headers=token).json()
    assert look["status"] in looks
    assert ended == "expired" or look["reviewStatus"] == ended
    assert client.delete(url, headers=token).status_code == withdrawal
    after = client.get(url, headers=token).json()["status"]
    assert after in ({"expired"} if ended == "expired" else {"deleted", "withdrawn"})


def test_changes_that_come_together_keep_the_numbers(kind, storage, monkeypatch):
    monkeypatch.setattr(proxy, "REVIEW_MAX_REVISIONS", 3)
    monkeypatch.setattr(proxy, kind.hourly, 100)

    async def run():
        transport = httpx.ASGITransport(app=proxy.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://service.test"
        ) as client:
            receipt = (await client.post(kind.url, json=kind.body("first"))).json()
            url = f"{kind.url}/{receipt['receiptId']}"
            headers = {kind.header: receipt["deleteToken"]}
            return await asyncio.gather(
                *(
                    client.put(url, json=kind.body(f"text {n}"), headers=headers)
                    for n in range(8)
                )
            )

    answers = asyncio.run(run())
    taken = [a.json()["reviewRevision"] for a in answers if a.status_code == 200]
    assert sorted(taken) == [2, 3]
    assert {a.status_code for a in answers} == {200, 429}
    assert len(storage.texts) == 3


def test_a_try_that_the_repository_refused_counts(client, kind, storage, monkeypatch):
    monkeypatch.setattr(proxy, kind.hourly, 2)
    sent = _send(client, kind)
    storage.answers, storage.tries = False, 0
    codes = [_change(client, kind, sent, f"text {n}").status_code for n in range(4)]
    assert codes == [503, 503, 429, 429]
    assert storage.tries == 2
    # The revision was not used up, and the reader can still withdraw.
    assert client.get(sent[0], headers=sent[1]).json()["reviewRevision"] == 1
    assert client.delete(sent[0], headers=sent[1]).status_code == 200


def test_replicas_count_changes_together(client, kind, monkeypatch):
    seen = []

    class _Shared:
        async def consume(self, identity, *, scope, limit, window_seconds):
            seen.append((scope, limit, window_seconds))
            return True, 1, 0

    monkeypatch.setattr(proxy, kind.hourly, 7)
    sent = _send(client, kind)
    with monkeypatch.context() as patch:
        patch.setattr(proxy, "RATE_LIMIT_BACKEND", "redis")
        patch.setattr(proxy, "_SHARED_RATE_LIMITER", _Shared())
        patch.setattr(proxy, "_SHARED_RATE_LIMITER_READY", True)
        patch.setattr(proxy, "_RATE_LIMIT_CONFIG_ERROR", "")
        assert _change(client, kind, sent, "second").status_code == 200
    ((scope, limit, window),) = seen
    assert scope in {"contribution-update", "feedback-review-update"}
    assert (limit, window) == (7, 3600)


def test_the_guide_names_the_limits_with_their_defaults():
    guide = (RUNTIME_ROOT / "_hf_spaces_proxy" / "README.md").read_text("utf-8")
    source = (RUNTIME_ROOT / "_hf_spaces_proxy" / "_space" / "_server.py").read_text(
        "utf-8"
    )
    for name in (
        "CONTRIBUTION_RATE_LIMIT_PER_HOUR",
        "CONTRIBUTION_UPDATE_RATE_LIMIT_PER_HOUR",
        "FEEDBACK_REVIEW_RATE_LIMIT_PER_HOUR",
        "FEEDBACK_REVIEW_UPDATE_RATE_LIMIT_PER_HOUR",
        "REVIEW_MAX_REVISIONS",
    ):
        told = re.search(rf"^\| `{name}` \| `(\d+)` \|", guide, re.M)
        used = re.search(rf'os\.environ\.get\("{name}"\), (\d+)\)', source)
        assert told and used, name
        assert told[1] == used[1], name
