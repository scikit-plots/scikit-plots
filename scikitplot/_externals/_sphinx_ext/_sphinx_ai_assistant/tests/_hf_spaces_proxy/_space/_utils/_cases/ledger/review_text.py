"""
Which text of a contribution becomes public, and which never does.

The routes, the ledger and the GitHub storage are the real ones. GitHub is a small
one in memory that can fail. The review repository is public, so every commit on a
branch of it counts, not only the last one.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from ......._hf_spaces_proxy._space import _server as proxy_app
from ......._hf_spaces_proxy._space._utils import _storage as st
from ......._hf_spaces_proxy._space._utils._contribution_ledger import MemoryContributionLedger

DAY = 86_400
TOKEN = "private-contribution-capability-" + "r" * 24
RECEIPT = "7" * 32
URL = f"/v1/contribute/{RECEIPT}"
MINE = {"X-Contribution-Delete-Token": TOKEN}


class GitHub:
    """Branches with their commits, and pull requests."""

    def __init__(self):
        self.branches = {"main": []}
        self.pulls = []
        self.broken = ()  # beginnings of "METHOD path" that answer 503

    def __call__(self, request):
        path = request.url.path.replace("/repos/org/repo", "", 1)
        call = f"{request.method} {path}"
        if any(call.startswith(one) for one in self.broken):
            return httpx.Response(503)
        body = json.loads(request.content or b"null")
        if call.startswith("GET /git/ref/heads/"):
            return httpx.Response(200, json={"object": {"sha": "base"}})
        if call == "POST /git/refs":
            name = body["ref"].removeprefix("refs/heads/")
            if name in self.branches:
                return httpx.Response(422)
            self.branches[name] = []
            return httpx.Response(201)
        if call.startswith("DELETE /git/refs/heads/"):
            name = path.removeprefix("/git/refs/heads/")
            for pull in self.pulls:
                if pull["head"]["ref"] == name and pull["state"] == "open":
                    pull["state"] = "closed"
            return httpx.Response(204 if self.branches.pop(name, None) is not None else 422)
        if path.startswith("/contents/"):
            return self.contents(request, path.removeprefix("/contents/"), body)
        if call == "GET /pulls":
            head = request.url.params["head"].removeprefix("org:")
            return httpx.Response(200, json=[one for one in self.pulls if one["head"]["ref"] == head])
        if call == "POST /pulls":
            self.pulls.append({"number": len(self.pulls) + 1, "state": "open", "merged_at": None,
                               "draft": False, "html_url": "", "head": {"ref": body["head"]}})
            return httpx.Response(201, json=self.pulls[-1])
        found = re.fullmatch(r"/pulls/(\d+)", path)
        assert found, call
        pull = self.pulls[int(found[1]) - 1]
        pull.update(body or {})
        return httpx.Response(200, json=pull)

    def contents(self, request, path, body):
        branch = body["branch"] if body else request.url.params["ref"]
        files = dict(self.branches.get(branch, []))
        sha = hashlib.sha1(files[path].encode()).hexdigest() if path in files else None
        if request.method == "GET":
            if sha is None:
                return httpx.Response(404)
            text = base64.b64encode(files[path].encode()).decode()
            return httpx.Response(200, json={"sha": sha, "content": text})
        if body.get("sha") != sha:
            return httpx.Response(422)
        self.branches[branch].append((path, base64.b64decode(body["content"]).decode()))
        return httpx.Response(200)

    def answers(self):
        """The answers in every commit that a reader of the repository can see, by branch."""
        return {name: [json.loads(text)["answer"] for _path, text in commits]
                for name, commits in self.branches.items() if commits}

    def files(self):
        return {path for commits in self.branches.values() for path, _text in commits}


class Storage(st.StorageCoordinator):
    def set_client(self, client):
        """Keep the client that leads to the small GitHub."""


@pytest.fixture
def github(monkeypatch):
    fake = GitHub()
    monkeypatch.setenv("REVIEW_TEXT_TOKEN", "server-only")
    target = st.StorageTarget(id="github-primary", label="github", provider="github", role="primary",
                              repo="org/repo", branch="main", token_env="REVIEW_TEXT_TOKEN")
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    monkeypatch.setattr(proxy_app, "_STORAGE", Storage([target], client=client))
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_MODE", "provider-pr")
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_RATE_LIMIT_PER_HOUR", 50)
    ledger = MemoryContributionLedger(max_pending_entries=10, max_pending_bytes=10**6, max_receipts=20)
    monkeypatch.setattr(proxy_app, "_CONTRIBUTION_LEDGER", ledger)
    monkeypatch.setattr(proxy_app, "_CONTRIBUTION_LEDGER_READY", True)
    proxy_app._contrib_rl.clear()
    yield fake
    proxy_app._contrib_rl.clear()


def _identity(made_at=None):
    return {
        "X-AI-Operation-Id": "o" * 32,
        "X-AI-Resource-Id": RECEIPT,
        "X-AI-Management-Token-Hash": hashlib.sha256(TOKEN.encode()).hexdigest(),
        "X-AI-Operation-Created-At": str(int((made_at or time.time()) * 1000)),
    }


def _text(answer):
    return {"schemaVersion": 4, "consentFlag": True, "consentVersion": "2.0.0",
            "records": [{"recordType": "qa", "query": "Q", "answer": answer, "message": ""}]}


BRANCH = st.review_branch_for(RECEIPT)


@pytest.mark.parametrize("broken", [("GET /", "POST /"), ("POST /pulls",)])
def test_a_corrected_text_is_never_public(github, broken):
    # The second way: the branch was made and written, and then the review was not opened.
    identity = _identity()
    with TestClient(proxy_app.app) as client:
        github.broken = broken
        assert client.post("/v1/contribute", headers=identity, json=_text("My phone is 555 0100")).status_code == 503
        github.broken = ()
        sent = client.put(URL, headers=MINE, json=_text("A clear answer"))
        assert sent.status_code == 200, sent.text
        assert (sent.json()["reviewStatus"], sent.json().get("reviewUpdate")) == ("open", None)
        assert github.answers() == {BRANCH: ["A clear answer"]}
        assert len(github.pulls) == 1


def test_a_text_whose_review_was_not_opened_is_opened_with_the_next_press(github):
    with TestClient(proxy_app.app) as client:
        github.broken = ("POST /pulls",)
        client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        github.broken = ("GET /", "POST /")
        assert client.put(URL, headers=MINE, json=_text("two")).status_code == 503
        github.broken = ("POST /pulls",)
        assert client.put(URL, headers=MINE, json=_text("two")).status_code == 503
        github.broken = ()
        sent = client.put(URL, headers=MINE, json=_text("two")).json()
        # It was not in review before, so "unchanged" would not be true.
        assert (sent["reviewStatus"], sent.get("reviewUpdate")) == ("open", None)
        assert client.put(URL, headers=MINE, json=_text("two")).json()["reviewUpdate"] == "unchanged"
        assert github.answers() == {BRANCH: ["two"]}


def test_looking_and_withdrawing_open_nothing(github):
    with TestClient(proxy_app.app) as client:
        github.broken = ("GET /", "POST /")
        client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100"))
        told = client.get(URL, headers=MINE).json()
        assert (told["status"], told["reviewStatus"]) == ("quarantined", "unknown")
        assert client.delete(URL, headers=MINE).status_code == 503
        github.broken = ()
        told = client.get(URL, headers=MINE).json()
        assert (told["status"], told["reviewStatus"]) == ("quarantined", "not-open")
        assert "reviewId" not in told
        assert client.delete(URL, headers=MINE).json()["status"] == "deleted"
        assert github.answers() == {}
        assert github.pulls == []


def test_looking_finds_a_review_whose_opening_was_not_confirmed(github):
    with TestClient(proxy_app.app) as client:
        assert client.post("/v1/contribute", headers=_identity(), json=_text("one")).status_code == 200
        path = client.get(URL, headers=MINE).json()["reviewPath"]
        asyncio.run(proxy_app._CONTRIBUTION_LEDGER.set_pending_storage(RECEIPT, storage={}))
        told = client.get(URL, headers=MINE).json()
        assert (told["reviewStatus"], told["reviewId"], told["reviewPath"]) == ("open", "1", path)
        # It is remembered, so the next look needs no search in the repository.
        entry = asyncio.run(proxy_app._CONTRIBUTION_LEDGER.get(RECEIPT))
        assert entry["storage"]["review"]["reviewId"] == "1"
        assert client.delete(URL, headers=MINE).json()["status"] == "deleted"
        assert github.pulls[0]["state"] == "closed"


def test_after_a_restart_the_review_gets_the_text_that_was_sent_last(github):
    # The path holds the day: it is the one on which the identity was made. An identity
    # is taken for a day.
    made_at = time.time() - DAY + 600
    with TestClient(proxy_app.app) as client:
        assert client.post("/v1/contribute", headers=_identity(made_at), json=_text("first")).status_code == 200
        proxy_app._CONTRIBUTION_LEDGER.clear_for_tests()
        assert client.put(URL, headers=MINE, json=_text("second")).status_code == 404
        sent = client.post("/v1/contribute", headers=_identity(made_at), json=_text("second"))
        assert sent.status_code == 200, sent.text
        assert github.answers() == {BRANCH: ["first", "second"]}
        assert github.files() == {f"contributions/{time.strftime('%Y/%m/%d', time.gmtime(made_at))}"
                                  f"/ct_{st.review_key_for(RECEIPT)}.jsonl"}
        assert client.put(URL, headers=MINE, json=_text("second")).json()["reviewUpdate"] == "unchanged"
        assert client.delete(URL, headers=MINE).json()["status"] == "deleted"
        assert [one["state"] for one in github.pulls] == ["closed"]


def test_the_same_text_after_a_restart_makes_no_revision(github):
    identity = _identity()
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=identity, json=_text("one"))
        proxy_app._CONTRIBUTION_LEDGER.clear_for_tests()
        # The time at which the service took it is a part of the record.
        stored = dict(github.branches[BRANCH])
        again = asyncio.run(proxy_app._STORAGE.open_contribution_review(
            receipt_id=RECEIPT, content=next(iter(stored.values())).encode(), commit_message="",
            path_timestamp=time.time()))
        assert again.status == "open"
        assert github.answers() == {BRANCH: ["one"]}


@pytest.mark.parametrize(("ended", "state"), [
    ({"state": "closed"}, "quarantined"), ({"state": "closed", "merged_at": "2026-12-25T00:00:00Z"}, "eligible")])
def test_after_a_restart_a_review_that_has_ended_takes_no_text(github, ended, state):
    identity = _identity()
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=identity, json=_text("first"))
        github.pulls[0].update(ended)
        proxy_app._CONTRIBUTION_LEDGER.clear_for_tests()
        assert client.post("/v1/contribute", headers=identity, json=_text("second")).status_code == 409
        assert client.put(URL, headers=MINE, json=_text("third")).status_code == 409
        assert client.get(URL, headers=MINE).json()["status"] == state
        assert github.answers() == {BRANCH: ["first"]}
        assert len(github.pulls) == 1


def _one_after_another(monkeypatch, step, first, second, before=None):
    """Send *second* while *first* stands between *step* of the ledger and its review."""
    ledger, done, go_on = proxy_app._CONTRIBUTION_LEDGER, asyncio.Event(), asyncio.Event()
    act = getattr(ledger, step)

    async def slowly(*args, **more):
        entry = await act(*args, **more)
        done.set()
        await go_on.wait()
        return entry

    async def play():
        transport = httpx.ASGITransport(app=proxy_app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            if before:
                await before(client)
            monkeypatch.setattr(ledger, step, slowly)
            one = asyncio.create_task(first(client))
            await asyncio.wait_for(done.wait(), 5)
            two = asyncio.create_task(second(client))
            await asyncio.sleep(0.05)
            go_on.set()
            return await one, await two

    return asyncio.run(play())


def test_a_change_waits_for_the_first_text(github, monkeypatch):
    # Without the lock the first text would be written over the one that came after it.
    one, two = _one_after_another(
        monkeypatch, "create",
        lambda client: client.post("/v1/contribute", headers=_identity(), json=_text("first")),
        lambda client: client.put(URL, headers=MINE, json=_text("second")))
    assert (one.status_code, two.status_code) == (200, 200)
    assert github.answers() == {BRANCH: ["first", "second"]}


def test_a_withdrawal_waits_for_the_change_that_came_before_it(github, monkeypatch):
    # Without the lock the review would be opened after the reader has withdrawn it.
    async def without_a_review(client):
        github.broken = ("GET /", "POST /")
        await client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        github.broken = ()

    change, withdrawal = _one_after_another(
        monkeypatch, "replace_pending_payload",
        lambda client: client.put(URL, headers=MINE, json=_text("two")),
        lambda client: client.delete(URL, headers=MINE), before=without_a_review)
    assert (change.status_code, withdrawal.json()["status"]) == (200, "deleted")
    assert [one["state"] for one in github.pulls] == ["closed"]
    assert not proxy_app._CONTRIBUTION_LOCKS, "a lock that nobody holds is kept"


def test_a_promotion_opens_the_review_when_there_is_none(github, monkeypatch):
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_TOKEN", "owner")
    owner = {"Authorization": "Bearer owner"}
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        github.pulls[0].update({"state": "closed", "merged_at": "2026-12-25T00:00:00Z"})
        asyncio.run(proxy_app._CONTRIBUTION_LEDGER.set_pending_storage(RECEIPT, storage={}))
        # Merged by hand meanwhile, and the receipt does not know its review.
        assert client.post(f"{URL}/promote", headers=owner).json()["status"] == "eligible"
