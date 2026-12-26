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
from ......._hf_spaces_proxy._space._utils._contribution_ledger import MemoryContributionLedger, SQLiteContributionLedger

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
        # Beginnings of "METHOD path", and what becomes of such a request:
        self.broken = ()  # it answers 503, and nothing is done
        self.silent = ()  # no answer comes, and nothing is done
        self.lost = ()  # it is done, and no answer comes
        self.calls = []

    def well(self):
        self.broken = self.silent = self.lost = ()

    def __call__(self, request):
        path = request.url.path.replace("/repos/org/repo", "", 1)
        call = f"{request.method} {path}"
        self.calls.append(call)
        if call.startswith(tuple(self.broken)):
            return httpx.Response(503)
        if call.startswith(tuple(self.silent)):
            raise httpx.ReadTimeout("no answer", request=request)
        answer = self.act(request, path, call)
        if call.startswith(tuple(self.lost)):
            raise httpx.ReadTimeout("no answer", request=request)
        return answer

    def act(self, request, path, call):
        body = json.loads(request.content or b"null")
        if call.startswith("GET /git/ref/heads/"):
            there = path.removeprefix("/git/ref/heads/") in self.branches
            return httpx.Response(200, json={"object": {"sha": "base"}}) if there else httpx.Response(404)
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
        found = re.fullmatch(r"/pulls/(\d+)(/merge)?", path)
        assert found, call
        pull = self.pulls[int(found[1]) - 1]
        if found[2]:
            body = {"state": "closed", "merged_at": "2026-12-25T00:00:00Z"}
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
        if request.method == "DELETE":
            self.branches[branch] = [one for one in self.branches[branch] if one[0] != path]
            return httpx.Response(200)
        self.branches[branch].append((path, base64.b64decode(body["content"]).decode()))
        return httpx.Response(200)

    def merge(self):
        """Somebody merges the review in the repository itself. The branch stays, as is usual there."""
        self.pulls[-1].update({"state": "closed", "merged_at": "2026-12-25T00:00:00Z"})
        self.branches["main"] += self.branches[self.pulls[-1]["head"]["ref"]]

    def answers(self):
        """The answers in every commit that a reader of the repository can see, by branch."""
        rows = {name: [json.loads(text) for _path, text in commits] for name, commits in self.branches.items()}
        said = {name: [row["answer"] for row in all_ if row.get("answer")] for name, all_ in rows.items()}
        return {name: answers for name, answers in said.items() if answers}

    def withdrawals(self):
        """How many withdrawals the training data have."""
        return sum(json.loads(text)["action"] == "withdraw" for text in dict(self.branches["main"]).values())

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


FAULTS = ["broken", "silent", "lost"]


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("opened", ["broken", "silent"])
def test_a_branch_without_a_review_is_removed_too(github, opened, fault):
    # The branch was made and written, and then the review was not opened. No
    # maintainer sees such a branch, so only the reader can have it removed.
    with TestClient(proxy_app.app) as client:
        setattr(github, opened, ("POST /pulls",))
        assert client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100")).status_code == 503
        assert github.answers() == {BRANCH: ["My phone is 555 0100"]}
        github.well()
        setattr(github, fault, ("DELETE /git/",))
        gone = client.delete(URL, headers=MINE)
        if fault == "lost":  # It was done, and the service looks before it says so.
            assert gone.json()["status"] == "deleted"
        else:
            assert gone.status_code == 503
            assert client.get(URL, headers=MINE).json()["status"] == "quarantined"
            github.well()
            assert client.delete(URL, headers=MINE).json()["status"] == "deleted"
        assert github.answers() == {}


WITHDRAWN_WITH = ["GET /pulls", "PATCH /pulls/", "DELETE /git/", "GET /git/"]


@pytest.mark.parametrize("next_step", ["withdraw", "look", "change"])
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("call", WITHDRAWN_WITH)
def test_withdrawn_is_only_said_when_the_branch_is_gone(github, call, fault, next_step):
    with TestClient(proxy_app.app) as client:
        assert client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100")).status_code == 200
        # The branch is looked for only when its removal was not confirmed.
        setattr(github, fault, (call, "DELETE /git/") if call == "GET /git/" else (call,))
        said = client.delete(URL, headers=MINE)
        assert said.status_code in {200, 503}, said.text
        if said.status_code == 200:
            assert github.answers() == {}
            return
        github.well()
        # Whatever comes next: as long as the text is there, the receipt can withdraw it.
        if next_step == "look":
            told = client.get(URL, headers=MINE).json()
            ended = told["status"] == "deleted" or told.get("reviewStatus") == "closed"
            assert not (ended and github.answers()), told
        if next_step == "change":
            sent = client.put(URL, headers=MINE, json=_text("A clear answer"))
            assert sent.status_code in {200, 409}, sent.text
            if sent.status_code == 409:
                assert github.answers() == {}
            else:
                assert github.answers()[BRANCH][-1] == "A clear answer"
        assert client.delete(URL, headers=MINE).json()["status"] == "deleted"
        assert github.answers() == {}
        assert [one["state"] for one in github.pulls] == ["closed"]


@pytest.fixture(params=["memory", "sqlite"])
def ledger(request, github, monkeypatch, tmp_path):
    """The ledger of the service: in its memory, and in a file."""
    if request.param == "sqlite":
        kept = SQLiteContributionLedger(str(tmp_path / "ledger.sqlite3"), max_pending_entries=10,
                                        max_pending_bytes=10**6, max_receipts=20)
        monkeypatch.setattr(proxy_app, "_CONTRIBUTION_LEDGER", kept)
    return proxy_app._CONTRIBUTION_LEDGER


@pytest.mark.parametrize("fault", ["broken", "silent"])
def test_a_withdrawal_that_is_not_finished_ends_nothing(github, ledger, fault):
    # The page drops the receipt when it hears that the review has ended.
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100"))
        setattr(github, fault, ("DELETE /git/",))
        assert client.delete(URL, headers=MINE).status_code == 503
        told = client.get(URL, headers=MINE).json()
        assert (told["status"], told["reviewStatus"]) == ("quarantined", "unknown")
        assert client.put(URL, headers=MINE, json=_text("two")).status_code == 503
        assert github.answers() == {BRANCH: ["My phone is 555 0100"]}
        github.well()
        told = client.get(URL, headers=MINE).json()
        # Without a word of the closed review: "not accepted" would be a maintainer's doing.
        assert (told["status"], "reviewStatus" in told) == ("deleted", False)
        assert github.answers() == {}


def test_a_review_that_is_merged_meanwhile_is_not_told_as_removed(github, monkeypatch):
    close = proxy_app._STORAGE.close_contribution_review

    async def after_the_merge(*args, **more):
        github.pulls[0].update({"state": "closed", "merged_at": "2026-12-25T00:00:00Z"})
        return await close(*args, **more)

    monkeypatch.setattr(proxy_app._STORAGE, "close_contribution_review", after_the_merge)
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        assert client.delete(URL, headers=MINE).status_code == 503
        # "Eligible" or "merged" would be told as accepted, and end the receipt.
        told = client.get(URL, headers=MINE).json()
        assert (told["status"], told.get("reviewStatus")) == ("withdrawn", None)


def test_withdrawn_after_a_merge_leaves_no_text(github, ledger):
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100"))
        github.merge()
        assert set(github.answers()) == {"main", BRANCH}
        done = client.delete(URL, headers=MINE)
        assert (done.status_code, done.json()["status"]) == (202, "withdrawn"), done.text
        assert (github.answers(), github.withdrawals()) == ({}, 1)
        assert done.json()["currentViewRemoval"] == {"github-primary": "removed-current-view"}
        assert done.json()["trainingWithdrawalRecordId"]


#: What the service asks for after a merge: the withdrawal, the file in main, the branch.
AFTER_A_MERGE = ["PUT /contents/", "GET /contents/", "DELETE /contents/", "DELETE /git/", "GET /git/"]


@pytest.mark.parametrize("next_step", ["withdraw", "look", "change"])
@pytest.mark.parametrize("looked", [False, True])
@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("call", AFTER_A_MERGE)
def test_withdrawn_after_a_merge_is_only_said_when_the_text_is_gone(github, ledger, call, fault, looked, next_step):
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100"))
        github.merge()
        if looked:
            assert client.get(URL, headers=MINE).json()["status"] == "eligible"
        setattr(github, fault, (call, "DELETE /git/") if call == "GET /git/" else (call,))
        said = client.delete(URL, headers=MINE)
        assert said.status_code in {202, 503}, said.text
        assert (said.status_code == 202) <= (github.answers() == {})
        if said.status_code == 503:
            told = client.get(URL, headers=MINE).json()
            if told["status"] != "withdrawn":
                # The page would drop the receipt if it heard "eligible" or "merged".
                assert (told["status"], told["trainingEligible"]) == ("withdrawal_uncertain", False)
                assert told.get("reviewStatus") != "merged"
        github.well()
        if next_step == "look":
            assert client.get(URL, headers=MINE).json()["status"] == "withdrawn"
        if next_step == "change":
            assert client.put(URL, headers=MINE, json=_text("two")).status_code == 409
        if next_step == "withdraw":
            assert client.delete(URL, headers=MINE).json()["status"] == "withdrawn"
        assert (github.answers(), github.withdrawals()) == ({}, 1)


def test_a_new_text_does_not_end_a_withdrawal_that_is_not_finished(github):
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("My phone is 555 0100"))
        github.merge()
        github.broken = ("DELETE /",)
        assert client.delete(URL, headers=MINE).status_code == 503
        # 409 would end the receipt.
        assert client.put(URL, headers=MINE, json=_text("two")).status_code == 503


def test_an_accepted_contribution_stays_until_it_is_withdrawn(github, ledger):
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        github.merge()
        for _ in range(2):
            told = client.get(URL, headers=MINE).json()
            assert (told["status"], told["trainingEligible"]) == ("eligible", True)
        assert client.put(URL, headers=MINE, json=_text("two")).status_code == 409
        assert github.answers() == {"main": ["one"], BRANCH: ["one"]}


@pytest.mark.parametrize("provider", ["github", "gitlab", "bitbucket"])
@pytest.mark.parametrize(("deleting", "looking", "gone"), [
    (204, None, True), (404, 404, True), (404, 200, False), (422, 404, True), (403, 200, False),
    (503, 404, True), (503, 200, False), (503, 503, False), (None, 404, True), (None, 200, False), (None, None, False)])
def test_a_branch_is_gone_only_when_the_provider_says_so(monkeypatch, provider, deleting, looking, gone):
    asked = []

    def answers(request):
        asked.append((request.method, request.url.path.rsplit("/", 1)[1]))
        status = deleting if request.method == "DELETE" else looking
        if status is None:
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(status)

    monkeypatch.setenv("REVIEW_TEXT_TOKEN", "server-only")
    target = st.StorageTarget(id="one", label="one", provider=provider, role="primary",
                              repo="org/repo", branch="main", token_env="REVIEW_TEXT_TOKEN")

    async def play():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answers)) as client:
            await st.StorageCoordinator([target], client=client)._delete_review_branch(target, BRANCH)

    if gone:
        asyncio.run(play())
    else:
        with pytest.raises(st.StorageWriteError) as told:
            asyncio.run(play())
        assert told.value.transient
    assert asked == [("DELETE", BRANCH)] + ([] if deleting == 204 else [("GET", BRANCH)])


def test_a_new_text_takes_the_place_of_a_withdrawal_that_failed(github):
    identity = _identity()
    with TestClient(proxy_app.app) as client:
        github.broken = ("POST /pulls",)
        client.post("/v1/contribute", headers=identity, json=_text("one"))
        github.broken = ("DELETE /git/",)
        assert client.delete(URL, headers=MINE).status_code == 503
        github.well()
        # A copy of the first request that comes late is no new text.
        assert client.post("/v1/contribute", headers=identity, json=_text("one")).status_code == 409
        assert github.pulls == []
        assert client.put(URL, headers=MINE, json=_text("one")).json()["reviewStatus"] == "open"
        # A maintainer declines it: that is no withdrawal, and nothing is removed for it.
        github.pulls[0]["state"] = "closed"
        assert client.get(URL, headers=MINE).json()["reviewStatus"] == "closed"
        assert github.answers() == {BRANCH: ["one"]}


@pytest.mark.parametrize("place", ["the review", "the ledger"])
def test_a_change_that_is_taken_back_leaves_the_review(github, ledger, monkeypatch, place):
    # GitHub has written the change, and the service does not know it.
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("A clear answer"))
        with monkeypatch.context() as patch:
            if place == "the review":
                github.lost = ("PUT /contents/",)
            else:
                async def fails(*_args, **_more):
                    raise proxy_app.ContributionLedgerError("UNAVAILABLE")

                patch.setattr(ledger, "replace_pending_payload", fails)
            assert client.put(URL, headers=MINE, json=_text("My phone is 555 0100")).status_code == 503
        github.well()
        assert github.answers()[BRANCH][-1] == "My phone is 555 0100"
        sent = client.put(URL, headers=MINE, json=_text("A clear answer"))
        assert (sent.status_code, sent.json()["reviewUpdate"]) == (200, "updated")
        assert github.answers()[BRANCH][-1] == "A clear answer"
        # Now it is known again, and the same text makes no revision.
        assert client.put(URL, headers=MINE, json=_text("A clear answer")).json()["reviewUpdate"] == "unchanged"


def test_a_merge_counts_when_the_branch_is_not_removed(github, monkeypatch):
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_TOKEN", "owner")
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        github.silent = ("DELETE /git/",)
        done = client.post(f"{URL}/promote", headers={"Authorization": "Bearer owner"})
        assert (done.status_code, done.json().get("status")) == (200, "eligible"), done.text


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


def test_a_change_that_stops_half_way_does_not_hold_up_the_next_one(github):
    # A phone that loses its network has sent the half of its text, and nobody tells the service.
    half_sent = asyncio.Event()

    async def half():
        text = json.dumps(_text("half")).encode()
        yield text[: len(text) // 2]
        half_sent.set()
        await asyncio.Event().wait()

    async def play():
        transport = httpx.ASGITransport(app=proxy_app.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/v1/contribute", headers=_identity(), json=_text("first"))
            stopped = asyncio.create_task(client.put(URL, headers=MINE, content=half()))
            await asyncio.wait_for(half_sent.wait(), 5)
            try:
                sent = await asyncio.wait_for(client.put(URL, headers=MINE, json=_text("second")), 5)
                gone = await asyncio.wait_for(client.delete(URL, headers=MINE), 5)
                return sent, gone, stopped.done()
            finally:
                stopped.cancel()

    sent, gone, first_ended = asyncio.run(play())
    assert (sent.status_code, sent.json()["reviewUpdate"], first_ended) == (200, "updated", False)
    assert gone.json()["status"] == "deleted"


def test_a_promotion_opens_the_review_when_there_is_none(github, monkeypatch):
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_TOKEN", "owner")
    owner = {"Authorization": "Bearer owner"}
    with TestClient(proxy_app.app) as client:
        client.post("/v1/contribute", headers=_identity(), json=_text("one"))
        github.pulls[0].update({"state": "closed", "merged_at": "2026-12-25T00:00:00Z"})
        asyncio.run(proxy_app._CONTRIBUTION_LEDGER.set_pending_storage(RECEIPT, storage={}))
        # Merged by hand meanwhile, and the receipt does not know its review.
        assert client.post(f"{URL}/promote", headers=owner).json()["status"] == "eligible"
