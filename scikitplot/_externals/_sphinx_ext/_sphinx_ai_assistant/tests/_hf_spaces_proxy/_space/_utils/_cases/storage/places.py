"""Words become places, sites get theirs, and one record is written once."""
from __future__ import annotations

import asyncio
import sys
import time
import types

import httpx
import pytest

from ......_paths import RUNTIME_ROOT
from ......._hf_spaces_proxy._space._utils import _storage as st

SITE = "https://github.com/lab/course"


def _of(place):
    return place.target.id, [copy.label for copy in place.copies]


# ── From words to a place ────────────────────────────────────────────────────


@pytest.mark.parametrize(("words", "target", "copies"), [
    (None, "github:lab/course-records@main", []),
    ("huggingface", "huggingface:lab/course-records@main", []),
    ("huggingface, github", "huggingface:lab/course-records@main", ["GitHub: lab/course-records-backup"]),
    (["github", "github"], "github:lab/course-records@main", ["GitHub: lab/course-records-backup"]),
    (["bitbucket:team"], "bitbucket:team/course-records@main", []),
    (["gitlab:https://git.example.org/a/b/answers@keep:in/here"],
     "gitlab:https://git.example.org/a/b/answers@keep:in/here", []),
    (["site@main:docs/_records"], "github:lab/course@main:docs/_records", []),
    (["github", "codeberg:lab/kept"], "github:lab/course-records@main", ["Codeberg: lab/kept"]),
])
def test_words_name_a_place_and_its_copies(words, target, copies):
    place = st.read_place(words, site=SITE)
    assert _of(place) == (target, copies)
    # What a receipt keeps is read again as the same place.
    assert st.read_place([place.target.id]).target == place.target


@pytest.mark.parametrize(("words", "says"), [
    ("codeberg", "nothing can be proposed on Codeberg"),
    (["https://files.example.org/{path}"], "nothing can be proposed on"),
    (["/srv/records"], "nothing can be proposed on"),
    (["github:https://git.example.org/lab/answers"], "only GitLab"),
    ("site", "in which folder of the site"),
    (["github", "/srv/records"], "fills its copies with Git"),
    (["github", "https://files.example.org/{path}"], "fills its copies with Git"),
    ("github, github:lab/course-records", "is there twice"),
    ("mastodon", "is not a place"),
    ([], "name at least one place"),
])
def test_a_place_that_cannot_work_is_refused_with_what_to_write(words, says):
    with pytest.raises(st.StoreError, match=says):
        st.read_place(words, site=SITE)


def test_a_name_from_the_site_needs_the_site():
    with pytest.raises(st.StoreError, match="site"):
        st.read_place("huggingface")
    assert st.read_place("huggingface:lab/answers").target.repo == "lab/answers"


def test_each_kind_has_its_folder_and_a_path_does_not_change():
    top = st.read_place("github", site=SITE).target
    inside = st.read_place("site@main:docs/_records", site=SITE).target
    assert (top.folder_for("feedback"), inside.folder_for("contributions")) == ("feedback", "docs/_records/contributions")
    number = st.record_id_for(b"{}")
    assert number == st.record_id_for(b"{}")
    assert st.canonical_record_path(top, "feedback", number, now=1_767_225_600.0) == f"feedback/2026/01/01/fb_{number}.jsonl"


def test_the_key_of_a_platform_has_one_name_and_an_older_one(monkeypatch):
    target = st.read_place("huggingface", site=SITE).target
    for name in st.TOKEN_ENVS["huggingface"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_TOKEN", "for answers only")
    assert target.token == ""
    monkeypatch.setenv("AI_RECORD_STORAGE_TOKEN_HF_PRIMARY", "older")
    assert target.token == "older"
    monkeypatch.setenv("RECORD_HF_TOKEN", "newer")
    assert target.token == "newer"


# ── The places of all sites ──────────────────────────────────────────────────


def test_every_site_has_its_place_and_two_can_share_one():
    stores = st.RecordStores()
    course = stores.add("course", st.read_place("github", site=SITE))
    other = stores.add("other", st.read_place("github:lab/answers"))
    shared = stores.add("third", st.read_place("github:lab/answers"))
    assert stores.of_site("course") is course is not other
    assert shared is other and len(list(stores)) == 2
    assert stores.of_site("unknown") is None and stores.of_site(None) is None
    everybody = stores.add("", st.read_place("github:lab/all"))
    assert stores.of_site("unknown") is everybody and stores.of_site("course") is course


def test_an_older_receipt_finds_the_place_where_its_record_is():
    stores, client = st.RecordStores(), object()
    stores.add("course", st.read_place("github:lab/new"))
    stores.set_client(client)
    moved = stores.at("gitlab:lab/old@main")
    assert (moved.target.provider, moved.target.repo, moved.client) == ("gitlab", "lab/old", client)
    assert stores.at("gitlab:lab/old@main") is moved
    with pytest.raises(st.StoreError):
        stores.at("hf-primary")


# ── To write ─────────────────────────────────────────────────────────────────


@pytest.fixture
def key(monkeypatch):
    for names in st.TOKEN_ENVS.values():
        monkeypatch.setenv(names[0], "secret-key")


def _asked(word, handler, work):
    """Run *work* on a store whose platform is *handler*; return what was asked, and the result."""
    seen = []

    async def answer(request):
        seen.append((request.method, str(request.url), dict(request.headers), (await request.aread()).decode()))
        return handler(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            return await work(st.RecordStore(st.read_place([word]), client))

    return seen, asyncio.run(run())


@pytest.mark.parametrize(("word", "method", "address", "header"), [
    ("github:org/repo", "PUT", "https://api.github.com/repos/org/repo/contents/feedback/", ("authorization", "Bearer secret-key")),
    ("gitlab:https://git.example.org/org/sub/repo", "POST",
     "https://git.example.org/api/v4/projects/org%2Fsub%2Frepo/repository/files/feedback%2F", ("private-token", "secret-key")),
    ("bitbucket:team/repo", "POST", "https://api.bitbucket.org/2.0/repositories/team/repo/src", ("authorization", "Bearer secret-key")),
])
def test_each_platform_is_asked_in_its_way(key, word, method, address, header):
    seen, receipt = _asked(word, lambda _r: httpx.Response(201, json={}),
                           lambda store: store.write(kind="feedback", content=b"{}", commit_message="m"))
    assert len(seen) == 1
    assert seen[0][0] == method and seen[0][1].startswith(address)
    assert seen[0][2][header[0]] == header[1]
    assert receipt.storage_metadata() == {"recordId": st.record_id_for(b"{}"), "paths": {f"{word}@main": receipt.path}}


def test_a_second_try_after_a_restart_writes_the_same_file(key):
    store, paths = st.RecordStore(st.read_place(["github:org/repo"])), []

    async def dispatch(_target, path, _content, _message):
        paths.append(path)

    store._dispatch = dispatch
    for message in ("one", "two"):
        asyncio.run(store.write(kind="contributions", content=b"row", commit_message=message, path_timestamp=1_700_000_000.0))
    # The day of the receipt, not of the second try.
    assert paths[0] == paths[1] == f"contributions/2023/11/14/ct_{st.record_id_for(b'row')}.jsonl"


def test_what_may_pass_is_tried_twice_and_a_place_that_is_down_gets_a_rest(key):
    store, tries = st.RecordStore(st.read_place(["github:org/repo"])), []

    async def down(*_all):
        tries.append(1)
        raise st.StorageWriteError("GITHUB_WRITE", transient=True)

    async def refused(*_all):
        tries.append(1)
        raise st.StorageWriteError("GITHUB_WRITE")

    def code():
        with pytest.raises(st.StorageWriteError) as failure:
            asyncio.run(store.write(kind="feedback", content=b"{}", commit_message="m"))
        return failure.value.code

    store._dispatch = down
    assert (code(), len(tries)) == ("GITHUB_WRITE", 2)
    store._dispatch = refused
    assert (code(), len(tries)) == ("GITHUB_WRITE", 3)
    assert (code(), len(tries)) == ("GITHUB_WRITE", 4)
    # Three failures: nobody is asked for a minute.
    assert (code(), len(tries)) == ("CIRCUIT_OPEN", 4)


def test_without_a_key_nothing_is_asked(monkeypatch):
    for name in st.TOKEN_ENVS["github"]:
        monkeypatch.delenv(name, raising=False)
    store = st.RecordStore(st.read_place(["github:org/repo"]))
    store._dispatch = None      # would fail
    for work in (store.write(kind="feedback", content=b"{}", commit_message="m"),
                 store.open_review("feedback", "r", content=b"{}", commit_message="m"),
                 store.close_review("feedback", "r"), store.merge_review("feedback", "r")):
        with pytest.raises(st.StorageWriteError, match="MISSING_TOKEN"):
            asyncio.run(work)
    assert asyncio.run(store.get_review("feedback", "r")) is None
    assert asyncio.run(store.remove("feedback/x.jsonl", "m")) == "degraded"
    asyncio.run(store.initialize())
    assert (store.state.write_capability, store.ready()) == ("missing-token", False)


# ── Whether a place can be written to ────────────────────────────────────────


class _Answer(Exception):
    def __init__(self, status):
        super().__init__("private text of the platform")
        self.response = types.SimpleNamespace(status_code=status)


@pytest.mark.parametrize(("status", "state", "ready"), [
    (None, "verified", True), (401, "denied", False), (403, "denied", False),
    (404, "not-found", False), (503, "unverified", True),
])
def test_hugging_face_is_asked_whether_the_key_can_write(key, monkeypatch, status, state, ready):
    asked = []

    class Api:
        def __init__(self, token=None):
            asked.append(token)

        def auth_check(self, repo_id, repo_type=None, write=False):
            asked.append((repo_id, repo_type, write))
            if status:
                raise _Answer(status)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    store = st.RecordStore(st.read_place(["huggingface:org/data"]))
    asyncio.run(store.initialize())
    assert asked == ["secret-key", ("org/data", "dataset", True)]
    assert (store.state.write_capability, store.ready()) == (state, ready)


@pytest.mark.parametrize(("status", "state", "ready"), [
    (200, "unverified", True), (401, "denied", False), (404, "not-found", False), (500, "unverified", True),
])
def test_other_platforms_are_asked_for_the_repository(key, status, state, ready):
    async def work(store):
        await store.initialize()
        return store.state.write_capability, store.ready()

    seen, found = _asked("github:org/repo", lambda _r: httpx.Response(status, json={}), work)
    assert [one[:2] for one in seen] == [("GET", "https://api.github.com/repos/org/repo")]
    assert found == (state, ready)


def test_a_platform_that_does_not_answer_stops_no_start(key):
    def away(_request):
        raise httpx.ConnectError("away")

    async def work(store):
        await store.initialize()
        return store.ready()

    assert _asked("github:org/repo", away, work)[1] is True


def test_a_place_that_exists_by_now_works_without_a_restart(key, monkeypatch):
    clock, status = [1000.0], [404]
    monkeypatch.setattr(st, "time", types.SimpleNamespace(monotonic=lambda: clock[0], time=time.time))

    async def work(store):
        async def after(seconds):
            clock[0] += seconds
            store.ask_again()
            store.ask_again()
            before = store.ready()
            if store._asking:
                await store._asking
            return before, store.ready()

        await store.initialize()
        status[0] = 200
        return [await after(299), await after(1), await after(1000)]

    seen, found = _asked("github:org/repo", lambda _r: httpx.Response(status[0], json={}), work)
    # Too early: nobody is asked. Then once, beside the request, which does not wait. Then never again.
    assert found == [(False, False), (False, True), (True, True)]
    assert len(seen) == 2


# ── To take back ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("word", "methods"), [
    ("github:org/repo", ["GET", "DELETE"]),
    ("gitlab:https://git.example.org/org/sub/repo", ["DELETE"]),
    ("bitbucket:team/repo", ["GET", "POST"]),
])
def test_a_record_is_removed_from_the_branch_that_counts(key, word, methods):
    def answer(request):
        return httpx.Response(200, json={"sha": "abc"})

    seen, result = _asked(word, answer, lambda store: store.remove("contributions/2026/x.jsonl", "taken back"))
    assert result == "removed-current-view"
    assert [one[0] for one in seen] == methods
    assert "contributions" in seen[-1][1] + seen[-1][3]
    assert _asked(word, lambda _r: httpx.Response(404), lambda store: store.remove("x.jsonl", "m"))[1] == "already-absent"
    assert _asked(word, lambda _r: httpx.Response(500), lambda store: store.remove("x.jsonl", "m"))[1] == "degraded"
    assert _asked(word, answer, lambda store: store.remove("", "m")) == ([], "unknown-path")


def test_hugging_face_removes_with_a_commit(key, monkeypatch):
    made = {}

    class Api:
        def __init__(self, *, token):
            made["token"] = token

        def create_commit(self, **more):
            made.update(more)

    fake = types.SimpleNamespace(CommitOperationDelete=lambda *, path_in_repo: path_in_repo, HfApi=Api)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    store = st.RecordStore(st.read_place(["huggingface:org/data"]))
    assert asyncio.run(store.remove("contributions/x.jsonl", "taken back")) == "removed-current-view"
    assert (made["token"], made["repo_id"], made["repo_type"], made["operations"]) == (
        "secret-key", "org/data", "dataset", ["contributions/x.jsonl"])


def test_the_image_has_what_the_module_needs():
    proxy = RUNTIME_ROOT / "_hf_spaces_proxy"
    assert "COPY --chown=1000:1000 _space ./_space" in (proxy / "Dockerfile").read_text(encoding="utf-8")
    # ``auth_check(write=True)`` came with version 1.
    assert "huggingface_hub==1." in (proxy / "requirements.txt").read_text(encoding="utf-8")
