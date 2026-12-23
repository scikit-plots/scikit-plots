"""What readers of a site give goes to the place of that site, and is taken back there."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from ......_hf_spaces_proxy._space import _server as proxy_app
from ......_hf_spaces_proxy._space._utils import _site_profiles as profiles
from ......_hf_spaces_proxy._space._utils._contribution_ledger import MemoryContributionLedger
from ......_hf_spaces_proxy._space._utils._paid_access import PaidAccessGate, PaidAccessSettings, token_digest
from ..._utils._cases._records import Platform, use
from ..._utils._cases.ledger.feedback_review import _payload as _rating

MAIN, LEARN = "https://scikit-plots.github.io", "https://scikit-plots-learn.readthedocs.io"


@pytest.fixture
def sites(monkeypatch):
    """Two sites, each with a place, and a client that asks as the reader of one."""
    ledgers = [MemoryContributionLedger(max_pending_entries=50, max_pending_bytes=5_000_000, max_receipts=50) for _ in "ab"]
    monkeypatch.setattr(proxy_app, "_CONTRIBUTION_LEDGER", ledgers[0])
    monkeypatch.setattr(proxy_app, "_FEEDBACK_REVIEW_LEDGER", ledgers[1])
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_MODE", "provider-pr")
    monkeypatch.setattr(proxy_app, "FEEDBACK_REVIEW_MODE", "provider-pr")
    proxy_app._contrib_rl.clear()
    proxy_app._feedback_review_rl.clear()
    places = {MAIN: Platform("huggingface:lab/handbook-records"), LEARN: Platform("github:lab/course-records")}
    use(monkeypatch, scikit_plots=places[MAIN], scikit_plots_learn=places[LEARN])
    with TestClient(proxy_app.app) as client:
        yield client, places


def _give(client, origin, text="Q"):
    return client.post("/v1/contribute", headers={"Origin": origin} if origin else {}, json={
        "schemaVersion": 4, "consentFlag": True, "consentVersion": "2.0.0",
        "records": [{"recordType": "qa", "query": text, "answer": "A", "message": ""}],
    })


def _asked(place):
    return [json.loads(content)["query"] for content in place.proposed.values()]


def test_two_sites_write_to_two_places(sites):
    client, places = sites
    assert [_give(client, origin, origin).status_code for origin in (MAIN, LEARN, MAIN)] == [200] * 3
    assert _asked(places[MAIN]) == [MAIN, MAIN]
    assert _asked(places[LEARN]) == [LEARN]


def test_a_rated_answer_goes_to_the_place_of_its_site(sites):
    client, places = sites
    sent = client.post("/v1/feedback/review", json=_rating(), headers={"Origin": LEARN})
    assert sent.status_code == 200, sent.text
    assert (places[LEARN].count("open"), places[MAIN].calls) == (1, [])
    body = sent.json()
    assert body["reviewPath"].startswith("feedback/") and "lab/" not in sent.text


def test_a_site_without_a_place_says_so_and_takes_nothing(sites, monkeypatch):
    client, places = sites
    use(monkeypatch, scikit_plots=places[MAIN])
    assert _give(client, "https://somewhere.example").status_code == 403  # not one of our sites at all
    for origin in (LEARN, None):
        refused = _give(client, origin)
        assert (refused.status_code, refused.json()["detail"]) == (503, "This site has no place for contributions.")
        assert client.post("/v1/feedback/review", json=_rating(), headers={"Origin": origin} if origin else {}).status_code == 503
    assert places[MAIN].calls == []
    assert _give(client, MAIN).status_code == 200


def test_each_site_reads_whether_its_own_place_works(sites, monkeypatch):
    client, places = sites

    def ready(origin=None):
        found = client.get("/", headers={"Origin": origin} if origin else {}).json()
        training = found["training"]
        assert training["contribute_ready"] == training["feedback_review_ready"] == found["storage"]["ready"]
        assert "lab/" not in json.dumps(found)
        return training["contribute_ready"], found["storage"]["places"]

    assert [ready(MAIN), ready(LEARN), ready()] == [(True, 2)] * 3
    places[LEARN].state.write_capability = "denied"
    assert [ready(MAIN), ready(LEARN), ready()] == [(True, 2), (False, 2), (False, 2)]
    use(monkeypatch)
    assert [ready(MAIN), ready()] == [(False, 0)] * 2


def test_the_status_asks_a_place_that_took_nothing_once_more(sites, monkeypatch):
    client, places = sites
    asked = []
    for origin, place in places.items():
        monkeypatch.setattr(place, "ask_again", lambda origin=origin: asked.append(origin))
    client.get("/", headers={"Origin": LEARN})
    assert set(asked) == {LEARN}


def test_the_owner_reads_which_places_take_records(sites, monkeypatch):
    client, places = sites
    monkeypatch.setattr(proxy_app, "_PAID_ACCESS", PaidAccessGate(PaidAccessSettings("window", token_digest("o" * 40), 60, 0)))
    monkeypatch.setattr(proxy_app, "_owner_rl", {})
    places[LEARN].state.write_capability = "not-found"
    report = client.get("/admin/settings-report", headers={"Authorization": "Bearer " + "o" * 40})
    assert "lab/" not in report.text
    row = next(row for row in report.json()["settings"] if row["name"] == "RECORD_STORAGE")
    assert (row["value"], row["level"], row["note"]) == ("1 of 2", "warning", "a place takes nothing: not-found")


def test_a_record_is_taken_back_where_it_was_put_although_the_site_moved(sites, monkeypatch):
    client, places = sites
    given = _give(client, LEARN).json()
    url, headers = f"/v1/contribute/{given['receiptId']}", {"X-Contribution-Delete-Token": given["deleteToken"]}
    places[LEARN].status = "merged"
    assert client.get(url, headers=headers).json()["status"] == "eligible"

    new = Platform("github:lab/new-records")
    use(monkeypatch, scikit_plots_learn=new)
    proxy_app._RECORD_STORES._by_place[places[LEARN].target.id] = places[LEARN]
    # Without the page: who takes something back needs the code, not the site.
    gone = client.delete(url, headers=headers)
    assert gone.status_code == 202, gone.text
    assert gone.json()["currentViewRemoval"] == {places[LEARN].target.id: "removed-current-view"}
    assert places[LEARN].calls[-2:] == ["write", "remove"]
    assert new.calls == []


def test_the_owner_promotes_into_the_place_of_the_site(sites, monkeypatch):
    client, places = sites
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_MODE", "ledger")
    monkeypatch.setattr(proxy_app, "CONTRIBUTION_REVIEW_TOKEN", "owner")
    given = _give(client, LEARN).json()
    assert places[LEARN].calls == []
    done = client.post(f"/v1/contribute/{given['receiptId']}/promote", headers={"Authorization": "Bearer owner"})
    assert done.status_code == 200, done.text
    assert (places[LEARN].calls, places[MAIN].calls) == (["write"], [])


def _registry(**more):
    return profiles.parse_site_profiles({"contract": profiles.CONTRACT, "profiles": [
        {"site_id": "course", "origins": ["https://course.example"], "features": ["assistant"], **more}]})


@pytest.mark.parametrize(("profile", "place"), [
    ({}, None),
    ({"site": "https://github.com/lab/course"}, "github:lab/course-records@main"),
    ({"site": "https://github.com/lab/course", "records": "huggingface"}, "huggingface:lab/course-records@main"),
    ({"records": ["gitlab:lab/answers", "github:lab/kept"]}, "gitlab:lab/answers@main"),
    ({"site": "https://github.com/lab/course", "capabilities": {"contribute": False}}, None),
])
def test_a_profile_names_the_place(profile, place):
    store = proxy_app._build_record_stores(_registry(**profile)).of_site("course")
    assert (store and store.target.id) == place


@pytest.mark.parametrize(("profile", "says"), [
    ({"site": "https://codeberg.org/lab/course"}, "nothing can be proposed on Codeberg"),
    ({"records": "github", "site": "https://git.example.org/lab/course"}, None),
])
def test_a_place_that_cannot_work_stops_the_start(profile, says):
    if says is None:
        assert proxy_app._build_record_stores(_registry(**profile)).of_site("course").target.repo == "lab/course-records"
        return
    with pytest.raises(RuntimeError, match=rf"\[SITE_PROFILES_INVALID\]: course: records: {says}"):
        proxy_app._build_record_stores(_registry(**profile))


@pytest.mark.parametrize(("profile", "says"), [
    ({"site": 7}, r"\(course\)\.site: site: write the address"),
    ({"records": "github"}, r"\(course\)\.records: records: .*site"),
    ({"records": []}, "must be a place or a list of up to 8"),
    ({"records": {"github": True}}, "must be a place or a list of up to 8"),
    ({"records": [7], "site": "https://github.com/lab/course"}, "a place is a text"),
    ({"records": ["github:lab/a"] * 9}, "must be a place or a list of up to 8"),
])
def test_a_wrong_place_in_a_profile_is_refused(profile, says):
    with pytest.raises(profiles.SiteProfileError, match=says):
        _registry(**profile)


def test_a_profile_without_places_keeps_its_fingerprint():
    plain, named = _registry(), _registry(site="https://github.com/lab/course", records=["github"])
    assert {"site", "records"}.isdisjoint(plain.profiles[0].as_dict())
    assert named.profiles[0].as_dict()["records"] == ["github"]
    assert plain.fingerprint() != named.fingerprint()
